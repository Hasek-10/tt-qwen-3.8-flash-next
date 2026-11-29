# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The content identity of the dense tensorbin caches (``caches/<label>/{components,model-io}/<key>``).

Both caches used to be keyed on the checkout's git head (``tt_metal_sha``), so every commit, one touching only a test
included, converted all ~1,200 dense tensors again (~7.8 GB, the target build +11-14 s).  Their bytes depend only on:

* the pinned checkpoint: the builder provenance's revision, index, config, file and tensor manifests (unchanged);
* the Python that turns checkpoint tensors into the cached tensors: ``DENSE_CACHE_SOURCES``, the component converters,
  the helpers their conversion code calls (checkpoint loading, placement, mesh mappers, DRAM-sharded layouts, the CPU
  weight classes, the shared-expert concatenation) and ttnn's ``as_tensor`` / ``from_torch`` / ``dump_tensor``;
* the native code that converts, tilizes, packs and serializes: ``_ttnn.so`` (the provenance's
  ``ttnn_runtime_sha256``) and the ``_ttnncpp.so`` / ``libtt_metal.so`` this process loaded, by digest, so a C++ change
  counts once it is built (and a stale build is never mistaken for the checkout);
* the live identity's mesh, ring, topology, residency, context and decode-reader fields (unchanged);
* ``DENSE_CACHE_FORMAT_VERSION``: bump it for any change to the dense bytes that the digests above cannot see.

``dense_cache_revision`` folds the digests and the format version into a lowercase 40-hex revision that takes the
commit's place in the component paths (their ``tt-metal-<revision>`` directories) and in the model-I/O identity, so the
existing 40-hex checks hold.  ``dense_cache_root_key`` names the cache roots under a new schema
(``qwen38-dense-cache/v1``): an old commit-keyed directory can never be taken for a new one.  The builder identity
(``Qwen38LiveBuildIdentity.key``) and every provenance record keep the commit.  ``QWEN38_DENSE_CACHE_KEY=commit``
restores the commit key exactly (the old directories, the old nested paths).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[5]
DENSE_CACHE_FORMAT_VERSION = 1
DENSE_CACHE_SCHEMA = "qwen38-dense-cache/v1"
DENSE_CACHE_KEY_ENV = "QWEN38_DENSE_CACHE_KEY"
DENSE_CACHE_MODES = ("content", "commit")

_Q38 = "models/demos/blackhole/qwen38_flash_next"
# Repository-relative sources whose contents shape the dense bytes (see the module docstring).  The writer modules
# (an ``as_tensor(..., cache_file_name=...)`` into these caches) and every module their conversion code calls are
# listed; tests/test_dense_cache_key_no_device.py fails when a writer or a helper it reaches is missing.  The BF4
# expert cache (ttnn/bf4.py) is keyed by its own converter digests and is not part of this identity.
DENSE_CACHE_SOURCES = (
    f"{_Q38}/checkpoint.py",
    f"{_Q38}/config.py",
    f"{_Q38}/tt/gdn.py",
    f"{_Q38}/tt/gr.py",
    f"{_Q38}/tt/model.py",
    f"{_Q38}/tt/moe.py",
    f"{_Q38}/tt/ple.py",
    f"{_Q38}/ttnn/contracts.py",
    f"{_Q38}/ttnn/decode_matmul.py",
    f"{_Q38}/ttnn/embedding.py",
    f"{_Q38}/ttnn/final_mixer.py",
    f"{_Q38}/ttnn/fused/__init__.py",
    f"{_Q38}/ttnn/fused/program.py",
    f"{_Q38}/ttnn/fused/registry.py",
    f"{_Q38}/ttnn/fused/shared_expert/__init__.py",
    f"{_Q38}/ttnn/gdn.py",
    f"{_Q38}/ttnn/gr.py",
    f"{_Q38}/ttnn/moe.py",
    f"{_Q38}/ttnn/mtp.py",
    f"{_Q38}/ttnn/ple.py",
    f"{_Q38}/ttnn/prefill_dense.py",
    f"{_Q38}/ttnn/qsa.py",
    f"{_Q38}/ttnn/verification_ledger.py",  # reached from Qwen38IOCache (its trust ledger); shapes no bytes
    f"{_Q38}/ttnn/vision_layout.py",  # the vision tower's device layout, which ttnn/vision_weights.py caches
    f"{_Q38}/ttnn/vision_weights.py",
    f"{_Q38}/vision_reference.py",  # VisionTowerConfig: the layout's geometry
    "ttnn/ttnn/operations/core.py",
)
# The shared libraries behind ``ttnn._ttnn`` that convert, tilize, pack and serialize (``_ttnn.so`` itself is the
# provenance's ttnn_runtime_sha256).
NATIVE_LIBRARIES = ("_ttnncpp.so", "libtt_metal.so")

_DIGESTS: dict[tuple[str, int, int], str] = {}


class DenseCacheIdentityError(RuntimeError):
    pass


def dense_cache_mode(environ: Mapping[str, str] | None = None) -> str:
    """``content`` (the default) or ``commit`` (``QWEN38_DENSE_CACHE_KEY=commit``: the old commit-keyed caches)."""

    value = (os.environ if environ is None else environ).get(DENSE_CACHE_KEY_ENV, "").strip().lower()
    if value in ("", "content"):
        return "content"
    if value == "commit":
        return "commit"
    raise ValueError(f"{DENSE_CACHE_KEY_ENV} must be 'content' or 'commit', got {value!r}")


def _file_sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    digest = _DIGESTS.get(key)
    if digest is None:
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                hasher.update(block)
        digest = _DIGESTS[key] = hasher.hexdigest()
    return digest


def dense_cache_source_identity(
    root: Path = REPO_ROOT, sources: tuple[str, ...] = DENSE_CACHE_SOURCES
) -> tuple[tuple[str, str], ...]:
    """``(repository-relative path, sha256)`` of every dense converter source, in path order."""

    identity = []
    for relative in sources:
        path = Path(root) / relative
        try:
            identity.append((relative, _file_sha256(path)))
        except OSError as error:
            raise DenseCacheIdentityError(f"dense cache source is unavailable under {root}: {relative}") from error
    return tuple(sorted(identity))


def loaded_native_libraries(
    maps: Path = Path("/proc/self/maps"), names: tuple[str, ...] = NATIVE_LIBRARIES
) -> dict[str, Path]:
    """The files this process mapped for each of ``names`` (one path per name, or a refusal)."""

    found: dict[str, set[Path]] = {name: set() for name in names}
    try:
        lines = Path(maps).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as error:
        raise DenseCacheIdentityError(f"cannot read the process maps {maps}") from error
    for line in lines:
        fields = line.split(maxsplit=5)
        if len(fields) < 6 or not fields[5].startswith("/"):
            continue
        path = Path(fields[5].strip())
        if path.name in found:
            found[path.name].add(path.resolve())
    missing = [name for name, paths in found.items() if not paths]
    if missing:
        raise DenseCacheIdentityError(f"the ttnn native libraries {missing} are not loaded in this process")
    ambiguous = {name: sorted(map(str, paths)) for name, paths in found.items() if len(paths) > 1}
    if ambiguous:
        raise DenseCacheIdentityError(f"more than one copy of a ttnn native library is loaded: {ambiguous}")
    return {name: next(iter(paths)) for name, paths in found.items()}


def native_library_identity(libraries: Mapping[str, Path]) -> tuple[tuple[str, str], ...]:
    """``(library name, sha256)`` of each loaded native library, in name order."""

    return tuple(sorted((name, _file_sha256(Path(path))) for name, path in libraries.items()))


def dense_cache_revision(
    *,
    ttnn_runtime_sha256: str,
    sources: tuple[tuple[str, str], ...],
    native: tuple[tuple[str, str], ...],
    format_version: int = DENSE_CACHE_FORMAT_VERSION,
) -> str:
    """The lowercase 40-hex content revision the dense paths carry in place of the commit."""

    payload = {
        "schema": DENSE_CACHE_SCHEMA,
        "format_version": format_version,
        "ttnn_runtime_sha256": ttnn_runtime_sha256,
        "sources": [list(entry) for entry in sources],
        "native": [list(entry) for entry in native],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:40]


@dataclass(frozen=True)
class DenseCacheIdentity:
    """What the dense caches are keyed by in this process (``summary()`` is what a run records)."""

    mode: str
    revision: str
    format_version: int
    sources: tuple[tuple[str, str], ...]
    native: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if self.mode not in DENSE_CACHE_MODES:
            raise ValueError(f"dense cache mode must be one of {DENSE_CACHE_MODES}, got {self.mode!r}")
        if len(self.revision) != 40 or any(character not in "0123456789abcdef" for character in self.revision):
            raise ValueError(f"dense cache revision must be lowercase 40-hex, got {self.revision!r}")

    def summary(self) -> dict[str, Any]:
        return {
            "schema": DENSE_CACHE_SCHEMA,
            "mode": self.mode,
            "revision": self.revision,
            "format_version": self.format_version,
            "sources": len(self.sources),
            "native": dict(self.native),
        }


def resolve_dense_cache_identity(
    provenance,
    *,
    environ: Mapping[str, str] | None = None,
    root: Path = REPO_ROOT,
    maps: Path = Path("/proc/self/maps"),
) -> DenseCacheIdentity:
    """The dense cache identity for ``provenance`` (a ``Qwen38BuildProvenance``): its content revision, or under
    ``QWEN38_DENSE_CACHE_KEY=commit`` its commit."""

    if dense_cache_mode(environ) == "commit":
        return DenseCacheIdentity("commit", provenance.tt_metal_sha, DENSE_CACHE_FORMAT_VERSION, (), ())
    sources = dense_cache_source_identity(root)
    native = native_library_identity(loaded_native_libraries(maps))
    revision = dense_cache_revision(ttnn_runtime_sha256=provenance.ttnn_runtime_sha256, sources=sources, native=native)
    return DenseCacheIdentity("content", revision, DENSE_CACHE_FORMAT_VERSION, sources, native)


def dense_cache_root_key(live_payload: Mapping[str, Any], identity: DenseCacheIdentity, *, legacy_key: str) -> str:
    """The directory name under the component and model-I/O roots.

    ``live_payload`` is the builder identity's key payload (``Qwen38LiveBuildIdentity.key_payload()``) and
    ``legacy_key`` its key: the commit mode returns that key unchanged; the content mode hashes the payload without
    the commit, with the content revision, under ``DENSE_CACHE_SCHEMA``."""

    if identity.mode == "commit":
        return legacy_key
    payload = copy.deepcopy(dict(live_payload))
    provenance = dict(payload.get("provenance") or {})
    if "tt_metal_sha" not in provenance:
        raise DenseCacheIdentityError("the builder identity payload has no provenance commit to replace")
    del provenance["tt_metal_sha"]
    payload["provenance"] = provenance
    document = {
        "schema": DENSE_CACHE_SCHEMA,
        "format_version": identity.format_version,
        "revision": identity.revision,
        "live": payload,
    }
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
