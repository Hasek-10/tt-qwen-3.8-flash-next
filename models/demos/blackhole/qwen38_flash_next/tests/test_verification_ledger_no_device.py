# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Trust between starts for unchanged cache artifacts (ttnn/verification_ledger.py), in both hash-verified caches.

The BF4 cache runs its real ``Qwen38BF4Cache.verify_layer`` (manifest parse, record validation stubbed to temporary
paths, the session-trust check) with only the per-artifact hash faked; the model I/O cache runs against a real
manifest and real files in a temporary directory.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.qwen38_flash_next.checkpoint import (  # noqa: E402
    CHECKPOINT_FILE_MANIFEST_SHA256,
    CHECKPOINT_TENSOR_MANIFEST_SHA256,
    PINNED_CHECKPOINT_REVISION,
)
from models.demos.blackhole.qwen38_flash_next.config import CONFIG_SHA256  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn import bf4, bf4_background, embedding  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn import verification_ledger as vl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract  # noqa: E402
from ttnn import parallel_load  # noqa: E402

PHYSICAL_IDS = (0, 1, 2, 3)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for variable in (vl.VERIFY_MODE_VARIABLE, vl.TRUST_HOURS_VARIABLE, embedding.IO_BACKGROUND_VERIFY_VARIABLE):
        monkeypatch.delenv(variable, raising=False)
    parallel_load.TIMELINE.reset()


# --- the ledger -------------------------------------------------------------------------------------------------


def test_the_mode_and_trust_window_switches(monkeypatch, expect_error) -> None:
    assert vl.verify_mode({}) == "trusted" and vl.verify_mode({vl.VERIFY_MODE_VARIABLE: "full"}) == "full"
    assert vl.trust_seconds({}) == 24 * 3600.0 and vl.trust_seconds({vl.TRUST_HOURS_VARIABLE: "0.5"}) == 1800.0
    with expect_error(ValueError, vl.VERIFY_MODE_VARIABLE):
        vl.verify_mode({vl.VERIFY_MODE_VARIABLE: "lazy"})
    for bad in ("0", "-1", "nan", "inf", "a day"):
        with expect_error(ValueError, vl.TRUST_HOURS_VARIABLE):
            vl.trust_seconds({vl.TRUST_HOURS_VARIABLE: bad})


def _ledger_dir(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"layers": 1}\n')
    artifact = tmp_path / "a.tensorbin"
    artifact.write_bytes(b"x" * 4096)
    return manifest, artifact


def _hashed(manifest, artifact, *, now=1_000_000.0, environ=None):
    ledger = vl.VerificationLedger(manifest, environ=environ or {}, clock=lambda: now)
    ledger.record("a", {"artifact": ("d" * 64, vl.path_signature(artifact))})
    assert ledger.flush()
    return ledger


def test_an_unchanged_artifact_is_trusted_within_the_window_only(tmp_path) -> None:
    manifest, artifact = _ledger_dir(tmp_path)
    _hashed(manifest, artifact)
    wanted = {"artifact": ("d" * 64, artifact)}
    for now, trusted in ((1_000_000.0 + 60, True), (1_000_000.0 + 23.9 * 3600, True), (1_000_000.0 + 24 * 3600, False)):
        reader = vl.VerificationLedger(manifest, environ={}, clock=lambda now=now: now)
        assert (reader.trusted_signatures("a", wanted) is not None) == trusted
    future = vl.VerificationLedger(manifest, environ={}, clock=lambda: 1_000_000.0 - 60)
    assert future.trusted_signatures("a", wanted) is None  # a hash time ahead of the clock is not trusted
    full = vl.VerificationLedger(manifest, environ={vl.VERIFY_MODE_VARIABLE: "full"}, clock=lambda: 1_000_060.0)
    assert full.trusted_signatures("a", wanted) is None


@pytest.mark.parametrize("change", ("utime", "rewrite", "replace", "chmod", "hard_link", "manifest", "digest"))
def test_any_change_to_the_artifact_or_the_manifest_withdraws_trust(tmp_path, change) -> None:
    manifest, artifact = _ledger_dir(tmp_path)
    _hashed(manifest, artifact)
    digest = "d" * 64
    if change == "utime":
        status = artifact.stat()
        os.utime(artifact, ns=(status.st_atime_ns, status.st_mtime_ns + 1))
    elif change == "rewrite":
        artifact.write_bytes(b"x" * 4096)
    elif change == "replace":
        replacement = tmp_path / "a.new"
        replacement.write_bytes(artifact.read_bytes())
        os.replace(replacement, artifact)
    elif change == "chmod":
        artifact.chmod(0o600)
    elif change == "hard_link":
        os.link(artifact, tmp_path / "a.link")  # what cp -al does: the link count moves st_ctime
    elif change == "manifest":
        manifest.write_text('{"layers": 2}\n')
    else:
        digest = "e" * 64
    reader = vl.VerificationLedger(manifest, environ={}, clock=lambda: 1_000_060.0)
    assert reader.trusted_signatures("a", {"artifact": (digest, artifact)}) is None


def test_a_flush_keeps_trusted_entries_and_replaces_hashed_ones(tmp_path) -> None:
    manifest, artifact = _ledger_dir(tmp_path)
    other = tmp_path / "b.tensorbin"
    other.write_bytes(b"y" * 10)
    first = vl.VerificationLedger(manifest, environ={}, clock=lambda: 1_000_000.0)
    first.record("a", {"artifact": ("d" * 64, vl.path_signature(artifact))})
    first.record("b", {"artifact": ("f" * 64, vl.path_signature(other))})
    first.flush()
    second = vl.VerificationLedger(manifest, environ={}, clock=lambda: 1_050_000.0)
    assert second.trusted_signatures("a", {"artifact": ("d" * 64, artifact)}) is not None
    second.record("b", {"artifact": ("f" * 64, vl.path_signature(other))})
    second.flush()
    entries = json.loads((tmp_path / vl.LEDGER_NAME).read_text())["entries"]
    assert entries["a"]["hashed_unix"] == 1_000_000.0 and entries["b"]["hashed_unix"] == 1_050_000.0
    manifest.write_text('{"layers": 3}\n')
    third = vl.VerificationLedger(manifest, environ={}, clock=lambda: 1_050_010.0)
    third.record("b", {"artifact": ("f" * 64, vl.path_signature(other))})
    third.flush()
    assert set(json.loads((tmp_path / vl.LEDGER_NAME).read_text())["entries"]) == {"b"}  # a new manifest drops "a"


# --- the model I/O cache ----------------------------------------------------------------------------------------

ARTIFACTS = {"embedding": 2 << 20, "lm-head-chunk-00": (1 << 20) + 17}


def _io_cache(root):
    identity = embedding.Qwen38IOCacheIdentity(
        checkpoint_revision=PINNED_CHECKPOINT_REVISION,
        checkpoint_config_sha256=CONFIG_SHA256,
        checkpoint_file_manifest_sha256=CHECKPOINT_FILE_MANIFEST_SHA256,
        checkpoint_hash_manifest_sha256=CHECKPOINT_TENSOR_MANIFEST_SHA256,
        tt_metal_revision="1" * 40,
        ttnn_runtime_sha256="2" * 64,
        mesh_shape=(1, 4),
        physical_ids=PHYSICAL_IDS,
    )
    return embedding.Qwen38IOCache(root, identity, Qwen38MeshContract(PHYSICAL_IDS))


def _published_io(tmp_path):
    cache = _io_cache(tmp_path)
    cache.root.mkdir(parents=True)
    for index, (name, size) in enumerate(ARTIFACTS.items()):
        path = cache.root / f"{name}.tensorbin"
        path.write_bytes(bytes((index * 7 + offset) % 253 for offset in range(size)))
        cache._record(
            embedding._IOArtifact(
                name=name,
                relative_path=path.name,
                sha256=embedding._sha256(path),
                bytes=size,
                global_shape=(1,),
                local_shape=(1,),
                layout="Layout.TILE",
                placement="replicated",
                shard_dim=0,
            )
        )
    return cache


def _refuse_hashing(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("an artifact was hashed")

    monkeypatch.setattr(embedding, "_sha256", refuse)
    monkeypatch.setattr(embedding, "_hash_with_signature", refuse)


def test_model_io_artifacts_hashed_once_are_trusted_by_the_next_start(tmp_path, monkeypatch) -> None:
    _published_io(tmp_path)
    first = _io_cache(tmp_path)
    assert first.start_background_verification() == len(ARTIFACTS)
    for name in ARTIFACTS:
        assert first._artifact(name).name == name
    assert first.verification_summary()["hashed"] == len(ARTIFACTS)
    second = _io_cache(tmp_path)
    _refuse_hashing(monkeypatch)
    assert second.start_background_verification() == 0  # nothing queued: every artifact is trusted
    for name in ARTIFACTS:
        assert second._artifact(name).name == name
    summary = second.verification_summary()
    assert summary["mode"] == "trusted" and summary["trusted"] == len(ARTIFACTS) and summary["hashed"] == 0


def test_model_io_full_mode_and_a_changed_artifact_hash_again(tmp_path, monkeypatch, expect_error) -> None:
    _published_io(tmp_path)
    first = _io_cache(tmp_path)
    first.start_background_verification()
    for name in ARTIFACTS:
        first._artifact(name)
    monkeypatch.setenv(vl.VERIFY_MODE_VARIABLE, "full")
    assert _io_cache(tmp_path).start_background_verification() == len(ARTIFACTS)
    monkeypatch.delenv(vl.VERIFY_MODE_VARIABLE)
    # A private copy with one flipped byte (a new inode, as the corruption check makes) is hashed and refused.
    path = first.root / "embedding.tensorbin"
    data = bytearray(path.read_bytes())
    data[1234] ^= 0x10
    replacement = path.with_suffix(".private")
    replacement.write_bytes(bytes(data))
    os.replace(replacement, path)
    reader = _io_cache(tmp_path)
    assert reader.start_background_verification() == 1
    with expect_error(RuntimeError, "failed size/hash verification"):
        reader._artifact("embedding")
    assert reader._artifact("lm-head-chunk-00").name == "lm-head-chunk-00"


# --- the BF4 cache ----------------------------------------------------------------------------------------------

SLOTS = (("backbone", 0), ("backbone", 1), ("mtp", 0))


def _raw_record(namespace, index, sizes):
    def artifact(name, size):
        return {
            "name": name,
            "relative_path": f"{namespace}/layer-{index:02d}/{name}.tensorbin",
            "sha256": f"{namespace[0]}{index}{name}".ljust(64, "0")[:64],
            "bytes": size,
            "logical_shape": [1, 2, 3],
            "dtype": bf4.DTYPE,
            "layout": bf4.LAYOUT,
        }

    return {
        "namespace": namespace,
        "layer_index": index,
        "expert_ranges": [[0, 128], [128, 256], [256, 384], [384, 512]],
        "ring_size": 8,
        "w0_w1": artifact("w0_w1", sizes[0]),
        "w2": artifact("w2", sizes[1]),
    }


class _Hashes:
    def __init__(self):
        self.paths: list[Path] = []

    @contextlib.contextmanager
    def fd(self, path, artifact, **kwargs):
        assert not kwargs, "verify_layer hashes without an expected signature"
        self.paths.append(Path(path))
        yield SimpleNamespace(signature=bf4._artifact_stat_signature(Path(path)))


@pytest.fixture
def bf4_files(tmp_path, monkeypatch):
    root = tmp_path / "slot"
    document = {"layers": {}}
    paths = {}
    for namespace, index in SLOTS:
        layer = root / namespace / f"layer-{index:02d}"
        layer.mkdir(parents=True)
        w01, w2 = layer / "w0_w1.tensorbin", layer / "w2.tensorbin"
        w01.write_bytes(b"a" * 100)
        w2.write_bytes(b"b" * 50)
        paths[(namespace, index)] = (w01, w2)
        document["layers"][f"{namespace}:{index}"] = _raw_record(namespace, index, (100, 50))
    (root / "manifest.json").write_text(json.dumps(document, sort_keys=True))
    hashes = _Hashes()
    monkeypatch.setattr(bf4, "_verified_artifact_fd", hashes.fd)
    monkeypatch.setattr(
        bf4.Qwen38BF4Cache,
        "_validate_record",
        lambda self, record, *, namespace, layer_index: paths[(namespace, layer_index)],
    )
    prefetched: list[tuple[str, int]] = []
    monkeypatch.setattr(
        bf4.Qwen38BF4Cache, "prefetch_layer", lambda self, namespace, index: prefetched.append((namespace, index)) or 7
    )
    return SimpleNamespace(root=root, document=document, paths=paths, hashes=hashes, prefetched=prefetched)


def _bf4_cache(files):
    cache = bf4_background.Qwen38BF4BackgroundCache.__new__(bf4_background.Qwen38BF4BackgroundCache)
    cache.root = files.root
    cache.manifest_path = files.root / "manifest.json"
    cache._verified_layers = {}
    cache._init_background()
    cache._read_manifest = lambda: json.loads(cache.manifest_path.read_text())
    return cache


def test_bf4_layers_hashed_once_are_trusted_with_the_records_the_base_parse_builds(bf4_files) -> None:
    first = _bf4_cache(bf4_files)
    records = first.verify_layers(SLOTS)  # the hashing inventory: every slot through the real base verify_layer
    assert len(bf4_files.hashes.paths) == 2 * len(SLOTS) and first.verification_summary()["hashed"] == len(SLOTS)
    for slot, record in zip(SLOTS, records):
        assert first._manifest_record(slot) == record == first._verified_layers[slot][0]
    bf4_files.hashes.paths.clear()
    second = _bf4_cache(bf4_files)
    assert second.verify_layers(SLOTS) == records and bf4_files.hashes.paths == []
    assert {slot: entry[0] for slot, entry in second._verified_layers.items()} == dict(zip(SLOTS, records))
    summary = second.verification_summary()
    assert summary["trusted"] == len(SLOTS) and summary["hashed"] == 0


def test_bf4_background_trust_skips_the_hash_and_advises_the_read_ahead(bf4_files, monkeypatch) -> None:
    _bf4_cache(bf4_files).verify_layers(SLOTS)
    bf4_files.hashes.paths.clear()
    cache = _bf4_cache(bf4_files)
    cache.start_background_verification(SLOTS, workers=2)
    cache.wait_background_verification()
    stages = parallel_load.TIMELINE.summary().get("stages", {})
    assert bf4_files.hashes.paths == [] and stages["bf4_verify_trusted"]["count"] == len(SLOTS)
    advised = []
    real_open = os.open

    def recording_fadvise(descriptor, offset, length, advice):
        advised.append((os.readlink(f"/proc/self/fd/{descriptor}"), offset, length, advice))

    monkeypatch.setattr(bf4_background.os, "posix_fadvise", recording_fadvise)
    monkeypatch.setattr(bf4_background.os, "open", real_open)
    # A trusted layer: the kernel is asked to read ahead, nothing is copied through a buffer (no base read-ahead).
    assert cache.prefetch_layer("backbone", 1) == 0 and bf4_files.prefetched == []
    assert [Path(path) for path, *_ in advised] == list(bf4_files.paths[("backbone", 1)])
    assert {advice for *_, advice in advised} == {os.POSIX_FADV_WILLNEED}


def test_a_changed_bf4_artifact_or_full_mode_hashes_again(bf4_files, monkeypatch) -> None:
    _bf4_cache(bf4_files).verify_layers(SLOTS)
    bf4_files.hashes.paths.clear()
    w2 = bf4_files.paths[("backbone", 1)][1]
    status = w2.stat()
    os.utime(w2, ns=(status.st_atime_ns, status.st_mtime_ns + 5))
    _bf4_cache(bf4_files).verify_layers(SLOTS)
    assert sorted(bf4_files.hashes.paths) == sorted(bf4_files.paths[("backbone", 1)])  # only the changed layer
    bf4_files.hashes.paths.clear()
    monkeypatch.setenv(vl.VERIFY_MODE_VARIABLE, "full")
    full = _bf4_cache(bf4_files)
    full.verify_layers(SLOTS)
    assert len(bf4_files.hashes.paths) == 2 * len(SLOTS) and full.verification_summary()["mode"] == "full"
