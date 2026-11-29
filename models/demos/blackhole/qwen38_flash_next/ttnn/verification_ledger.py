# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Trust for cache artifacts that have not changed since their last full SHA-256, for a bounded time.

Every start used to SHA-256 every BF4 expert artifact (64.6 GiB) and every model I/O artifact (1.9 GB) against its
manifest.  Hashing is fully overlapped with the build now, but it shares the host's memory bandwidth with the expert
upload: a warm start's expert upload runs at about 12 GiB/s beside the hashing against about 13.8 GiB/s alone
(QuietBox 2, 2026-11-29).

A ``VerificationLedger`` beside a cache's manifest records, for each artifact the cache hashed in full, the digest it
matched and the artifact's file signature (``st_dev``, ``st_ino``, ``st_size``, ``st_mtime_ns``, ``st_ctime_ns``) with
the time of that hash.  A later start trusts an artifact without hashing it only when all of these hold:

* the mode is ``trusted`` (``QWEN38_VERIFY_MODE``; ``full`` hashes everything, as before);
* the ledger was written for this exact manifest (the SHA-256 of the manifest file's bytes);
* the artifact's entry holds the manifest's digest for it and was hashed less than ``QWEN38_VERIFY_TRUST_HOURS``
  (default 24) ago, by this host's clock (a hash time in the future is not trusted);
* the artifact's current ``lstat`` signature equals the entry's: a regular file, same device and inode (a replaced or
  private copy has a new inode), same size, and the same modification and status-change times (a write, a ``chmod``,
  a new hard link or a ``utime`` moves ``st_ctime``).

Anything else hashes the artifact as before, and its error is the cache's own.  A start that hashes an artifact writes
its entry (atomically, as the manifests are written), so the whole cache is hashed again at most once a day.  Trust
says nothing about bytes that change without any of those fields moving (a device-level bit flip); that is the
window the daily full hash bounds.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

VERIFY_MODE_VARIABLE = "QWEN38_VERIFY_MODE"
TRUST_HOURS_VARIABLE = "QWEN38_VERIFY_TRUST_HOURS"
VERIFY_MODES = ("trusted", "full")
DEFAULT_TRUST_HOURS = 24.0
LEDGER_NAME = "verification-ledger.json"
LEDGER_FORMAT = 1

Signature = tuple[int, int, int, int, int]


def verify_mode(environ: Optional[Mapping[str, str]] = None) -> str:
    """``QWEN38_VERIFY_MODE``: unset or empty = ``trusted``; ``full`` hashes every artifact; refuses anything else."""

    value = (os.environ if environ is None else environ).get(VERIFY_MODE_VARIABLE, "").strip() or "trusted"
    if value not in VERIFY_MODES:
        raise ValueError(f"{VERIFY_MODE_VARIABLE} must be one of {VERIFY_MODES}, got {value!r}")
    return value


def trust_seconds(environ: Optional[Mapping[str, str]] = None) -> float:
    """``QWEN38_VERIFY_TRUST_HOURS`` (default 24) in seconds; a positive finite number of hours."""

    raw = (os.environ if environ is None else environ).get(TRUST_HOURS_VARIABLE, "").strip()
    if not raw:
        return DEFAULT_TRUST_HOURS * 3600.0
    try:
        hours = float(raw)
    except ValueError as error:
        raise ValueError(f"{TRUST_HOURS_VARIABLE} must be a positive number of hours, got {raw!r}") from error
    if not 0.0 < hours < float("inf"):
        raise ValueError(f"{TRUST_HOURS_VARIABLE} must be a positive number of hours, got {raw!r}")
    return hours * 3600.0


def path_signature(path: Path) -> Signature | None:
    """The ``lstat`` signature of a regular file at ``path``; ``None`` for anything else or an error."""

    try:
        metadata = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(metadata.st_mode):
        return None
    return (
        int(metadata.st_dev),
        int(metadata.st_ino),
        int(metadata.st_size),
        int(metadata.st_mtime_ns),
        int(metadata.st_ctime_ns),
    )


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


class VerificationLedger:
    """The trust ledger of one cache directory (``LEDGER_NAME`` beside ``manifest_path``); thread-safe."""

    def __init__(self, manifest_path: Path, *, environ: Optional[Mapping[str, str]] = None, clock=time.time) -> None:
        self.manifest_path = Path(manifest_path)
        self.path = self.manifest_path.parent / LEDGER_NAME
        self.mode = verify_mode(environ)
        self.trust_seconds = trust_seconds(environ)
        self._clock = clock
        self._lock = threading.Lock()
        self._loaded = False
        self._manifest_sha256: str | None = None
        self._entries: dict[str, dict[str, Any]] = {}
        self._pending: dict[str, dict[str, Any]] = {}
        self.trusted = 0
        self.hashed = 0

    # -- reading --------------------------------------------------------------------------------------------------

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self._manifest_sha256 = _file_sha256(self.manifest_path)
        try:
            document = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if (
            type(document) is dict
            and document.get("format") == LEDGER_FORMAT
            and self._manifest_sha256 is not None
            and document.get("manifest_sha256") == self._manifest_sha256
            and type(document.get("entries")) is dict
        ):
            self._entries = document["entries"]

    def trusted_signatures(self, key: str, artifacts: Mapping[str, tuple[str, Path]]) -> dict[str, Signature] | None:
        """Each artifact's current signature when every artifact of ``key`` is trusted now, else ``None``.

        ``artifacts`` maps an artifact name to the manifest's digest for it and its canonical path."""

        if self.mode != "trusted":
            return None
        with self._lock:
            self._load()
            entry = self._entries.get(key)
        if type(entry) is not dict or type(entry.get("artifacts")) is not dict:
            return None
        hashed = entry.get("hashed_unix")
        if type(hashed) not in (int, float):
            return None
        age = self._clock() - float(hashed)
        if not 0.0 <= age < self.trust_seconds:
            return None
        signatures: dict[str, Signature] = {}
        for name, (digest, path) in artifacts.items():
            recorded = entry["artifacts"].get(name)
            if type(recorded) is not dict or recorded.get("sha256") != digest:
                return None
            current = path_signature(Path(path))
            if current is None or list(current) != recorded.get("signature"):
                return None
            signatures[name] = current
        if set(signatures) != set(entry["artifacts"]):
            return None
        return signatures

    # -- writing --------------------------------------------------------------------------------------------------

    def note_trusted(self, count: int = 1) -> None:
        with self._lock:
            self.trusted += count

    def record(self, key: str, artifacts: Mapping[str, tuple[str, Signature]]) -> None:
        """``key`` was just hashed in full: each artifact's matched digest and the signature of the file hashed."""

        now = self._clock()
        entry = {
            "hashed_unix": now,
            "hashed_utc": datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z"),
            "artifacts": {
                name: {"sha256": digest, "signature": list(sig)} for name, (digest, sig) in artifacts.items()
            },
        }
        with self._lock:
            self.hashed += 1
            self._pending[key] = entry

    def flush(self) -> bool:
        """Write the entries hashed since the last flush (atomically); returns whether a ledger was written.

        Entries of a ledger written for an earlier manifest are dropped; the ones trusted this session keep their
        hash time, so trust still ends a day after each artifact's last full hash."""

        with self._lock:
            if not self._pending:
                return False
            self._load()
            manifest_sha256 = _file_sha256(self.manifest_path)
            if manifest_sha256 is None:
                self._pending.clear()
                return False
            base = self._entries if manifest_sha256 == self._manifest_sha256 else {}
            entries = {**base, **self._pending}
            document = {"format": LEDGER_FORMAT, "manifest_sha256": manifest_sha256, "entries": entries}
            try:
                _atomic_json(self.path, document)
            except OSError:
                return False
            self._entries = entries
            self._manifest_sha256 = manifest_sha256
            self._pending.clear()
            return True

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.mode,
                "trust_hours": self.trust_seconds / 3600.0,
                "trusted": self.trusted,
                "hashed": self.hashed,
                "ledger": str(self.path),
            }


def _atomic_json(path: Path, document: dict[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(document, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
