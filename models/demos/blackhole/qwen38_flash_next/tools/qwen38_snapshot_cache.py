# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The single-request server's multi-snapshot cache (``--snapshot-cache-gb``): the host policy over
``ttnn/snapshot_store.Qwen38TTNNSnapshotStore`` (``docs/SERVER.md``, *Snapshot cache*).

Without it the server keeps one prompt-end snapshot on the device, and any other conversation's request evicts it:
the next turn of the first conversation prefills its whole prompt again (about 116 s at 200k).  With it the server
keeps many conversations' states in host memory and every turn's output stays bitwise what a fresh prefill of the
same prompt gives:

* **Where a snapshot is taken: on a slab boundary.**  A fresh prefill of ``N`` prompt ids runs ``(N - 1) // S``
  slabs of ``S`` rows (``--prefill-slab``) from position 0, then the 128- and 32-row chunks, then the last id
  through the decode step.  The slab and chunk bodies are tolerance-class against each other (``docs/PREFILL.md``),
  so a state is a fresh prefill's own only where the same bodies produced every row: below a multiple of ``S`` that
  the fresh plan of the prompt reaches with whole slabs.  A request whose prompt crosses a new slab boundary ``P``
  (the last one, ``(N - 1) // S * S``) prefills its slabs up to ``P``, hands off, takes the snapshot there (the
  device copy into the chain's snapshot buffers, and the host save), and prefills the rest; the hand-off and the
  seed of the next stretch are copies, so the split prefill is the unsplit one bitwise (checked on the device:
  ``docs/SERVER.md``).
* **What a snapshot is keyed on: ``ids[:P + 1]``.**  The MTP layer's row at ``P - 1`` reads the id at ``P``, so a
  restore serves a prompt that starts with the key, and only one whose length reaches past it (the restored state
  is the fresh prefill's at ``P``, which a prompt of ``P + 1`` ids or more reaches with whole slabs).
* **How a request meets the cache: the longest key its ids start with.**  The device record (the chain's snapshot
  buffers, valid while the caches below its position hold its rows: until another prompt's prefill or a host restore
  writes them) costs a device copy; a host record costs its restore (about 1 s at 250k); a miss is a fresh prefill
  from position 0.  The prefill then starts at the record's position with the slab schedule a fresh prefill would
  run there, so the outputs are the fresh prefill's.
* **What a save costs: the packs and the new chunks.**  A snapshot's KV chunks that lie wholly below an earlier
  snapshot's position and whose ids it shares are that snapshot's buffers, held by reference; a conversation's next
  turn adds its packs (about 0.92 GB at a 256k context) and the chunks past its previous snapshot.  The previous
  snapshot of the same conversation (a record whose key the new key extends) is then dropped.
* **What it holds: at most the budget.**  Live and pooled host buffers stay within ``capacity_bytes``; a save that
  does not fit evicts the least recently used records first, and a record that alone exceeds the budget is not
  saved (the device record still serves the conversation's next turn).

The exact rule leaves out the device-only shortcuts of the server without the cache (extending the committed ids,
the reply's decoded rows included, and the prompt-end snapshot at ``N - 1``): their rows come from the decode step or
from a tail's own chunk boundaries, equal to a fresh prefill to rounding only.  Image prompts prefill from position 0
and take no snapshot.  This module is host-only (the store does the device moves), so its policy is unit-tested
without a device.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

# The budget's unit on the command line; the default leaves the n-gram table (104 GB) in the page cache on a 249 GB host.
GIB = 1 << 30
DEFAULT_MAX_RECORDS = 64
PLAN_KINDS = ("reset", "device", "host")


@dataclass(eq=False)
class Qwen38SnapshotRecord:
    """A snapshot's host record: the key (the ids below the position and the id at it), the n-gram context after the
    ids below the position, the store's snapshot (None for the device record), the least-recently-used stamp."""

    key: tuple[int, ...]
    ple_context: tuple[int, int] | None
    snapshot: Any = None
    used: int = 0
    saved_bytes: int = 0
    shared_chunks: int = 0

    @property
    def position(self) -> int:
        return len(self.key) - 1


PREFIX_BLOCK = 4096  # ids compared per slice in ``common_prefix`` (tuple equality runs in C)


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    """The count of leading ids ``a`` and ``b`` share (block-wise slice compares, then a scan of the first block
    that differs)."""

    a, b = tuple(a), tuple(b)
    limit = min(len(a), len(b))
    start = 0
    while start < limit:
        stop = min(start + PREFIX_BLOCK, limit)
        if a[start:stop] != b[start:stop]:
            return next(index for index in range(start, stop) if a[index] != b[index])
        start = stop
    return limit


def extends(ids: Sequence[int], key: Sequence[int]) -> bool:
    """Whether ``ids`` start with ``key``."""

    return len(ids) >= len(key) and tuple(ids[: len(key)]) == tuple(key)


def save_position(length: int, start: int, slab_rows: int) -> int | None:
    """Where a prompt of ``length`` ids whose prefill starts at ``start`` takes its snapshot: the last slab boundary
    of its fresh prefill (``(length - 1) // slab_rows * slab_rows``) when that lies past ``start``, else None."""

    if length < 2:
        return None
    position = (length - 1) // slab_rows * slab_rows
    return position if position > start else None


def shared_chunks(donor_key: Sequence[int], ids: Sequence[int], *, chunk_rows: int, limit: int) -> int:
    """The leading KV chunks a snapshot of ``ids`` may take from a donor keyed ``donor_key``: chunk ``c`` (rows
    ``c R .. (c + 1) R - 1``) when both share the ids through position ``(c + 1) R`` (the alignment layer's last row
    reads the id after it), at most ``limit`` (the chunks wholly below both positions)."""

    common = common_prefix(donor_key, ids)
    return max(0, min(limit, (common - 1) // chunk_rows)) if common else 0


@dataclass
class Qwen38SnapshotCache:
    """The records and the policy (module docstring).  ``store`` offers ``hold(snapshot, count)``,
    ``unhold(held)``, ``save(position, held=)``, ``restore(snapshot)``, ``release(snapshot)``,
    ``bytes_needed(position, shared)``, ``complete_chunks(position)``, ``live_bytes``, ``pooled_bytes``,
    ``chunk_rows``, ``chunk_bytes`` and ``pack_bytes`` (``Qwen38TTNNSnapshotStore``, or a test double)."""

    store: Any
    capacity_bytes: int
    slab_rows: int
    max_records: int = DEFAULT_MAX_RECORDS
    clock_ns: Callable[[], int] = time.perf_counter_ns
    records: list[Qwen38SnapshotRecord] = field(default_factory=list)
    device: Qwen38SnapshotRecord | None = None
    counts: dict[str, int] = field(default_factory=dict)
    _stamps: Any = field(default_factory=itertools.count, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.capacity_bytes, bool) or type(self.capacity_bytes) is not int or self.capacity_bytes <= 0:
            raise ValueError(f"snapshot cache capacity must be a positive byte count, got {self.capacity_bytes!r}")
        if isinstance(self.slab_rows, bool) or type(self.slab_rows) is not int or self.slab_rows <= 0:
            raise ValueError(f"snapshot cache slab rows must be a positive int, got {self.slab_rows!r}")
        if self.slab_rows % self.store.chunk_rows and self.store.chunk_rows % self.slab_rows:
            raise ValueError(f"slab rows {self.slab_rows} and chunk rows {self.store.chunk_rows} must nest")
        self.counts = {
            **dict.fromkeys(PLAN_KINDS, 0),
            "restored_tokens": 0,
            "saved": 0,
            "save_skipped": 0,
            "evicted": 0,
            "dropped_superseded": 0,
        }

    # -- lookup ------------------------------------------------------------------------------------

    def plan(self, ids: Sequence[int]) -> tuple[str, Qwen38SnapshotRecord | None]:
        """How a prompt of ``ids`` meets the cache: ``("device", record)`` when the device record has the longest key
        ``ids`` start with (the host's best is no longer), ``("host", record)`` when a host record's is longer, else
        ``("reset", None)``.  A key must leave at least one id after it (the last prompt id is the forced step)."""

        ids = tuple(ids)
        best = max(
            (record for record in self.records if len(ids) > record.position and extends(ids, record.key)),
            key=lambda record: record.position,
            default=None,
        )
        device = self.device
        if device is not None and len(ids) > device.position and extends(ids, device.key):
            if best is None or device.position >= best.position:
                return "device", device
        if best is not None:
            return "host", best
        return "reset", None

    def touch(self, record: Qwen38SnapshotRecord) -> None:
        record.used = next(self._stamps)

    # -- saving --------------------------------------------------------------------------------

    def donor(self, ids: Sequence[int], position: int) -> tuple[Qwen38SnapshotRecord | None, int]:
        """The held record a save of ``ids`` at ``position`` takes the most leading chunks from, and their count."""

        best, count = None, 0
        for record in self.records:
            limit = min(self.store.complete_chunks(record.position), self.store.complete_chunks(position))
            if limit <= count:
                continue
            shared = shared_chunks(record.key, ids, chunk_rows=self.store.chunk_rows, limit=limit)
            if shared > count:
                best, count = record, shared
        return best, count

    def _evict(self, record: Qwen38SnapshotRecord) -> None:
        self.records.remove(record)
        self.store.release(record.snapshot)
        record.snapshot = None

    def save(
        self, ids: Sequence[int], position: int, ple_context: tuple[int, int] | None
    ) -> tuple[Qwen38SnapshotRecord | None, dict[str, Any]]:
        """The state at ``position`` (the device holds ``ids[:position]``, the next id ``ids[position]``) into a new
        host record: the donor's leading chunks held, the records the new key supersedes dropped, the least recently
        used records evicted until the save fits, then the save.  Returns the record (None when the snapshot alone
        exceeds the budget: nothing is dropped then) and the save's account."""

        key = tuple(ids[: position + 1])
        if len(key) != position + 1:
            raise ValueError(f"a snapshot at {position} needs {position + 1} ids, got {len(ids)}")
        started = self.clock_ns()
        footprint = self.store.bytes_needed(position, 0)
        if footprint > self.capacity_bytes:
            self.counts["save_skipped"] += 1
            return None, {"saved": False, "reason": "over_budget", "footprint_bytes": footprint}
        donor, shared = self.donor(key, position)
        held = self.store.hold(donor.snapshot, shared) if shared else None
        evicted = 0
        try:
            superseded = [record for record in self.records if extends(key, record.key)]
            for older in superseded:
                self._evict(older)
            needed = self.store.bytes_needed(position, shared)
            while self.records and (
                self.store.live_bytes + needed > self.capacity_bytes or len(self.records) >= self.max_records
            ):
                self._evict(min(self.records, key=lambda record: record.used))
                evicted += 1
        except BaseException:
            if held is not None:
                self.store.unhold(held)
            raise
        snapshot = self.store.save(position, held=held)  # owns the holds from here, also when it fails
        record = Qwen38SnapshotRecord(key, ple_context, snapshot, saved_bytes=needed, shared_chunks=shared)
        self.touch(record)
        self.records.append(record)
        self.counts["saved"] += 1
        self.counts["evicted"] += evicted
        self.counts["dropped_superseded"] += len(superseded)
        return record, {
            "saved": True,
            "position": position,
            "seconds": (self.clock_ns() - started) / 1e9,
            "saved_bytes": needed,
            "shared_chunks": shared,
            "evicted": evicted,
            "superseded": len(superseded),
        }

    # -- restoring -----------------------------------------------------------------------------

    def restore(self, record: Qwen38SnapshotRecord) -> float:
        """A host record's state back on the device (the store's moves; the position is the caller's); its seconds."""

        if record not in self.records or record.snapshot is None:
            raise RuntimeError("the snapshot cache holds no such host record")
        started = self.clock_ns()
        self.store.restore(record.snapshot)
        self.touch(record)
        return (self.clock_ns() - started) / 1e9

    def note(self, kind: str, record: Qwen38SnapshotRecord | None) -> None:
        if kind not in PLAN_KINDS:
            raise ValueError(f"plan kind must be one of {PLAN_KINDS}, got {kind!r}")
        self.counts[kind] += 1
        if record is not None:
            self.counts["restored_tokens"] += record.position
            if kind == "device":
                held = next((r for r in self.records if r.key == record.key), None)
                if held is not None:
                    self.touch(held)

    def clear(self) -> None:
        """Every record dropped (the pools keep their buffers)."""

        for record in list(self.records):
            self._evict(record)
        self.device = None

    def status(self) -> dict[str, Any]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "live_bytes": self.store.live_bytes,
            "pooled_bytes": self.store.pooled_bytes,
            "allocated_bytes": getattr(self.store, "allocated_bytes", None),
            "records": len(self.records),
            "max_records": self.max_records,
            "positions": sorted(record.position for record in self.records),
            "device_position": None if self.device is None else self.device.position,
            "slab_rows": self.slab_rows,
            "chunk_rows": self.store.chunk_rows,
            "chunk_bytes": self.store.chunk_bytes,
            "pack_bytes": self.store.pack_bytes,
            "counts": dict(self.counts),
        }


__all__ = [
    "DEFAULT_MAX_RECORDS",
    "GIB",
    "PLAN_KINDS",
    "PersistentTextCache",
    "Qwen38SnapshotCache",
    "Qwen38SnapshotRecord",
    "common_prefix",
    "extends",
    "save_position",
    "shared_chunks",
]


class PersistentTextCache(Qwen38SnapshotCache):
    """Closed QSA blocks only. Two matching prefixes can have different chunk histories."""

    def donor(self, ids, position):
        # A forced tail and a fresh chunk can differ by rounding. Keep each record self-contained.
        return None, 0
