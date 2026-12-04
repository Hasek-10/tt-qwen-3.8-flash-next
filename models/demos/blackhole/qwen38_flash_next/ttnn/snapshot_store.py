# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host snapshots of the single-request chat server's whole state: the device half of the multi-snapshot cache
(``tools/qwen38_snapshot_cache.py``; ``docs/SERVER.md``, *Snapshot cache*).

The state is the chain's generic state as a 1-lane layout (``model.generic_lane_layout``: 12 QSA KV caches, 12
compressed index caches, 12 staging tiles, 12 raw-key rings, 36 GDN recurrent states, 144 ring slots, 9 PLE slots)
and the MTP alignment layer's QSA state (one of each QSA family), each moved through a pack-only lane pager
(``lanes.Qwen38TTNNLanePager(kv_staging=False)``).  A snapshot at position ``P`` holds:

* per pager, the pack families whole (copied out of the pager's pack buffers after its pack body): about 0.92 GB
  of host memory at a 256k context, most of it the compressed caches (replicated, so four copies);
* per KV cache (12 + 1), the rows below ``P`` in ``chunk_rows``-row host chunks (16 MiB each on a four-device mesh).

A KV row depends on the prompt ids up to and including its own (the alignment layer's row also on the next id), so a
chunk wholly below two snapshots' positions whose ids agree past its last row holds the same bytes in both, provided
the same prefill schedule produced them (the cache's slab rule).  :meth:`Qwen38TTNNSnapshotStore.save` takes such
leading chunks from a donor snapshot by reference (counted) and copies only the rest from the device: a
conversation's next snapshot moves the packs and its new chunks, not its whole history.  Host buffers come from two
pools (every chunk has one spec, every pack set one shape) and go back to them when no snapshot references them (at
most ``PACK_POOL_MAX`` idle pack sets; the rest are freed), so the chunks the process holds are the high-water mark of
the live ones, which the cache's budget bounds.

Every op is data movement (the pager's pack and unpack bodies, slices, host copies, ``update_padded_kv_cache`` at
the chunk's rows), so a restore is the saved state bitwise below ``P``; the rows at and past ``P`` keep what they
held (a prefill writes them before any read).  The position, the GDN ring phases and the n-gram context are the
caller's (``model.set_generic_position``).  Saves and restores are synchronous and eager, between two segments of
the caller's (the packs are corruptible: no trace replay inside one), measured 2026-12-01 at 256k on the QuietBox 2:
32k / 128k / 250k rows = 2.7 / 8.0 / 14.7 GB, saved in 0.24 / 0.73 / 1.44 s, restored in 0.19 / 0.55 / 1.03 s.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.lanes import (
    KV_WIDTH,
    Qwen38LaneFamily,
    Qwen38TTNNLanePager,
    _deallocate,
    _landed,
    host_tensor_like,
    slice_owned,
)

# Idle pack sets kept for reuse (each about 0.92 GB at 256k, mapped rather than heap memory: a freed set goes back to
# the system, a pooled one saves the next save its page faults).  Freed chunks are always pooled (16 MiB each, heap).
PACK_POOL_MAX = 2


def host_tensor_bytes(tensor) -> int:
    """Payload bytes of a host tensor: every per-device shard (a replicated family keeps one copy per device)."""

    return sum(part.volume() * part.element_size() for part in ttnn.get_device_tensors(tensor))


@dataclass(eq=False)
class Qwen38HostChunk:
    """One KV chunk's host buffer and the count of snapshots that hold it."""

    tensor: Any
    refs: int = 0


@dataclass(eq=False)
class Qwen38HostSnapshot:
    """The store's record of one snapshot: its position, its pack sets (pager -> family -> host tensor) and its KV
    chunks (pager -> KV layer -> the chunks below the position, in row order)."""

    position: int
    packs: dict[str, dict[str, Any]]
    kv: dict[str, list[list[Qwen38HostChunk]]] = field(default_factory=dict)
    released: bool = False


class Qwen38TTNNSnapshotStore:
    """Host snapshots through pack-only pagers (module docstring).  ``pagers`` maps a name to a 1-lane pager (the
    backbone's generic state, the MTP alignment layer's); every pager's layout has the same context, which
    ``chunk_rows`` divides."""

    def __init__(self, pagers: Mapping[str, Qwen38TTNNLanePager], *, chunk_rows: int) -> None:
        if not pagers:
            raise ValueError("the snapshot store needs at least one pager")
        contexts = {pager.layout.allocated_context for pager in pagers.values()}
        if len(contexts) != 1:
            raise ValueError(f"the store's pagers must share one context, got {sorted(contexts)}")
        if any(pager.layout.lanes != 1 for pager in pagers.values()):
            raise ValueError("the snapshot store moves 1-lane layouts")
        context = contexts.pop()
        if isinstance(chunk_rows, bool) or type(chunk_rows) is not int or chunk_rows < 1 or context % chunk_rows:
            raise ValueError(f"snapshot chunk rows must divide the context {context}, got {chunk_rows!r}")
        self.pagers = dict(pagers)
        self.context = context
        self.chunk_rows = chunk_rows
        first = next(iter(self.pagers.values()))
        self.mesh = first.mesh_device
        kv = next((pager.families["kv"] for pager in self.pagers.values() if "kv" in pager.families), None)
        if kv is None:
            raise ValueError("the snapshot store's pagers hold no KV cache")
        self.kv_family = Qwen38LaneFamily(
            "kv", (1, 1, chunk_rows, KV_WIDTH), kv.shard_dim, kv.placement, kv.dtype, kv.layout
        )
        self.kv_layers = {name: len(pager.layout.kv) for name, pager in self.pagers.items()}
        # The templates the pooled buffers copy (their per-device spec and topology): made on first use; each is also
        # the first buffer of its pool.
        self._chunk_template: Any = None
        self._pack_templates: dict[str, dict[str, Any]] | None = None
        self.chunk_pool: list[Any] = []
        self.pack_pool: list[dict[str, dict[str, Any]]] = []
        self.chunks_allocated = 0
        self.packs_allocated = 0
        self.chunks_live = 0
        self.packs_live = 0
        self._chunk_bytes: int | None = None
        self._pack_bytes: int | None = None

    # -- sizes ---------------------------------------------------------------------------------

    def chunks(self, position: int) -> int:
        """The KV chunks of a snapshot at ``position``: the rows below it, rounded up to a whole chunk."""

        if isinstance(position, bool) or type(position) is not int or not 0 < position <= self.context:
            raise ValueError(f"snapshot position must be an int in [1, {self.context}], got {position!r}")
        return -(-position // self.chunk_rows)

    def complete_chunks(self, position: int) -> int:
        """The chunks wholly below ``position`` (the ones another snapshot may share)."""

        return position // self.chunk_rows

    @property
    def total_kv_layers(self) -> int:
        return sum(self.kv_layers.values())

    @property
    def chunk_bytes(self) -> int:
        """Host bytes of one KV chunk (every device's shard)."""

        if self._chunk_bytes is None:
            self._chunk_bytes = host_tensor_bytes(self._template_chunk())
        return self._chunk_bytes

    @property
    def pack_bytes(self) -> int:
        """Host bytes of one snapshot's pack sets (every pager's families, every device's shard)."""

        if self._pack_bytes is None:
            self._pack_bytes = sum(
                host_tensor_bytes(tensor) for packs in self._template_packs().values() for tensor in packs.values()
            )
        return self._pack_bytes

    def bytes_needed(self, position: int, shared_chunks: int = 0) -> int:
        """Host bytes a save at ``position`` adds with ``shared_chunks`` leading chunks taken from a donor."""

        return self.pack_bytes + (self.chunks(position) - shared_chunks) * self.total_kv_layers * self.chunk_bytes

    def snapshot_bytes(self, snapshot: Qwen38HostSnapshot) -> int:
        """Host bytes ``snapshot`` references (its packs and every chunk, shared ones included)."""

        return (
            self.pack_bytes + sum(len(layer) for layers in snapshot.kv.values() for layer in layers) * self.chunk_bytes
        )

    @property
    def live_bytes(self) -> int:
        """Host bytes some snapshot references."""

        return self.packs_live * self.pack_bytes + self.chunks_live * self.chunk_bytes

    @property
    def allocated_bytes(self) -> int:
        """Host bytes the store holds, live and pooled."""

        return self.packs_allocated * self.pack_bytes + self.chunks_allocated * self.chunk_bytes

    @property
    def pooled_bytes(self) -> int:
        """Host bytes allocated and free for reuse."""

        return len(self.pack_pool) * self.pack_bytes + len(self.chunk_pool) * self.chunk_bytes

    # -- the pools -------------------------------------------------------------------------------

    def _template_chunk(self):
        if self._chunk_template is None:
            self._chunk_template = self.kv_family.allocate(self.mesh, device=False)
            self.chunk_pool.append(self._chunk_template)
            self.chunks_allocated += 1
        return self._chunk_template

    def _template_packs(self) -> dict[str, dict[str, Any]]:
        if self._pack_templates is None:
            self._pack_templates = {
                name: {
                    family_name: family.allocate(self.mesh, device=False)
                    for family_name, family in pager.families.items()
                    if family_name != "kv"
                }
                for name, pager in self.pagers.items()
            }
            self.pack_pool.append(self._pack_templates)
            self.packs_allocated += 1
        return self._pack_templates

    def _acquire_chunk(self) -> Qwen38HostChunk:
        self._template_chunk()
        if self.chunk_pool:
            tensor = self.chunk_pool.pop()
        else:
            tensor = host_tensor_like(self._chunk_template, self.mesh)
            self.chunks_allocated += 1
        self.chunks_live += 1
        return Qwen38HostChunk(tensor, refs=1)

    def _acquire_packs(self) -> dict[str, dict[str, Any]]:
        templates = self._template_packs()
        if self.pack_pool:
            packs = self.pack_pool.pop()
        else:
            packs = {
                name: {family_name: host_tensor_like(template, self.mesh) for family_name, template in sets.items()}
                for name, sets in templates.items()
            }
            self.packs_allocated += 1
        self.packs_live += 1
        return packs

    def _drop_chunk(self, chunk: Qwen38HostChunk) -> int:
        chunk.refs -= 1
        if chunk.refs < 0:
            raise RuntimeError("a host KV chunk was released more often than it was held")
        if chunk.refs:
            return 0
        self.chunk_pool.append(chunk.tensor)
        self.chunks_live -= 1
        return self.chunk_bytes

    def release(self, snapshot: Qwen38HostSnapshot) -> int:
        """``snapshot``'s packs and the chunks no other snapshot holds back to the pools; the bytes freed."""

        if snapshot.released:
            return 0
        snapshot.released = True
        freed = 0
        for layers in snapshot.kv.values():
            for layer in layers:
                for chunk in layer:
                    freed += self._drop_chunk(chunk)
        snapshot.kv = {}
        if snapshot.packs:
            if len(self.pack_pool) < PACK_POOL_MAX or snapshot.packs is self._pack_templates:
                self.pack_pool.append(snapshot.packs)
            else:
                self.packs_allocated -= 1  # dropped: its buffers go back to the system
            self.packs_live -= 1
            freed += self.pack_bytes
            snapshot.packs = {}
        return freed

    def reserve(self, chunk_count: int, pack_sets: int = 0) -> dict[str, Any]:
        """The pools filled to ``chunk_count`` chunks and ``pack_sets`` pack sets (at most ``PACK_POOL_MAX``, the idle
        sets kept) at start (``--snapshot-cache-reserve-gb``), and every pooled buffer then written once from the
        device, so no later save pays for a buffer's first use.  A first use is the page faults of a new buffer and,
        with the IOMMU translating, tt-metal's pin of each device shard: a host copy pins its target in the
        pinned-memory cache (``TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES``, 4 GiB unless set) and later copies into it
        are direct device writes, while the cache keeps it.  Under a limit smaller than the pools the cache evicts, so a
        save re-pins what it takes; in passthrough nothing is pinned and only the page faults move here.  The bytes
        written are overwritten by the save that takes the buffer (pooled buffers hold nothing).  Returns the start-up
        record."""

        if isinstance(chunk_count, bool) or type(chunk_count) is not int or chunk_count < 0:
            raise ValueError(f"reserve takes a chunk count >= 0, got {chunk_count!r}")
        if isinstance(pack_sets, bool) or type(pack_sets) is not int or not 0 <= pack_sets <= PACK_POOL_MAX:
            raise ValueError(f"reserve takes 0..{PACK_POOL_MAX} pack sets, got {pack_sets!r}")
        started = time.perf_counter_ns()
        self._template_chunk()
        while self.chunks_allocated < chunk_count:
            self.chunk_pool.append(host_tensor_like(self._chunk_template, self.mesh))
            self.chunks_allocated += 1
        templates = self._template_packs()
        while self.packs_allocated < pack_sets:
            self.pack_pool.append(
                {
                    name: {family_name: host_tensor_like(template, self.mesh) for family_name, template in sets.items()}
                    for name, sets in templates.items()
                }
            )
            self.packs_allocated += 1
        allocated = time.perf_counter_ns()
        first = next(iter(self.pagers.values()))
        with ttnn.corruptible_allocation_scope(self.mesh):
            # Any chunk-shaped device rows will do: the first KV cache's leading rows, read into every pooled chunk.
            part = slice_owned(first.layout.kv[0], (0, 0, 0, 0), (1, 1, self.chunk_rows, KV_WIDTH))
            try:
                for index, tensor in enumerate(self.chunk_pool, start=1):
                    ttnn.copy_device_to_host_tensor(part, tensor, blocking=False, cq_id=first.cq_id)
                    if index % 256 == 0:
                        first._fence()
                first._fence()
            finally:
                _deallocate(part)
            for packs in self.pack_pool:
                for name, pager in self.pagers.items():
                    for family_name, pack in pager.packs.items():
                        ttnn.copy_device_to_host_tensor(
                            pack, packs[name][family_name], blocking=False, cq_id=pager.cq_id
                        )
                    pager._fence()
        written = time.perf_counter_ns()
        return {
            "chunks": len(self.chunk_pool),
            "pack_sets": len(self.pack_pool),
            "bytes": self.pooled_bytes,
            "allocate_s": round((allocated - started) / 1e9, 2),
            "write_s": round((written - allocated) / 1e9, 2),
        }

    def trim(self) -> int:
        """Every pooled buffer freed (the templates kept); the bytes returned to the allocator."""

        freed = 0
        keep_chunk = [t for t in self.chunk_pool if t is self._chunk_template]
        freed += (len(self.chunk_pool) - len(keep_chunk)) * (self._chunk_bytes or 0)
        self.chunks_allocated -= len(self.chunk_pool) - len(keep_chunk)
        self.chunk_pool = keep_chunk
        keep_packs = [p for p in self.pack_pool if p is self._pack_templates]
        freed += (len(self.pack_pool) - len(keep_packs)) * (self._pack_bytes or 0)
        self.packs_allocated -= len(self.pack_pool) - len(keep_packs)
        self.pack_pool = keep_packs
        return freed

    # -- the moves -----------------------------------------------------------------------------

    def _layers(self, name: str, layers: Mapping[str, Sequence[int]] | None) -> tuple[int, ...]:
        count = self.kv_layers[name]
        if layers is None:
            return tuple(range(count))
        chosen = tuple(layers.get(name, ()))
        if len(set(chosen)) != len(chosen) or any(type(layer) is not int or not 0 <= layer < count for layer in chosen):
            raise ValueError(f"snapshot KV layers of {name} must be distinct indices in [0, {count}), got {chosen!r}")
        return chosen

    def hold(self, snapshot: Qwen38HostSnapshot, count: int) -> dict[str, list[list[Qwen38HostChunk]]]:
        """The first ``count`` chunks of every KV layer of ``snapshot``, held (counted) for a later :meth:`save`: they
        outlive ``snapshot``'s release until that save takes them over, or :meth:`unhold` lets them go."""

        if snapshot.released:
            raise ValueError("cannot hold the chunks of a released snapshot")
        if (
            isinstance(count, bool)
            or type(count) is not int
            or not 0 <= count <= self.complete_chunks(snapshot.position)
        ):
            raise ValueError(
                f"held chunks must be an int in [0, {self.complete_chunks(snapshot.position)}] for a snapshot at "
                f"{snapshot.position}, got {count!r}"
            )
        held = {name: [list(layer[:count]) for layer in layers] for name, layers in snapshot.kv.items()}
        for layers in held.values():
            for layer in layers:
                for chunk in layer:
                    chunk.refs += 1
        return held

    def unhold(self, held: Mapping[str, Sequence[Sequence[Qwen38HostChunk]]]) -> None:
        for layers in held.values():
            for layer in layers:
                for chunk in layer:
                    self._drop_chunk(chunk)

    def save(
        self,
        position: int,
        *,
        held: Mapping[str, Sequence[Sequence[Qwen38HostChunk]]] | None = None,
        layers: Mapping[str, Sequence[int]] | None = None,
    ) -> Qwen38HostSnapshot:
        """The state at ``position`` (the device position is the caller's) into a new snapshot: every pager's packs,
        then every KV cache's chunks below ``position``, the leading ones taken over from ``held`` (:meth:`hold`'s
        result: the same count for every layer, wholly below ``position``; the caller vouches that their ids agree;
        the save owns those holds from here, also when it fails).  ``layers`` limits the KV to those layers per pager
        (the warm-up's round trip; such a snapshot restores only them)."""

        shared = 0
        try:
            chunks = self.chunks(position)
            if held:
                if (
                    layers is not None
                    or set(held) != set(self.pagers)
                    or any(len(held[name]) != self.kv_layers[name] for name in self.pagers)
                ):
                    raise ValueError("held chunks must cover every KV layer of every pager (and no layers limit)")
                counts = {len(layer) for rows in held.values() for layer in rows}
                if len(counts) != 1:
                    raise ValueError(f"held chunks must be one count for every layer, got {sorted(counts)}")
                shared = counts.pop()
                if shared > self.complete_chunks(position):
                    raise ValueError(f"{shared} held chunks past the complete chunks below {position}")
        except ValueError:
            if held:
                self.unhold(held)
            raise
        snapshot = Qwen38HostSnapshot(position, packs=self._acquire_packs())
        # The holds become the snapshot's references: placed into its rows before any device work, so a failure
        # below releases them with it.
        for name in self.pagers:
            snapshot.kv[name] = [list(layer) for layer in held[name]] if held else []
        try:
            with ttnn.corruptible_allocation_scope(self.mesh):
                for name, pager in self.pagers.items():
                    pager._run_pack(0)
                    pager._fence()
                    for family_name, pack in pager.packs.items():
                        ttnn.copy_device_to_host_tensor(
                            pack, snapshot.packs[name][family_name], blocking=False, cq_id=pager.cq_id
                        )
                    chosen = self._layers(name, layers)
                    if not held:
                        snapshot.kv[name] = [[] for _ in chosen]
                    for row, layer in zip(snapshot.kv[name], chosen):
                        cache = pager.layout.kv[layer]
                        parts = []
                        for index in range(shared, chunks):
                            start = index * self.chunk_rows
                            part = slice_owned(cache, (0, 0, start, 0), (1, 1, start + self.chunk_rows, KV_WIDTH))
                            parts.append(part)
                            chunk = self._acquire_chunk()
                            row.append(chunk)
                            ttnn.copy_device_to_host_tensor(part, chunk.tensor, blocking=False, cq_id=pager.cq_id)
                        pager._fence()
                        _deallocate(*parts)
                    pager._fence()  # the packs' copies, when no KV chunk followed
        except BaseException:
            self.release(snapshot)
            raise
        return snapshot

    def restore(self, snapshot: Qwen38HostSnapshot, *, layers: Mapping[str, Sequence[int]] | None = None) -> float:
        """``snapshot`` back into the layouts: every pager's packs unpacked, every held KV chunk written at its rows
        (``layers``: the layers a ``layers`` save held).  Returns the wall ms."""

        if snapshot.released:
            raise RuntimeError("cannot restore a released snapshot")
        started = time.perf_counter_ns()
        with ttnn.corruptible_allocation_scope(self.mesh):
            for name, pager in self.pagers.items():
                for family_name, pack in pager.packs.items():
                    ttnn.copy_host_to_device_tensor(snapshot.packs[name][family_name], pack, cq_id=pager.cq_id)
                pager._fence()
                pager._run_unpack(0)
                chosen = self._layers(name, layers)
                held = snapshot.kv.get(name, [])
                if len(held) != len(chosen):
                    raise RuntimeError(
                        f"snapshot holds {len(held)} KV layers of {name}, the restore wants {len(chosen)}"
                    )
                for layer, chunks in zip(chosen, held):
                    cache = pager.layout.kv[layer]
                    for index, chunk in enumerate(chunks):
                        part = ttnn.to_device(chunk.tensor, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        _landed(
                            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                                cache, part, 0, 0, 1, index * self.chunk_rows, qsa_module.STAGING_AXIS
                            ),
                            cache,
                            f"snapshot {name} kv[{layer}] chunk {index} write",
                        )
                        _deallocate(part)
                pager._fence()
        return (time.perf_counter_ns() - started) / 1e6

    def warm(self, read_rows) -> dict[str, Any]:
        """The compile and proof at start (misses allowed): one round trip over the whole context through the
        first KV layer of every pager (a chunk's slice and write programs are keyed by its rows and the cache's spec,
        which every layer shares) and every pack; ``read_rows(tensor)`` reads a device tensor's per-device torch
        tensors, compared bitwise before and after on each first KV cache and the first recurrent state.  The
        snapshot is released (its buffers stay pooled: a first save allocates nothing)."""

        layers = {name: (0,) for name in self.pagers}
        watched = {f"{name} kv[0]": pager.layout.kv[0] for name, pager in self.pagers.items()}
        for name, pager in self.pagers.items():
            if pager.layout.recurrent:
                watched[f"{name} recurrent[0]"] = pager.layout.recurrent[0]
        ttnn.synchronize_device(self.mesh)
        before = {label: read_rows(tensor) for label, tensor in watched.items()}
        started = time.perf_counter_ns()
        snapshot = self.save(self.context, layers=layers)
        saved = time.perf_counter_ns()
        self.restore(snapshot, layers=layers)
        ttnn.synchronize_device(self.mesh)
        restored = time.perf_counter_ns()
        self.release(snapshot)
        for label, tensor in watched.items():
            for device, (expected, actual) in enumerate(zip(before[label], read_rows(tensor), strict=True)):
                bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
                if not torch.equal(expected.contiguous().view(bits), actual.contiguous().view(bits)):
                    raise RuntimeError(
                        f"snapshot round trip: {label} on device {device} differs after the restore: max abs "
                        f"{float((actual.float() - expected.float()).abs().max())}"
                    )
        return {
            "save_ms": round((saved - started) / 1e6, 1),
            "restore_ms": round((restored - saved) / 1e6, 1),
            "checked": sorted(watched),
            "chunk_bytes": self.chunk_bytes,
            "pack_bytes": self.pack_bytes,
        }


__all__ = [
    "PACK_POOL_MAX",
    "Qwen38HostChunk",
    "Qwen38HostSnapshot",
    "Qwen38TTNNSnapshotStore",
    "host_tensor_bytes",
]
