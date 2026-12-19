# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Index maps between production's generic decode state and the persistent launches' layout, with numpy models of
both sides' per-token writes.

What is shared and what is not (SERVING.md section 3):

=========================  =====================================================  ===================================
State (per chip)           Production's generic state                              Persistent launches
=========================  =====================================================  ===================================
K|V cache                  ``packed_kv_cache`` ROW_MAJOR [A, 512], row = V | K     the same tensor; row ``P`` written
                           (ttnn/qsa.py:3787-3814, 5279)                           directly (NOTES.md section 23)
K|V staging                ``kv_staging`` TILE [32, 512]: rows P & ~31 .. P,      not kept: nothing to hand over,
                           written back whole every token (ttnn/qsa.py:5285-5309)  rebuilt to hand back
compressed index           ``compressed_index_cache`` TILE [A/4 + 32, 128]         the same tensor; written on
                           (row P // 4 rewritten every token)                      completion only
raw index-key ring         ``raw_key_ring`` TILE bf16 [32, 128], rows 0 .. P%4-1   the hub's L1, one fp32 tile a
                           (ttnn/qsa.py:4853-4858)                                 layer (persistent/qstep.py:136-138)
GDN recurrent state        fp32 [1, 12, 128, 128] (ttnn/gdn.py:611-700)            the same tensor
GDN conv ring              four bf16 [1, 1, 1, 2560] slots, ``conv_phase``         the same slots, taken from
                           (ttnn/gdn.py:712-718)                                   ``conv_window()`` (gdn_route.py:161)
=========================  =====================================================  ===================================

Everything here is numpy: the device tensors are modeled by arrays of their logical rows (the bank and offset maps
give the physical place). Nothing imports ttnn.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from . import position as pos

HEAD_DIM = 256  # ttnn/qsa.py:95
KV_ROW_VALUES = 2 * HEAD_DIM  # a packed row: the value, then the key (ttnn/qsa.py:5279: concat([value, key]))
INDEX_HEAD_DIM = 128  # ttnn/qsa.py:103
ROPE_DIM = 64  # ttnn/qsa.py:96: the rotated part of the block key; the hub keeps its halves swapped
BF16_BYTES, FP32_BYTES = 2, 4
GDN_HEADS_PER_CHIP, GDN_HEAD_DIM = 12, 128  # ttnn/gdn.py:66-67
GDN_QKV_WIDTH_PER_CHIP = 2560  # ttnn/gdn.py:73
PLE_CONV_SLOTS = 4  # the PLE layer's own conv ring (ttnn/model.py:2290-2294)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round float32 values to bfloat16 (round to nearest even), returned as float32."""

    a = np.ascontiguousarray(x, dtype=np.float32)
    bits = a.view(np.uint32).astype(np.uint64)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    out = rounded.astype(np.uint32).view(np.float32)
    return np.where(np.isnan(a), a, out)


# ---------------------------------------------------------------------------------------------------- the K|V cache
def kv_row_location(row: int) -> tuple[int, int]:
    """(DRAM bank, byte offset in the bank) of cache row ``row``: one 1,024-byte page a row, interleaved over the
    eight banks (NOTES.md section 23: row p in bank p mod 8 at offset (p div 8) x 1,024)."""

    pos._require_position(row, "row")
    return row % pos.BANKS, (row // pos.BANKS) * pos.KV_PAGE_BYTES


def kv_row_pack(value: np.ndarray, key: np.ndarray) -> np.ndarray:
    value, key = np.asarray(value, np.float32).reshape(-1), np.asarray(key, np.float32).reshape(-1)
    if value.size != HEAD_DIM or key.size != HEAD_DIM:
        raise ValueError(f"a K|V row is a {HEAD_DIM}-value value and key, got {value.size} and {key.size}")
    return np.concatenate([value, key])


def kv_row_unpack(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row = np.asarray(row).reshape(-1)
    if row.size != KV_ROW_VALUES:
        raise ValueError(f"a K|V row holds {KV_ROW_VALUES} values, got {row.size}")
    return row[:HEAD_DIM], row[HEAD_DIM:]


def generic_kv_write(cache: np.ndarray, staging: np.ndarray, row: np.ndarray, position: int) -> None:
    """Production's per-token write (ttnn/qsa.py:5272-5309): staging row ``P % 32`` takes the row (the one-hot
    select keeps the other 31), then the whole staging tile is written at cache row ``P & ~31``."""

    a = pos.step_args(position, allocated_context=cache.shape[0])
    staging[a.kv_staging_row] = row
    cache[a.kv_block_start : a.kv_block_start + pos.CACHE_WRITE_ROWS] = staging


def persistent_kv_write(cache: np.ndarray, row: np.ndarray, position: int) -> None:
    """The persistent launch's write: row ``P`` alone (NOTES.md section 23)."""

    pos.step_args(position, allocated_context=cache.shape[0])
    cache[position] = row


def staging_for_hand_back(cache: np.ndarray, position: int) -> np.ndarray:
    """The ``kv_staging`` tile production's body needs to decode at ``position`` after the persistent path wrote rows
    ``< position`` straight into the cache: rows ``0 .. P % 32 - 1`` are cache rows ``P & ~31 ..``; the rest are never
    read before being overwritten (they are zero here)."""

    a = pos.step_args(position, allocated_context=cache.shape[0])
    return staging_from_block(cache[a.kv_block_start : a.kv_block_start + pos.CACHE_WRITE_ROWS], position)


def staging_from_block(block_rows: np.ndarray, position: int) -> np.ndarray:
    """The same from the cache's 32-row block at ``P & ~31`` alone (what a device copy would read)."""

    block_rows = np.asarray(block_rows)
    if block_rows.shape[0] != pos.CACHE_WRITE_ROWS:
        raise ValueError(f"a staging block is {pos.CACHE_WRITE_ROWS} rows, got {block_rows.shape[0]}")
    staging = np.zeros_like(block_rows)
    keep = position & pos.KV_ROW_MASK
    staging[:keep] = block_rows[:keep]
    return staging


def chunk_handoff_staging(kept_kv: np.ndarray, prefilled: int) -> np.ndarray:
    """``kv_staging`` after production's chunk hand-off (ttnn/qsa.py:6530-6533): the last chunk's kept slab when the
    prompt ends inside a 32-row block, zero when the block is complete."""

    if prefilled % pos.CACHE_WRITE_ROWS:
        return np.array(kept_kv, copy=True)
    return np.zeros_like(kept_kv)


# ---------------------------------------------------------------------------------------------------- the compressed index
def block_key_location(block: int) -> tuple[int, int]:
    """(tile row, row in the tile) of compressed block ``block`` in the TILE ``compressed_index_cache``. The tensor has
    one extra tile row (ttnn/qsa.py:3787-3814: the indexer's fixed query window) that is never written."""

    pos._require_position(block, "block")
    return block // pos.BLOCKS_PER_TILE_ROW, block % pos.BLOCKS_PER_TILE_ROW


def valid_block_rows(position: int) -> int:
    """Blocks whose key is final before the step at ``position``: ``position // 4`` (both paths; production's
    open-block row holds finite garbage that its mask hides, ttnn/qsa.py:4863-4866)."""

    return pos._require_position(position) // pos.COMPRESS_RATIO


# ---------------------------------------------------------------------------------------------------- the raw-key ring
def ring_select_rows(prefilled: int) -> np.ndarray:
    """``qsa.chunk_handoff_ring_select_rows`` (ttnn/qsa.py:1843-1854) in numpy: row ``j < P % 4`` picks kept row
    ``P % 32 - P % 4 + j``."""

    pos._require_position(prefilled, "prefilled")
    select = np.zeros((pos.CACHE_WRITE_ROWS, pos.CACHE_WRITE_ROWS), np.float32)
    first = prefilled % pos.CACHE_WRITE_ROWS - prefilled % pos.COMPRESS_RATIO
    for row in range(prefilled % pos.COMPRESS_RATIO):
        select[row, first + row] = 1.0
    return select


def generic_ring_write(ring: np.ndarray, raw_key: np.ndarray, position: int) -> None:
    """Production's per-token ring write (ttnn/qsa.py:4853-4858): row ``P % 4`` takes the raw key, bf16."""

    ring[position % pos.COMPRESS_RATIO] = bf16_round(np.asarray(raw_key, np.float32).reshape(-1))


def generic_block_mean(ring: np.ndarray) -> np.ndarray:
    """Production's pooled key (ttnn/qsa.py:4868-4876): the 1/4-scaled sum over all 32 ring rows. Rows 4-31 must be
    exactly zero for this to be the block mean."""

    return ring.sum(axis=0) / pos.COMPRESS_RATIO


def open_block_keys_from_generic_ring(ring: np.ndarray, position: int) -> np.ndarray:
    """The raw keys of positions ``(P & ~3) .. P - 1`` in production's ring before the step at ``P``."""

    return np.array(ring[: position % pos.COMPRESS_RATIO], copy=True)


def generic_ring_from_open_keys(open_keys: np.ndarray, position: int) -> np.ndarray:
    """Production's ``raw_key_ring`` image for a hand-back at ``P``: rows ``0 .. P % 4 - 1`` the open block's keys
    rounded to bf16, every other row exactly zero (the form ``finish_prefill`` leaves, ttnn/qsa.py:6536-6545)."""

    open_keys = np.asarray(open_keys, np.float32).reshape(-1, INDEX_HEAD_DIM)
    if open_keys.shape[0] != position % pos.COMPRESS_RATIO:
        raise ValueError(f"position {position} has {position % 4} open-block keys, got {open_keys.shape[0]}")
    ring = np.zeros((pos.CACHE_WRITE_ROWS, INDEX_HEAD_DIM), np.float32)
    ring[: open_keys.shape[0]] = bf16_round(open_keys)
    return ring


RING_TILE_WORDS = pos.RING_TILE_BYTES // FP32_BYTES


def hub_ring_image(open_keys: np.ndarray, position: int) -> np.ndarray:
    """The QSA hub's ring tile for one layer (fp32 words, 4,096 bytes) holding the open block's raw keys before the step
    at ``P``: slot ``s`` at bytes ``s * 512`` (the key's four projection rows of 32), and the first 64 values with their
    halves swapped at ``2048 + s * 256`` (persistent/qstep.py:136-138). Slots ``>= P % 4`` are left zero: the streamers
    write them before the block completes."""

    open_keys = np.asarray(open_keys, np.float32).reshape(-1, INDEX_HEAD_DIM)
    if open_keys.shape[0] != position % pos.COMPRESS_RATIO:
        raise ValueError(f"position {position} has {position % 4} open-block keys, got {open_keys.shape[0]}")
    image = np.zeros(RING_TILE_WORDS, np.float32)
    for slot, key in enumerate(open_keys):
        for n in range(4, 8):
            t = n - 4
            main, pair = pos.ring_places(n, (position & ~3) + slot)
            image[main // FP32_BYTES : main // FP32_BYTES + 32] = key[t * 32 : t * 32 + 32]
            if pair:
                image[pair // FP32_BYTES : pair // FP32_BYTES + 32] = key[t * 32 : t * 32 + 32]
    return image


def open_keys_from_hub_ring(image: np.ndarray, position: int, *, check_pairs: bool = True) -> np.ndarray:
    """The inverse of :func:`hub_ring_image`: the open block's keys (fp32) read from a ring tile."""

    image = np.asarray(image, np.float32).reshape(-1)
    if image.size != RING_TILE_WORDS:
        raise ValueError(f"a ring tile is {RING_TILE_WORDS} fp32 words, got {image.size}")
    keys = []
    for slot in range(position % pos.COMPRESS_RATIO):
        base = slot * pos.RING_SLOT_BYTES // FP32_BYTES
        key = np.array(image[base : base + INDEX_HEAD_DIM], copy=True)
        if check_pairs:
            pb = (pos.RING_PAIR_BASE + slot * pos.RING_PAIR_SLOT_BYTES) // FP32_BYTES
            swapped = np.concatenate([key[32:64], key[0:32]])
            if not np.array_equal(image[pb : pb + ROPE_DIM], swapped):
                raise ValueError(f"ring tile slot {slot}: the swapped copy does not match the key")
        keys.append(key)
    return np.stack(keys) if keys else np.zeros((0, INDEX_HEAD_DIM), np.float32)


def hub_block_mean(image: np.ndarray) -> np.ndarray:
    """The block mean the hub takes on the completing token (NOTES.md section 23), from its four slots."""

    image = np.asarray(image, np.float32).reshape(-1)
    slots = [image[s * 128 : s * 128 + 128].astype(np.float64) for s in range(pos.COMPRESS_RATIO)]
    return (sum(slots) / pos.COMPRESS_RATIO).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- the GDN conv ring
def conv_window(conv_phase: int) -> tuple[int, int, int, int]:
    """``Qwen38TTNNGDNState.conv_window`` (ttnn/gdn.py:712-715) as slot indices: oldest first, the last receives the
    token."""

    if not 0 <= conv_phase < pos.CONV_KERNEL_SIZE:
        raise ValueError(f"conv phase must be in [0, {pos.CONV_KERNEL_SIZE}), got {conv_phase}")
    return tuple((conv_phase + 1 + i) % pos.CONV_KERNEL_SIZE for i in range(pos.CONV_KERNEL_SIZE))


def conv_phase_at(position: int) -> int:
    """The phase at ``P``: production resets it to 0 at position 0 (ttnn/gdn.py:727), advances it once a token
    (ttnn/gdn.py:717-718), and sets it to ``P % 4`` on every restore (ttnn/model.py:2366)."""

    return pos._require_position(position) % pos.CONV_KERNEL_SIZE


def gdn_launch_slots(conv_phase: int) -> tuple[tuple[int, int, int], int]:
    """The ``GdnHead`` operands: three older slots, oldest first, and the newest slot it writes
    (persistent/gdn_route.py:161: ``list(window[:3]), window[3]``)."""

    w = conv_window(conv_phase)
    return (w[0], w[1], w[2]), w[3]


# ---------------------------------------------------------------------------------------------------- sizes and costs
def gdn_state_bytes() -> int:
    """One GDN layer's recurrent state on one chip: 12 fp32 [128, 128] heads."""

    return GDN_HEADS_PER_CHIP * GDN_HEAD_DIM * GDN_HEAD_DIM * FP32_BYTES


def kv_cache_bytes(allocated_context: int) -> int:
    """One QSA layer's K|V cache on one chip."""

    return allocated_context * KV_ROW_VALUES * BF16_BYTES


def compressed_index_bytes(allocated_context: int) -> int:
    return (allocated_context // pos.COMPRESS_RATIO + pos.BLOCKS_PER_TILE_ROW) * INDEX_HEAD_DIM * BF16_BYTES


@dataclasses.dataclass(frozen=True)
class HandoffAction:
    what: str  # the state
    layers: tuple[int, ...]
    how: str  # "none" (same tensor, same meaning), "device copy", "L1 write" or "read"
    bytes_per_chip: int  # moved per chip, all layers together
    note: str


def handoff_plan(position: int, direction: str, *, ring_in_dram: bool = False) -> list[HandoffAction]:
    """What a handoff at ``P`` must move, and how much.

    ``direction``: ``"to_persistent"`` (after production's prefill or 1-row steps) or ``"to_production"`` (before
    production's body decodes again, e.g. a fallback or an MTP pass). ``ring_in_dram``: the persistent QSA launch keeps
    the open block's raw keys in production's ``raw_key_ring`` instead of the hub's L1 (a proposal, SERVING.md 3.4);
    then the ring needs nothing in either direction.
    """

    if direction not in ("to_persistent", "to_production"):
        raise ValueError(f"direction must be 'to_persistent' or 'to_production', got {direction!r}")
    a = pos.step_args(position)
    qsa, gdn = pos.QSA_LAYERS, pos.GDN_LAYERS
    open_rows = position % pos.COMPRESS_RATIO
    plan = [
        HandoffAction("K|V cache", qsa, "none", 0, "the same tensor; rows < P are complete on both paths"),
        HandoffAction("compressed index", qsa, "none", 0, f"the same tensor; blocks < {a.block_index} are final on both paths"),
        HandoffAction("GDN recurrent state", gdn, "none", 0, "the same tensor"),
        HandoffAction("GDN conv ring", gdn, "none", 0, f"the same slots; conv_phase stays P % 4 = {a.residue}"),
        HandoffAction("PLE conv ring", (pos.PLE_CHECKPOINT_LAYER,), "none", 0, "today's PLE ops on both paths"),
    ]
    if direction == "to_persistent":
        plan.append(HandoffAction("K|V staging", qsa, "none", 0, "not read by the persistent launch"))
        if ring_in_dram or open_rows == 0:
            plan.append(HandoffAction("raw-key ring", qsa, "none", 0,
                                      "kept in DRAM by the launch" if ring_in_dram else "the open block is empty at a block boundary"))
        else:
            ring_bytes = len(qsa) * pos.RING_TILE_BYTES
            plan.append(HandoffAction("raw-key ring", qsa, "L1 write", ring_bytes,
                                      f"{open_rows} raw keys a layer into the hub's ring tile (bf16 widened to fp32)"))
    else:
        staging_bytes = len(qsa) * 2 * a.kv_staging_row * KV_ROW_VALUES * BF16_BYTES  # read the rows, write the tile
        plan.append(HandoffAction("K|V staging", qsa, "device copy" if a.kv_staging_row else "none", staging_bytes,
                                  f"rebuild rows 0..{a.kv_staging_row - 1} from cache rows {a.kv_block_start}..{position - 1}"
                                  if a.kv_staging_row else "the staging block starts at P: nothing to rebuild"))
        if ring_in_dram:
            plan.append(HandoffAction("raw-key ring", qsa, "none", 0, "kept in DRAM by the launch"))
        else:
            ring_bytes = len(qsa) * (pos.RING_TILE_BYTES + pos.CACHE_WRITE_ROWS * INDEX_HEAD_DIM * BF16_BYTES)
            plan.append(HandoffAction("raw-key ring", qsa, "read" if open_rows else "device copy", ring_bytes,
                                      f"{open_rows} raw keys a layer from the hub's ring tile, rounded to bf16; rows past them zeroed"))
    return plan


def handoff_bytes(position: int, direction: str, *, ring_in_dram: bool = False) -> int:
    return sum(action.bytes_per_chip for action in handoff_plan(position, direction, ring_in_dram=ring_in_dram))
