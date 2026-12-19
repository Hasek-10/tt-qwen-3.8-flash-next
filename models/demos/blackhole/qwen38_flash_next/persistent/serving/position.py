# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Everything one decode step at position ``P`` derives from ``P``, in one place.

Production keeps ``P`` on the device (``ttnn/contracts.py:552``, ``Qwen38TTNNDevicePosition``) and derives the
per-token inputs with device ops (``ttnn/qsa.py:979``, ``derive_qsa_position_inputs``). The persistent QSA launch
takes ``P`` as a runtime argument and derives the same quantities on the host (``persistent/qstep.py:283-285``,
``QsaStep.pieces``). This module states both derivations as plain functions, so that

- the server side can tell which runtime values a captured trace bakes in, and which of them change inside one
  residue class (those are the kernel-side work of a position-generic step, SERVING.md section 5);
- the host bookkeeping (``PositionTracker``) has one rule set for the takeover, the advance and the limits.

Constants carry the file:line they mirror. Production lines are under
``/data/flash-next/models/demos/blackhole/qwen38_flash_next/``; spike lines are under ``persistent/``.
"""

from __future__ import annotations

import dataclasses
from typing import Iterable

# ---------------------------------------------------------------------------------------------------- production
COMPRESS_RATIO = 4  # ttnn/qsa.py:104: one compressed block is four positions
TOKEN_BUDGET = 2048  # ttnn/qsa.py:105
BLOCK_TOPK = TOKEN_BUDGET // COMPRESS_RATIO  # ttnn/qsa.py:106: 512 kept blocks at most
CACHE_WRITE_ROWS = 32  # ttnn/qsa.py:130: the K|V staging tile's rows
KV_ROW_MASK = CACHE_WRITE_ROWS - 1  # ttnn/qsa.py:154
KV_BLOCK_START_MASK = 0xFFFFFFFF ^ KV_ROW_MASK  # ttnn/qsa.py:155
CONV_KERNEL_SIZE = 4  # ttnn/gdn.py:74: the GDN conv ring's slots
RESIDUE_CLASSES = 4  # tools/qwen38_chat_session.py:175: decode traces per HEAD and per TAIL
BACKBONE_LAYERS = 48  # ttnn/layer.py:91
# ttnn/model.py:117: three GDN ("linear_attention") layers, then one QSA ("full_attention") layer, twelve times
QSA_LAYERS = tuple(range(3, BACKBONE_LAYERS, 4))
GDN_LAYERS = tuple(i for i in range(BACKBONE_LAYERS) if i % 4 != 3)
GENERIC_HEAD_LAYERS = 1  # ttnn/model.py:127: HEAD is the embedding and layer 0
PLE_CHECKPOINT_LAYER = 1  # ttnn/layer.py:102: TAIL's first layer adds the host-written PLE row

# ---------------------------------------------------------------------------------------------------- spike
RING = 4  # persistent/bench.py:47: chips on the 1x4 line
BANKS, R = 8, 5  # persistent/layer.py:35: DRAM banks a chip, streamers a bank
STREAMERS = BANKS * R  # persistent/layer.py:36
MAX_ROWS = 16  # persistent/qcore.py:48: key tile rows a streamer scores, at most (the runtime-argument padding)
BLOCKS_PER_TILE_ROW = 32  # a key tile row is 32 compressed blocks
KV_PAGE_BYTES = 1024  # one ROW_MAJOR K|V row: 512 bf16 values (NOTES.md section 23)


class PositionError(ValueError):
    """A position outside what the allocation, the launch or the takeover rule admits."""


def _require_position(position: int, label: str = "position") -> int:
    if isinstance(position, bool) or not isinstance(position, int) or position < 0:
        raise PositionError(f"{label} must be a non-negative int, got {position!r}")
    return position


# ---------------------------------------------------------------------------------------------------- the rows plan
def plan_rows(tile_rows: int, *, ring: int = RING, streamers: int = STREAMERS) -> list[list[list[int]]]:
    """Per chip, per streamer: the key tile rows it scores (``persistent/qstep.py:120-126``, the same rule)."""

    plan = [[[] for _ in range(streamers)] for _ in range(ring)]
    for r in range(tile_rows):
        plan[r % ring][(r // ring) % streamers].append(r)
    return plan


def streamer_rows(tile_rows: int, chip: int, streamer: int, *, ring: int = RING, streamers: int = STREAMERS) -> list[int]:
    """The same plan in closed form, as a kernel would compute it from ``tile_rows`` alone: ``r = chip + ring *
    (streamer + streamers * k)`` for ``k = 0, 1, ...`` while ``r < tile_rows``."""

    out, k = [], 0
    while True:
        r = chip + ring * (streamer + streamers * k)
        if r >= tile_rows:
            return out
        out.append(r)
        k += 1


def key_tile_rows(complete_blocks: int) -> int:
    """Key tile rows holding ``complete_blocks`` complete blocks (``-(-complete // 32)``, ``qstep.py:286``)."""

    return -(-complete_blocks // BLOCKS_PER_TILE_ROW)


def rows_per_streamer_max(tile_rows: int, *, ring: int = RING, streamers: int = STREAMERS) -> int:
    """The most tile rows any streamer scores (what ``QsaStep.rows_plan`` checks against ``MAX_ROWS``)."""

    return -(-tile_rows // (ring * streamers)) if tile_rows else 0


def max_supported_position(*, max_rows: int = MAX_ROWS, ring: int = RING, streamers: int = STREAMERS) -> int:
    """The largest ``P`` whose rows plan fits ``max_rows`` a streamer: ``(P + 1) // 4`` complete blocks must fit
    ``ring * streamers * max_rows`` tile rows of 32 blocks."""

    blocks = ring * streamers * max_rows * BLOCKS_PER_TILE_ROW
    return COMPRESS_RATIO * (blocks + 1) - 2


# ---------------------------------------------------------------------------------------------------- the hub ring
RING_TILE_BYTES = 4096  # persistent/qstep.py:59-60: one 4 KB tile a QSA layer at QH["RING"] + q * 4096
RING_SLOT_BYTES = 512  # 128 fp32 values a slot (the raw key's four projection rows of 32)
RING_PAIR_BASE = 2048  # the swapped first 64 values, 64 fp32 a slot
RING_PAIR_SLOT_BYTES = 256


def ring_places(n: int, position: int) -> tuple[int, int]:
    """For projection output row ``n`` (4..7: the raw index key's rows of 32 values), the byte offsets inside the
    layer's ring tile where the streamers write it, and where its swapped copy goes (0: nowhere). The ring branch of
    ``persistent/qstep.py:129-147`` (``row_places``), relative to the tile."""

    if not 4 <= n < 8:
        raise ValueError(f"raw index key rows are projection rows 4..7, got {n}")
    _require_position(position)
    t = n - 4
    slot = position % COMPRESS_RATIO
    main = slot * RING_SLOT_BYTES + t * 128
    pair = RING_PAIR_BASE + slot * RING_PAIR_SLOT_BYTES + (1 - t) * 128 if t < 2 else 0
    return main, pair


# ---------------------------------------------------------------------------------------------------- one step
@dataclasses.dataclass(frozen=True)
class StepArgs:
    """What a decode step at ``position`` derives from it. Fields are grouped by where each is used."""

    position: int
    rope_shift: int
    # residue class: a trace of production's generic body is captured once per class (tools/qwen38_chat_session.py:2604)
    residue: int
    # the QSA launch's runtime values (persistent/qstep.py:283-285, 309, 324, 333)
    complete: int  # complete compressed blocks, (P + 1) // 4
    tail_rows: int  # positions of the open block including P, (P + 1) % 4
    completing: bool  # P % 4 == 3: this token completes block P // 4
    hub_tail_arg: int  # ``complete if tail_rows else 0`` in the hub's runtime arguments
    tile_rows: int  # key tile rows to score
    max_rows: int  # the most rows a streamer scores
    selected_blocks: int  # min(complete, 512): the blocks the selection keeps
    # the K|V row (NOTES.md section 23: row p in bank p mod 8 at offset (p div 8) x 1,024)
    kv_bank: int
    kv_offset: int
    # production's generic writes (ttnn/qsa.py:5272-5309, 4845-4895)
    kv_block_start: int  # P & ~31: the cache row the staging tile is written at
    kv_staging_row: int  # P % 32
    ring_slot: int  # P % 4: the raw-key ring row (production) and the hub ring slot (spike)
    block_index: int  # P // 4: the compressed row production rewrites every token
    # the selection's expanded rows (ttnn/qsa.py:1040-1047): lo kept-block positions, then the causal tail
    expanded_lo: int
    expanded_hi: int
    # the GDN conv ring (ttnn/gdn.py:712-718) with conv_phase == P % 4: three older slots oldest first, then the
    # slot that receives this token
    conv_older: tuple[int, int, int]
    conv_newest: int
    # the RoPE table rows (ttnn/model.py:2537-2541): P - S and (P & ~3) - S
    rope_row: int
    rope_block_start_row: int


def step_args(position: int, *, rope_shift: int = 0, allocated_context: int | None = None) -> StepArgs:
    _require_position(position)
    _require_position(rope_shift, "rope_shift")
    if rope_shift > position & ~(COMPRESS_RATIO - 1):
        # ttnn/contracts.py:569-575: S <= P & ~3
        raise PositionError(f"rotary shift {rope_shift} exceeds P & ~3 = {position & ~3}")
    if allocated_context is not None and position >= allocated_context:
        raise PositionError(f"position {position} is outside the allocation of {allocated_context}")
    complete = (position + 1) // COMPRESS_RATIO
    tail_rows = position + 1 - COMPRESS_RATIO * complete
    tile_rows = key_tile_rows(complete)
    selected = min(complete, BLOCK_TOPK)
    phase = position % CONV_KERNEL_SIZE
    return StepArgs(
        position=position,
        rope_shift=rope_shift,
        residue=position % RESIDUE_CLASSES,
        complete=complete,
        tail_rows=tail_rows,
        completing=position % COMPRESS_RATIO == COMPRESS_RATIO - 1,
        hub_tail_arg=complete if tail_rows else 0,
        tile_rows=tile_rows,
        max_rows=rows_per_streamer_max(tile_rows),
        selected_blocks=selected,
        kv_bank=position % BANKS,
        kv_offset=(position // BANKS) * KV_PAGE_BYTES,
        kv_block_start=position & KV_BLOCK_START_MASK,
        kv_staging_row=position & KV_ROW_MASK,
        ring_slot=position % COMPRESS_RATIO,
        block_index=position // COMPRESS_RATIO,
        expanded_lo=COMPRESS_RATIO * selected,
        expanded_hi=COMPRESS_RATIO * selected + ((position + 1) & (COMPRESS_RATIO - 1)),
        conv_older=tuple((phase + 1 + i) % CONV_KERNEL_SIZE for i in range(CONV_KERNEL_SIZE - 1)),
        conv_newest=phase,
        rope_row=position - rope_shift,
        rope_block_start_row=(position & ~(COMPRESS_RATIO - 1)) - rope_shift,
    )


# Which runtime values of the QSA launch a trace may bake in. A trace of production's generic body is captured once
# per residue class and replayed at every position of that class (tools/qwen38_chat_session.py:1297-1306), so a
# value that is a function of P % 4 alone can stay a runtime argument; any other must be read on the device.
QSA_LAUNCH_VALUES = ("position", "complete", "tail_rows", "completing", "hub_tail_arg", "tile_rows", "kv_bank", "kv_offset",
                     "ring_slot", "rope_row", "rope_block_start_row")


def values_varying_within_residue(positions: Iterable[int], names: Iterable[str] = QSA_LAUNCH_VALUES) -> set[str]:
    """The names among ``names`` whose value differs between two positions of the same residue class."""

    seen: dict[tuple[str, int], object] = {}
    varying: set[str] = set()
    for p in positions:
        args = step_args(p)
        for name in names:
            key = (name, args.residue)
            value = getattr(args, name)
            if key in seen and seen[key] != value:
                varying.add(name)
            seen.setdefault(key, value)
    return varying


# ---------------------------------------------------------------------------------------------------- bookkeeping
@dataclasses.dataclass
class PositionTracker:
    """The host's mirror of ``P`` for one session.

    ``position`` is the position the next step decodes: production's session keeps it equal to
    ``len(session.committed)`` and checks it against the device scalar after every request
    (tools/qwen38_chat_session.py:2049-2054). ``persistent_from`` is where the persistent path took over (None while
    production's body decodes). ``block_boundary_takeover`` is the rule of ``QsaStep.install`` today
    (persistent/qstep.py:411-412: the launch takes over only when the open block is empty); a handover that writes the
    hub's ring tile (state_map.hub_ring_image) lifts it.
    """

    allocated_context: int
    position: int = 0
    rope_shift: int = 0
    persistent_from: int | None = None
    block_boundary_takeover: bool = True

    def __post_init__(self):
        if self.allocated_context <= 0 or self.allocated_context % CACHE_WRITE_ROWS:
            raise PositionError(f"allocated context must be a positive multiple of {CACHE_WRITE_ROWS}, got {self.allocated_context}")
        if self.allocated_context - 1 > max_supported_position():
            raise PositionError(f"the QSA launch's rows plan covers positions up to {max_supported_position()}, "
                                f"not an allocation of {self.allocated_context}")
        _require_position(self.position)

    @property
    def residue(self) -> int:
        return self.position % RESIDUE_CLASSES

    @property
    def remaining(self) -> int:
        return self.allocated_context - self.position

    def args(self) -> StepArgs:
        return step_args(self.position, rope_shift=self.rope_shift, allocated_context=self.allocated_context)

    def reset(self, position: int = 0, rope_shift: int = 0) -> None:
        _require_position(position)
        if position > self.allocated_context:
            raise PositionError(f"position {position} is past the allocation of {self.allocated_context}")
        step_args(position, rope_shift=rope_shift)  # the shift rule
        self.position, self.rope_shift, self.persistent_from = position, rope_shift, None

    def steps_to_block_boundary(self) -> int:
        """Production 1-row steps still needed before the persistent launch may take over under the block rule."""

        return (-self.position) % COMPRESS_RATIO

    def can_take_over(self) -> bool:
        return self.remaining > 0 and (not self.block_boundary_takeover or self.position % COMPRESS_RATIO == 0)

    def take_over(self) -> int:
        if self.persistent_from is not None:
            raise PositionError(f"the persistent path already decodes (since position {self.persistent_from})")
        if not self.can_take_over():
            raise PositionError(f"the persistent path cannot take over at position {self.position} "
                                f"({self.steps_to_block_boundary()} steps to a block boundary, {self.remaining} positions left)")
        self.persistent_from = self.position
        return self.position

    def hand_back(self) -> int:
        if self.persistent_from is None:
            raise PositionError("the persistent path is not decoding")
        self.persistent_from = None
        return self.position

    def advance(self, count: int = 1) -> StepArgs:
        """After ``count`` steps were enqueued: the arguments of the last one, then ``P += count``."""

        if count <= 0:
            raise PositionError(f"advance count must be positive, got {count}")
        if self.position + count > self.allocated_context:
            raise PositionError(f"{count} steps from position {self.position} pass the allocation of {self.allocated_context}")
        last = step_args(self.position + count - 1, rope_shift=self.rope_shift, allocated_context=self.allocated_context)
        self.position += count
        return last

    def check_device(self, device_position: int) -> None:
        """Against the device scalar read back (``Qwen38TracedChain.position``, tools/qwen38_chat_session.py:2640)."""

        if device_position != self.position:
            raise PositionError(f"device position {device_position} vs host position {self.position}")
