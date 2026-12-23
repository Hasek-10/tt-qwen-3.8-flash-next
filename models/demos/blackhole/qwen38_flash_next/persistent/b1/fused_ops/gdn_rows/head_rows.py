# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The host side of GdnHeadRows (``b1/unified_kernels/gdn_head_rows.hpp``): the MTP verify rows of one GDN layer with the served
one-row head's operations over R rows, a value head on ``split`` (2 or 4) cores of a head group.  The gdn_rows op builds it with
``head="rows"`` (``pieces``); GdnRowsHead (``gdn_route.gdn_rows_pieces``) stays its default.

The conv's window (``layout``): q/k/v tile t's inputs are a block of R + 3 rows in each face column of a window tile (the three
history rows, then the R projection rows), ``blocks`` blocks a tile, ``np`` tiles.  The conv reads the window seen 0..3 rows down
against taps that repeat tile t's tap row over its block's rows (``pack_taps``), so row r of the block gets the one-row conv's
operands at step r.  ``emulate_conv`` is that arithmetic on the host, on the tiles' face layout, for the tests.

``pieces``' variants (gdn_head_rows.hpp's defines; each moves time, never a value): ``fused`` (GDN_HR_FUSED_CARRY, the next row's
decay made in this row's outer product, no carried copy), ``reader`` (GDN_HR_READER_WRITES, the prefix states written by NCRISC
after its reads, off the hubs' signals), ``depth`` (the new states the prefix buffer holds and the read-out rows the o buffer holds, 2 or
more: the prefix writes may trail the compute by depth - 1 rows), ``lean_gates`` (GDN_HR_LEAN_GATES, the gates' SFPU steps on
face 0 alone, two iterations: the served one-row head's own call), ``sender_gates`` (GDN_HR_SENDER_GATES, the group's sender
pushes its gates before its window's reads) and ``stamps`` (GDN_HR_STAMPS, the study build's per-phase stamps,
``stamp_names``/``stamp_phases``).

``ring`` (GDN_HR_RING) is where the conv history comes from: by default rows 0..2 of one history tensor, with ``ring`` the conv
ring's three older slots (row 0 of each, oldest first), as the one-row head reads them, so the rows and the one-row steps share
one ring (the host picks the slots by the position's residue).  The window gets the same bytes either way."""

from __future__ import annotations

import contextlib
import types

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

MAX_ROWS = 8  # the row-only SFPU steps cover rows 0..7 at GDN_ROW_SFPU 4
SPLITS = (2, 4)
HISTORY_ROWS, QKV_TILES, HIST_PIECE = 3, 12, 128
HIST_SLOT_PIECE = 64  # GDN_HR_RING: a slot's rows 0..1 of a face column, three pieces (the slots) a face column
FP32_COPY_CBS = (5, 7, 18, 19, 21, 22, 28)  # copy_tile operands moved to DST as exact fp32 (28: the carried state)
CB_HIST, CB_WIN, CB_SNEW, CB_OUTS, CB_SCARRY = 0, 1, 24, 25, 28
# GDN_HR_STAMPS: 64 words a RISC (slots NCRISC 0, BRISC 1, unpack 2, math 3 (unused), pack 4) after the history staging in CB_HIST,
# a stamps tensor page of 1,280 bytes a head core
STAMP_WORDS, STAMP_RISCS, STAMP_END = 64, 5, 63
STAMP_PAGES = 4 * STAMP_WORDS * STAMP_RISCS // HIST_PIECE


QKV_OUT = None  # ``qkv_out``: the tensor ``pieces`` gives the heads for the rows' q|k|v (GDN_HR_QKV_OUT)


@contextlib.contextmanager
def qkv_out(tensor):
    """While open, ``pieces`` builds the heads with GDN_HR_QKV_OUT: each group's sender writes the R projection rows' q|k|v, as
    it read them into its window, to rows 0..R-1 of ``tensor`` ([1, 1, 32, 2560] bf16 tiles in DRAM, the ring slots' buffer layout),
    for the commit's conv slots, in whole 64-byte DRAM grains (with an odd R, row R gets a window row that nothing reads).  Data
    movement only; needs ``ring`` and not ``reader``.  None leaves ``pieces`` as it is."""

    global QKV_OUT
    before, QKV_OUT = QKV_OUT, tensor
    try:
        yield
    finally:
        QKV_OUT = before


def qkv_writes(head: int) -> list[int]:
    """The q|k|v tiles (of the projection's and the q|k|v tensor's 80) that value head ``head``'s sender writes with
    GDN_HR_QKV_OUT, as the kernel counts them: its own four v tiles, and its q/k head's q and k tiles if it is that head's first
    value head."""

    ht, qk = QKV_TILES // 3, head // 3
    v0 = 2 * gs.QK_WIDTH // fp.TILE
    q = [qk * ht + c for c in range(ht)]
    k = [gs.QK_WIDTH // fp.TILE + qk * ht + c for c in range(ht)]
    return (q + k if head % 3 == 0 else []) + [v0 + head * ht + c for c in range(ht)]


def layout(rows: int) -> types.SimpleNamespace:
    """The conv window at ``rows`` (gdn_head_rows.hpp's STRIDE, BH, BLOCKS, NP and WIN_PAGES)."""

    if not 2 <= rows <= MAX_ROWS:
        raise ValueError(f"GdnHeadRows runs 2 to {MAX_ROWS} rows, not {rows}")
    stride = rows + HISTORY_ROWS
    bh = 16 // stride
    blocks = 2 * bh
    n_p = -(-QKV_TILES // blocks)
    return types.SimpleNamespace(stride=stride, bh=bh, blocks=blocks, np=n_p, win_pages=n_p * 64 + 4)


def block_row(rows: int, t: int) -> tuple[int, int]:
    """(window tile, first tile row) of q/k/v tile t's block: its rows hold history rows 0..2, then projection rows 0..R-1."""

    lay = layout(rows)
    b = t % lay.blocks
    return t // lay.blocks, (b // lay.bh) * 16 + (b % lay.bh) * lay.stride


def row_sfpu(rows: int) -> int:
    """GDN_ROW_SFPU at ``rows``: the row-only SFPU steps cover rows 0 .. 2 x this - 1 (2 is the served head's)."""

    return 2 if rows <= 4 else 4


def defines(rows: int, split: int, *, fused: bool = False, reader: bool = False, stamps: bool = False, lean_gates: bool = False,
            sender_gates: bool = False, ring: bool = False, qkv: bool = False) -> list[tuple[str, str]]:
    """The head kernel's defines: GdnHeadRows at ``rows`` on ``split`` cores a head, with the served head's compute variants, and
    the variants asked for (none by default)."""

    if split not in SPLITS:
        raise ValueError(f"GdnHeadRows runs a value head on {SPLITS} cores, not {split}")
    layout(rows)
    out = [("INP_FLOAT32", "1"), ("GDN_HEAD_ROWS", str(rows)), ("GDN_SPLIT", str(split)), ("GDN_ROW_SFPU", str(row_sfpu(rows))),
           ("GDN_ROW_OPS", "1"), ("GDN_GATE_ROWS", "1"), ("GDN_NORMS_PAIRED", "1"), ("GDN_NORMS_RNE", "1"), ("GDN_NORMS_HALF", "1"),
           ("GDN_NORM_OWN", "1")]
    for on, name in ((fused, "GDN_HR_FUSED_CARRY"), (reader, "GDN_HR_READER_WRITES"), (lean_gates, "GDN_HR_LEAN_GATES"),
                     (sender_gates, "GDN_HR_SENDER_GATES"), (stamps, "GDN_HR_STAMPS"), (ring, "GDN_HR_RING"),
                     (qkv, "GDN_HR_QKV_OUT")):
        if on:
            out.append((name, "1"))
    return out


def hist_pages(ring: bool = False) -> int:
    """CB_HIST's pages (HIST_PIECE bytes) for the history's staging: a 128-byte piece a face column, or with ``ring`` three
    64-byte pieces (gdn_head_rows.hpp's HIST_BYTES)."""

    return 2 * QKV_TILES * (HISTORY_ROWS * HIST_SLOT_PIECE if ring else HIST_PIECE) // HIST_PIECE


def cb_table(rows: int, split: int, *, fused: bool = False, stamps: bool = False, depth: int = 2,
             ring: bool = False) -> list[tuple[int, object, int, int]]:
    """(index, data format, page bytes, pages) of every buffer but the shared one (``shared_bytes``: CB_OUTS with CB_SCARRY, or
    with ``fused`` with CB_SNEW).  ``depth``: the rows the read-out's o rows may run ahead of the writer, as the prefix states.
    ``ring``: the history's staging for the ring's three slots (``hist_pages``)."""

    lay = layout(rows)
    nj = 4 // split
    st = 4 * nj
    bf, f32 = gs.BF16, gs.FP32
    b, f = fp.TILE_BYTES[bf], fp.TILE_BYTES[f32]
    table = [
        (CB_HIST, bf, HIST_PIECE, hist_pages(ring) + (STAMP_PAGES if stamps else 0)),  # the history's staged rows (and the stamps)
        (CB_WIN, bf, 32, lay.win_pages),  # the window, read through 32-byte pages
        (2, bf, b, 4 * lay.np),  # the rows' packed taps
        (3, bf, b, 4),  # z
        (4, bf, b, 2 * rows),  # a/b, a pair a row
        (5, f32, f, 2),  # dt_bias, neg_exp_A
        (6, bf, b, 4),  # norm weights
        (7, f32, f, st),  # the state
        (8, bf, b, rows),  # one-hot row masks
        (9, f32, f, 2),  # reduce scalers
        (10, bf, b, 2),  # conv sum
        (11, bf, b, 12),  # q, k, v
        (12, bf, b, 8),  # both norms' squares; the gated norm's w products
        (13, bf, b, 2),  # statistics
        (14, bf, b, 4),  # the gated norm's normed o
        (15, f32, f, 4),  # q rows
        (16, f32, f, 4),  # k rows
        (17, f32, f, 4),  # k columns
        (18, f32, f, rows),  # beta, a page a row
        (19, f32, f, rows),  # decay, a page a row
        (20, f32, f, st),  # decayed state
        (21, f32, f, 2 * st if fused else st),  # its copy (fused: this row's and the next's)
        (22, f32, f, 4),  # sigmoid(z)
        (23, f32, f, 4),  # delta; the gated norm's squares
        (CB_SNEW, f32, f, st),  # the new state (the read-out's operand)
        (26, bf, b, 4),  # gated tiles
        (27, f32, f, 1),  # the gated norm's statistic
        (29, bf, b, depth * nj),  # a row's read-out, to the writer
        (30, bf, b, 4),  # the head's o tiles (the gather)
        (conv_out(fused), bf, b, lay.np),  # conv out
    ]
    return [e for e in table if not (fused and e[0] == CB_SNEW)]  # fused: the new state is in the shared allocation


def conv_out(fused: bool) -> int:
    """Conv out's index (gdn_head_rows.hpp's CONV_OUT): with ``fused`` nothing is carried, so conv out takes the carried state's
    index and the buffers run 0 to 30 (the kernel-config ring's buffer part runs to the highest index: 16 bytes less)."""

    return CB_SCARRY if fused else 31


def fp32_copy_cbs(fused: bool) -> tuple[int, ...]:
    """FP32_COPY_CBS without the carried state's index when ``fused`` gives it to conv out (bf16, packed and read by the writer)."""

    return tuple(c for c in FP32_COPY_CBS if not (fused and c == CB_SCARRY))


def shared_bytes(split: int, depth: int = 2) -> int:
    """The one allocation of CB_OUTS (the prefix state the writer drains) and CB_SCARRY (the carried state; with ``fused``
    CB_SNEW, the new state): ``depth`` new states, so the writer may trail the compute by depth - 1 rows."""

    if depth < 2:
        raise ValueError(f"the prefix buffer holds two new states or more, not {depth}")
    return depth * 4 * (4 // split) * fp.TILE_BYTES[gs.FP32]


def l1(rows: int, split: int, *, fused: bool = False, depth: int = 2, stamps: bool = False, ring: bool = False) -> int:
    """GdnHeadRows' buffers on a head core (bytes)."""

    return (sum(page * n for _, _, page, n in cb_table(rows, split, fused=fused, stamps=stamps, depth=depth, ring=ring))
            + shared_bytes(split, depth))


def stamp_names(rows: int) -> dict:
    """GDN_HR_STAMPS' words (gdn_head_rows.hpp's S_* constants): {(slot, word): name}.  Slots: 0 NCRISC, 1 BRISC, 2 the unpack
    thread, 4 the pack thread (a thread's stamp is taken once its Tensix pipe has drained).  Word 0 is a RISC's start, 63 its end
    (BRISC's: the hubs signalled)."""

    names = {(0, 0): "reader start", (0, 1): "reader gates pushed", (0, 2): "reader conv inputs in", (0, 3): "reader window pushed",
             (0, 4): "reader scalers filled", (0, 5): "reader small tiles in", (0, 6): "reader item pushed", (0, STAMP_END): "reader end",
             (1, 0): "writer start", (1, 1): "writer conv out", (1, 2): "writer q/k/v pushed", (1, 3): "writer gathered",
             (1, 4): "writer gated norm out", (1, 5): "writer gated rows written", (1, STAMP_END): "writer hubs signalled"}
    for r in range(rows):
        names[(0, 8 + r)] = f"reader prefix {r} flushed"
        names[(0, 16 + r)] = f"reader state {r} in"
        names[(1, 8 + r)] = f"writer o row {r}"
        names[(1, 16 + r)] = f"writer state {r} in"
        names[(1, 24 + r)] = f"writer prefix {r} flushed"
    for slot, who in ((2, "unpack"), (4, "pack")):
        names.update({(slot, 0): f"{who} start", (slot, 1): f"{who} gates", (slot, 2): f"{who} conv", (slot, 3): f"{who} norms",
                      (slot, 4): f"{who} rows", (slot, 5): f"{who} gated norm", (slot, STAMP_END): f"{who} end"})
        for r in range(rows):
            for k, what in enumerate(("decayed", "delta", "new state", "read-out")):
                names[(slot, 16 + 4 * r + k)] = f"{who} row {r} {what}"
    return names


def stamp_phases(words, rows: int, mhz: float) -> dict:
    """One head core's stamps ([5, 64] wall-clock words, a stamps tensor page) as {name: µs from the reader's start} for the
    words that were written, and the pack thread's phases as durations: "gates", "conv", "norms", per row "row r decay" (from
    the previous phase's end), "row r delta", "row r outer", "row r read-out", "gated norm", and "head" (the reader's start to
    the hubs' signals)."""

    w = np.asarray(words, dtype=np.int64).reshape(STAMP_RISCS, STAMP_WORDS)
    t0 = int(w[0, 0])
    us = lambda v: float(((int(v) - t0 + (1 << 31)) % (1 << 32)) - (1 << 31)) / mhz
    out = {name: us(w[slot, word]) for (slot, word), name in stamp_names(rows).items() if w[slot, word] != 0}
    pack = lambda word: out.get(stamp_names(rows)[(4, word)])
    marks = [("gates", 1), ("conv", 2), ("norms", 3)]
    for r in range(rows):
        marks += [(f"row {r} decay", 16 + 4 * r), (f"row {r} delta", 17 + 4 * r), (f"row {r} outer", 18 + 4 * r),
                  (f"row {r} read-out", 19 + 4 * r)]
    marks.append(("gated norm", 5))
    phases, before = {}, pack(0)
    for name, word in marks:
        at = pack(word)
        if at is not None and before is not None:
            phases[name] = at - before
        before = at if at is not None else before
    if "writer hubs signalled" in out:
        phases["head"] = out["writer hubs signalled"]
    return {"at": out, "phases": phases}


def pack_taps(taps_rows, rows: int) -> torch.Tensor:
    """One device's four tap rows (2,560 bf16 values each) as the rows' packed taps: [32, 48 NP x 32] bf16, tile 4 NP head + 4 p + i
    holding tap i of q/k/v tile t (projection column tile ``qkv_tile_ids(head)[t]``) on the R rows of t's block in window tile p
    (``block_row``), zeros elsewhere."""

    if len(taps_rows) != 4:
        raise ValueError("four taps")
    lay = layout(rows)
    out = torch.zeros(fp.TILE, 4 * lay.np * gs.HEADS * fp.TILE, dtype=torch.bfloat16)
    for head in range(gs.HEADS):
        for t, col in enumerate(gs.qkv_tile_ids(head)):
            p, row0 = block_row(rows, t)
            for i, tap in enumerate(taps_rows):
                c = (4 * lay.np * head + 4 * p + i) * fp.TILE
                out[row0 : row0 + rows, c : c + fp.TILE] = tap.reshape(-1)[col * fp.TILE : (col + 1) * fp.TILE]
    return out


_TAPS: dict = {}


def taps_tensor(taps, rows: int):
    """The rows' packed taps of ``taps`` (4 x [1, 1, 1, 2560] bf16 a device) on their mesh, built once a (taps, rows) and kept with a
    reference to the taps (so their ids stay theirs)."""

    key = (rows, *(id(t) for t in taps))
    hit = _TAPS.get(key)
    if hit is not None:
        return hit[1]
    mesh = taps[0].device()
    per_device = [[ttnn.to_torch(local).to(torch.bfloat16).reshape(-1) for local in ttnn.get_device_tensors(tap)] for tap in taps]
    host = torch.stack([pack_taps([per_device[k][d] for k in range(4)], rows) for d in range(len(per_device[0]))]).unsqueeze(1).contiguous()
    tensor = ttnn.from_torch(host, dtype=gs.BF16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                             mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 0)))
    _TAPS[key] = (tuple(taps), tensor)
    return tensor


def _faces(tile: np.ndarray) -> np.ndarray:
    """A 32 x 32 tile as its memory order: faces 0..3 (16 x 16 each, row-major), one flat array."""

    return np.concatenate([tile[r : r + 16, c : c + 16].reshape(-1) for r in (0, 16) for c in (0, 16)])


def _tile(flat: np.ndarray) -> np.ndarray:
    faces = flat.reshape(4, 16, 16)
    return np.block([[faces[0], faces[1]], [faces[2], faces[3]]])


def emulate_conv(history: np.ndarray, proj: np.ndarray, taps_rows, rows: int, head: int) -> np.ndarray:
    """The conv sums (before the bf16 rounding and the SiLU) the kernels compute for ``head``, in float64 on the host: the reader's
    placement of history rows 0..2 and projection rows 0..R-1 in the window (in the tiles' memory order), the four views i rows
    down (32 bytes a row, the next face's rows past a face's end), the packed taps, and the writer's copy of each block's rows.
    ``history`` [3, 2560] and ``proj`` [R, 2560] are the rows; returns [R, 12, 32] (row, q/k/v tile, column)."""

    lay = layout(rows)
    elems = lay.np * 1024 + 64  # the window's elements, with the views' slack
    window = np.full(elems, np.nan)  # what nothing writes must not be read
    taps = pack_taps([torch.as_tensor(np.asarray(t, np.float32)).bfloat16() for t in taps_rows], rows).float().numpy()
    ids = gs.qkv_tile_ids(head)
    for t, col in enumerate(ids):
        p, row0 = block_row(rows, t)
        tile = np.full((32, 32), np.nan)
        tile[row0 : row0 + 3] = history[:, col * 32 : (col + 1) * 32]
        tile[row0 + 3 : row0 + 3 + rows] = proj[:, col * 32 : (col + 1) * 32]
        flat = _faces(tile)
        have = ~np.isnan(flat)
        window[p * 1024 : (p + 1) * 1024][have] = flat[have]
    out = np.zeros((rows, QKV_TILES, 32))
    for p in range(lay.np):
        acc = np.zeros((32, 32))
        for i in range(4):
            view = _tile(window[p * 1024 + 16 * i : p * 1024 + 16 * i + 1024])  # 16 elements: a face row of 32 bytes
            tap = taps[:, (4 * lay.np * head + 4 * p + i) * 32 : (4 * lay.np * head + 4 * p + i + 1) * 32]
            acc = acc + view * tap
        for t in range(QKV_TILES):
            q, row0 = block_row(rows, t)
            if q == p:
                out[:, t] = acc[row0 : row0 + rows]
    return out


def pieces(projected, history, taps, constants, norm, recurrent, prefix, out, cores, i, *, split: int = 2, groups=None,
           noc=None, fused: bool = False, reader: bool = False, depth: int = 2, lean_gates: bool = False, sender_gates: bool = False,
           stamps=None, ring: bool = False) -> types.SimpleNamespace:
    """GdnHeadRows' program parts for the gdn_rows op: R = ``prefix.shape[0]`` sequential rows of ``projected`` (an L1 tile, rows
    0..R-1), the conv history rows 0..2 in ``history`` ([1, 1, 32, 2560] bf16), ``recurrent`` read only, prefix slot a = the state
    after a + 1 rows, the gated tiles to ``out`` (an L1 tile: hub r reads row r).  Value head h on ``groups[h]`` (``split`` cores,
    ``gdn_route.head_groups``, the first the sender), ``cores`` the groups' cores in order, ``noc`` the NoC map.  The variants:
    ``fused``, ``reader``, ``depth``, ``lean_gates``, ``sender_gates`` (the module's doc) and ``stamps`` (a [1, 1, head cores, 320] uint32 row-major DRAM tensor:
    the study build, a page a core in ``cores``' order).  ``ring``: ``history`` is instead the conv ring's three older slots
    (a sequence of three [1, 1, 1, 2560] bf16 DRAM tensors of one layout, oldest first; GDN_HR_RING)."""

    rows = int(prefix.shape[0])
    layout(rows)
    if split not in SPLITS:
        raise ValueError(f"GdnHeadRows runs a value head on {SPLITS} cores, not {split}")
    if fp.tile_width_of(projected) != gs.PROJECTION_WIDTH:
        raise ValueError(f"the projection's width must be {gs.PROJECTION_WIDTH}, got {projected.shape[-1]}")
    if projected.memory_config().buffer_type != ttnn.BufferType.L1:
        raise ValueError("GdnHeadRows reads the projection's rows in 32-byte pieces: the projection must be in L1")
    if ring:
        slots = list(history)
        if len(slots) != HISTORY_ROWS or any(tuple(h.shape) != (1, 1, 1, gs.QKV_WIDTH) or h.dtype != gs.BF16
                                             or h.memory_config().buffer_type != ttnn.BufferType.DRAM for h in slots):
            raise ValueError(f"the ring's history is three [1, 1, 1, {gs.QKV_WIDTH}] bf16 DRAM slots, oldest first")
        if any(fp.accessor_args(h) != fp.accessor_args(slots[0]) for h in slots[1:]):
            raise ValueError("the ring's three slots must share one layout (the kernel reads them through the first's accessor args)")
    else:
        if tuple(history.shape) != (1, 1, 32, gs.QKV_WIDTH) or history.dtype != gs.BF16:
            raise ValueError(f"the conv history must be [1, 1, 32, {gs.QKV_WIDTH}] bf16, got {history.shape} {history.dtype}")
        slots = [history]
    if tuple(recurrent.shape) != (1, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM) or recurrent.dtype != gs.FP32:
        raise ValueError(f"the state must be [1, {gs.HEADS}, {gs.HEAD_DIM}, {gs.HEAD_DIM}] fp32, got {recurrent.shape} {recurrent.dtype}")
    if tuple(prefix.shape) != (rows, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM) or prefix.dtype != gs.FP32:
        raise ValueError(f"the prefix states must be [rows, {gs.HEADS}, {gs.HEAD_DIM}, {gs.HEAD_DIM}] fp32, got {prefix.shape}")
    if len(taps) != 4 or len(cores) != gs.HEADS * split:
        raise ValueError(f"GdnHeadRows takes four taps and {gs.HEADS * split} head cores")
    if groups is None or noc is None or [tuple(c) for grp in groups for c in grp] != [tuple(c) for c in cores]:
        raise ValueError("GdnHeadRows takes the head groups (cores in their order) and the NoC map")
    shared = shared_bytes(split, depth)  # checks the depth
    if stamps is not None and (tuple(stamps.shape) != (1, 1, len(cores), STAMP_RISCS * STAMP_WORDS) or stamps.dtype != ttnn.uint32
                               or stamps.layout != ttnn.ROW_MAJOR_LAYOUT or stamps.memory_config().buffer_type != ttnn.BufferType.DRAM):
        raise ValueError(f"the stamps are [1, 1, {len(cores)}, {STAMP_RISCS * STAMP_WORDS}] uint32 row-major in DRAM")
    qkv = QKV_OUT
    if qkv is not None:
        if not ring or reader:
            raise ValueError("GDN_HR_QKV_OUT takes the ring's slots' layout (ring) and not the reader's prefix writes")
        if (tuple(qkv.shape) != (1, 1, 32, gs.QKV_WIDTH) or qkv.dtype != gs.BF16 or qkv.layout != ttnn.TILE_LAYOUT
                or qkv.memory_config().buffer_type != ttnn.BufferType.DRAM):
            raise ValueError(f"the rows' q|k|v tensor is [1, 1, 32, {gs.QKV_WIDTH}] bf16 tiles in DRAM")
        if fp.accessor_args(qkv) != fp.accessor_args(slots[0]):
            raise ValueError("the rows' q|k|v tensor must have the ring slots' buffer layout (the kernel writes it through their accessor args)")
    packed = taps_tensor(taps, rows)
    reader_ct = [rows]
    for tensor in (projected, slots[0], packed, constants, norm, recurrent) + ((prefix,) if reader else ()):
        reader_ct.extend(fp.accessor_args(tensor))
    addrs = [t.buffer_address() for t in (projected, *slots, packed, constants, norm, recurrent)]
    writer_ct = [rows, *fp.accessor_args(prefix), *fp.accessor_args(out), *(fp.accessor_args(stamps) if stamps is not None else ())]
    stamps_addr = [stamps.buffer_address()] if stamps is not None else []
    work, core_set = gs.split_placement(groups, noc)
    if [(w[0].x, w[0].y) for w in work] != [tuple(c) for c in cores]:
        raise ValueError("the head cores are not the head groups' cores in order")
    reader_writes = reader
    reader, writer, compute = [], [], []
    for k, (c, items, group, gather) in enumerate(work):
        (_lane, head, _newest, part), = items
        if stamps is not None and head * split + part != k:
            raise RuntimeError(f"the stamps' page of core {k} is head x split + part: core {k} holds head {head} part {part}")
        wa, ca = gs.split_args(split, items, gather)
        reader.append((c, [*addrs, 1, *group, *([qkv.buffer_address()] if qkv is not None else []), head, part,
                           *([prefix.buffer_address()] if reader_writes else [])]))
        writer.append((c, [prefix.buffer_address(), out.buffer_address(), *stamps_addr, 1, *wa[: 4 + 2 * split], head, part]))
        compute.append((c, [1, *ca]))
    cb0 = i.gdn_cb0
    cbs = [fp.cb_descriptor(cb0 + index, dtype, page, n, core_set)
           for index, dtype, page, n in cb_table(rows, split, fused=fused, stamps=stamps is not None, depth=depth, ring=ring)]
    cbs.append(ttnn.CBDescriptor(  # the carried state (CB_SCARRY; fused: the new state, CB_SNEW) and the prefix state (CB_OUTS): one allocation
        total_size=shared, core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb0 + (CB_SNEW if fused else CB_SCARRY), data_format=gs.FP32,
                                                    page_size=fp.TILE_BYTES[gs.FP32]),
                            ttnn.CBFormatDescriptor(buffer_index=cb0 + CB_OUTS, data_format=gs.FP32, page_size=fp.TILE_BYTES[gs.FP32])]))
    config = builder.compute_config(ttnn.MathFidelity.HiFi4, fp32_dest=True, unpack_fp32=[cb0 + c for c in fp32_copy_cbs(fused)])
    return types.SimpleNamespace(cores=[w[0] for w in work], core_set=core_set, reader=reader, writer=writer, compute=compute,
                                 reader_ct=reader_ct, writer_ct=writer_ct, compute_ct=[], cbs=cbs, compute_config=config, cb0=cb0,
                                 sem0=i.gdn_sem0, split=split, rows=rows, head="rows", fused=fused, reader_writes=reader_writes,
                                 depth=depth, lean_gates=lean_gates, sender_gates=sender_gates, ring=ring,
                                 qkv_out=qkv is not None,
                                 defines=defines(rows, split, fused=fused, reader=reader_writes, stamps=stamps is not None,
                                                 lean_gates=lean_gates, sender_gates=sender_gates, ring=ring, qkv=qkv is not None),
                                 tensors=[projected, *slots, packed, constants, norm, recurrent, prefix, out]
                                 + ([stamps] if stamps is not None else []) + ([qkv] if qkv is not None else []))
