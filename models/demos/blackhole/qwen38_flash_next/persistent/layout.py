# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Strip layout of the spike: work units, their deal onto bank-grouped streamer cores, and the host re-layout of
weight tiles into per-bank contiguous strips (NOTES.md 6.3).

A unit is KB consecutive k tiles of one output tile column of one matrix: its partial output is one tile.  Units are
dealt round robin over the streamer cores in bank-interleaved order, so every bank carries an equal tile share; a
core's units are contiguous in its bank, in the order the core consumes them; a bank's region is its cores' regions
back to back.  The re-layout moves whole tiles only (bfp4 quantises per tile row of 16, so a tile's bytes do not
depend on where it lands)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TILE = 32
KB = 20  # k tiles per unit
D = 2560  # hidden
I = 640  # moe intermediate
X_TILES = D // TILE  # 80: x occupies act tiles [0, 80)


@dataclass(frozen=True)
class Unit:
    mat: str  # "w01" (x @ [gate|up], 2560 x 1280) or "w2" (h @ down, 640 x 2560), or "fx" (a fixed bf16 weight)
    expert: int
    n: int  # output tile column
    k0: int  # first k tile of the matrix
    act_start: int  # act tile index of k0
    kt: int = 20  # k tiles an output column
    n_out: int = 1  # output tile columns (n .. n + n_out - 1), each kt tiles in the strip

    @property
    def outputs(self) -> int:
        return self.n_out

    @property
    def tiles(self) -> int:
        return self.kt * self.n_out

    @property
    def word(self) -> int:
        """The compute kernels' RT word: act_start | kt << 16 | n_out << 24."""
        return self.act_start | (self.kt << 16) | (self.n_out << 24)


PAD_WORD = 0 | (KB << 16) | (1 << 24)  # a zero unit padding a strip to whole chunks


def expert_units(n_experts: int) -> list[Unit]:
    units = []
    for e in range(n_experts):
        for n in range(2 * I // TILE):  # 40 columns of gate|up
            for c in range(X_TILES // KB):  # 4 k chunks
                units.append(Unit("w01", e, n, c * KB, c * KB))
        for n in range(D // TILE):  # 80 columns of down
            units.append(Unit("w2", e, n, 0, X_TILES + e * (I // TILE)))
    return units


def fixed_units(n_tiles: int) -> list[Unit]:
    """bf16 stand-ins for the per-layer fixed weights (GR down/inject + up, router, shared): n_tiles rounded up to
    whole units, all against x."""

    n_units = -(-n_tiles // KB)
    return [Unit("fx", 0, u, (u % (X_TILES // KB)) * KB, (u % (X_TILES // KB)) * KB) for u in range(n_units)]


def expert_quarter_units(n_quarters: int) -> list[Unit]:
    """Hidden-unit slices (one chip's 160 of 640 units, reference_np.expert_slice) of n_quarters experts: W01 slice
    (2560 x 320: 5 gate + 5 up tile columns) as 40 units of 20 k tiles against x; W2 slice (160 x 2560: 5 k tiles x 80
    columns) as 20 units of four 5-tile columns against the slice's h (5 act tiles per quarter after x)."""

    units = []
    for q in range(n_quarters):
        for n in range(10):
            for c in range(X_TILES // KB):
                units.append(Unit("w01q", q, n, c * KB, c * KB))
        for g in range(D // TILE // 4):
            units.append(Unit("w2q", q, 4 * g, 0, X_TILES + 5 * q, kt=5, n_out=4))
    return units


def expert_major(kind: str, n_sel: int, n_streamers: int):
    """The routed experts as the persistent kernel must store them: every core holds an equal share of EVERY expert
    (so any routing loads every core alike), expert-major, and reads one contiguous strip per selected expert.

    kind "q": hidden-unit slices (reference_np.expert_slice; W01 slice 80 k x 10 n tiles, W2 slice 5 k x 80 n);
    kind "e": whole experts (W01 80 x 40, W2 20 x 80).  The shares are whole units only when n_streamers divides the
    tile counts (40 or 80 streamers: 5 or 10 a bank).  -> (units, per_core unit lists for item 0..n_sel-1 in read
    order, share tiles per core per item)."""

    S = n_streamers
    units: list[Unit] = []
    per_core: list[list[int]] = [[] for _ in range(S)]
    for i in range(n_sel):
        if kind == "q":
            if 800 % S or 80 % (800 // S) or 80 % S:
                raise ValueError(f"hidden-unit slices need 800/S k tiles dividing 80 and 80/S columns: S={S}")
            kt1, no2 = 800 // S, 80 // S
            w01 = [Unit("w01q", i, n, c * kt1, c * kt1, kt=kt1) for n in range(10) for c in range(X_TILES // kt1)]
            w2 = [Unit("w2q", i, g * no2, 0, X_TILES + 5 * i, kt=5, n_out=no2) for g in range(S)]
            groups = [(w01, 1), (w2, 1)]
        else:
            if 160 % S or 80 % S:
                raise ValueError(f"whole experts need S | 80: S={S}")
            w01 = [Unit("w01", i, n, c * KB, c * KB) for n in range(2 * I // TILE) for c in range(X_TILES // KB)]
            w2 = [Unit("w2", i, n, 0, X_TILES + i * (I // TILE)) for n in range(D // TILE)]
            groups = [(w01, 160 // S), (w2, 80 // S)]
        for us, m in groups:
            base = len(units)
            units += us
            for j in range(S):
                per_core[j] += list(range(base + j * m, base + (j + 1) * m))
    share = sum(units[u].tiles for u in per_core[0]) // max(n_sel, 1)
    return units, per_core, share


def build_expert_major(units, per_core, share: int, n_sel: int, cores_by_bank, mats, ch: int, stored_factor: int = 2):
    """Bank tensor of the expert-major layout: per core a region of stored_factor x n_sel shares; selected item i at
    share slot stored_factor x i (the other slots stand for experts this step did not select: zeros, never read), so
    a core's reads jump between non-adjacent strips.  -> (matrix, per core (bank, [(offset tiles, tiles)] strips))."""

    if share % ch:
        raise ValueError(f"chunk {ch} does not divide the share {share}")
    n_banks = len(cores_by_bank)
    region = stored_factor * n_sel * share
    per_bank = max(len(c) for c in cores_by_bank)
    out = np.zeros((n_banks, per_bank * region, TILE, TILE), dtype=np.float32)
    info = []
    j = 0
    for b, cores in enumerate(cores_by_bank):
        for t_ in range(len(cores)):
            base = t_ * region
            strips = [(base + stored_factor * i * share, share) for i in range(n_sel)]
            t = base
            item = -1
            for u in per_core[j]:
                if units[u].expert != item:
                    item = units[u].expert
                    t = base + stored_factor * item * share
                for i in range(units[u].tiles):
                    out[b, t] = tile_of(mats, units[u], i)
                    t += 1
            info.append((b, strips))
            j += 1
    return out.transpose(2, 0, 1, 3).reshape(TILE, n_banks * per_bank * region * TILE), info


def check_ring(unit_tiles: list[int], ch: int, nslot: int, chunk_tiles_total: int | None = None):
    """Every unit must sit inside the ring (the unpacker does not wrap): simulate the read position."""

    ring = ch * nslot
    pos = 0
    for t in unit_tiles:
        if pos % ring + t > ring:
            raise ValueError(f"a {t}-tile unit at ring position {pos % ring} wraps a {ring}-tile ring")
        if t > ring - ch:
            raise ValueError(f"a {t}-tile unit leaves no free chunk in a {ring}-tile ring")
        pos += t


def act_tiles(n_experts: int) -> int:
    return X_TILES + n_experts * (I // TILE)


def deal(units: list[Unit], cores_by_bank: list[list]) -> list[list[int]]:
    """Unit indices per streamer core, cores in the flattened (bank, then core) order."""

    order = []
    depth = max(len(c) for c in cores_by_bank)
    for i in range(depth):
        for b, cores in enumerate(cores_by_bank):
            if i < len(cores):
                order.append((b, i))
    flat = {bi: j for j, bi in enumerate(sorted(order))}
    per_core: list[list[int]] = [[] for _ in order]
    for u in range(len(units)):
        per_core[flat[order[u % len(order)]]].append(u)
    return per_core


def bank_layout(per_core: list[list[int]], cores_by_bank: list[list], ch_units: int):
    """-> (tiles per bank T (padded equal), per core (bank, offset tiles, total tiles)); a core's total is padded to a
    multiple of ch_units x KB with zero units (computed and discarded; they keep every chunk whole)."""

    info = []
    fill = [0] * len(cores_by_bank)
    j = 0
    for b, cores in enumerate(cores_by_bank):
        for _ in cores:
            n = len(per_core[j])
            n_pad = -(-n // ch_units) * ch_units if n else 0
            info.append((b, fill[b], n_pad * KB))
            fill[b] += n_pad * KB
            j += 1
    return max(fill), info


def tile_of(mats: dict, unit: Unit, i: int) -> np.ndarray:
    """Tile i (0..KB-1) of a unit's strip from the matrices {("w01", e): (2560, 1280), ("w2", e): (640, 2560), ...}."""

    m = mats[(unit.mat, unit.expert)]
    o, kk = divmod(i, unit.kt)
    k, n = unit.k0 + kk, unit.n + o
    return m[k * TILE : (k + 1) * TILE, n * TILE : (n + 1) * TILE]


def build_banks_segments(seg_units, per_core_segs, cores_by_bank, mats, ch_units: int):
    """Several unit lists in one bank-sharded tensor: per core, its units of segment 0, then of segment 1, ...; each
    padded to whole chunks.  -> (matrix, info per core: (bank, [(offset tiles, total tiles) per segment]))."""

    n_banks = len(cores_by_bank)
    fill = [0] * n_banks
    info = []
    j = 0
    for b, cores in enumerate(cores_by_bank):
        for _ in cores:
            segs = []
            for sg in range(len(seg_units)):
                n = len(per_core_segs[sg][j])
                total = (-(-n // ch_units) * ch_units if n else 0) * KB
                segs.append((fill[b], total))
                fill[b] += total
            info.append((b, segs))
            j += 1
    T = max(max(fill), 1)
    out = np.zeros((n_banks, T, TILE, TILE), dtype=np.float32)
    for j, (b, segs) in enumerate(info):
        for sg, (off, _) in enumerate(segs):
            t = off
            for u in per_core_segs[sg][j]:
                for i in range(seg_units[sg][u].tiles):
                    out[b, t] = tile_of(mats, seg_units[sg][u], i)
                    t += 1
    return out.transpose(2, 0, 1, 3).reshape(TILE, n_banks * T * TILE), info


def build_banks(units, per_core, cores_by_bank, mats, ch_units: int) -> tuple[np.ndarray, list]:
    """The (32, n_banks x T x 32) float32 matrix whose width-sharded tile columns are each bank's strips in order,
    and the per core info of ``bank_layout``."""

    T, info = bank_layout(per_core, cores_by_bank, ch_units)
    n_banks = len(cores_by_bank)
    out = np.zeros((n_banks, T, TILE, TILE), dtype=np.float32)
    for j, (b, off, total) in enumerate(info):
        t = off
        for u in per_core[j]:
            for i in range(units[u].tiles):
                out[b, t] = tile_of(mats, units[u], i)
                t += 1
    return out.transpose(2, 0, 1, 3).reshape(TILE, n_banks * T * TILE), info


def place_streamers(
    primaries, readers_per_bank: int, grid_x: int, grid_y: int, reserved=(), rule: str = "px"
) -> list[list[tuple]]:
    """Readers of each bank, picked one per bank per round: the optimal primary first, then the cores of its row on
    one side (rule "px": the +x side, the row +x rule of NUMERICS.md 'The second reader's placement'; rule "away":
    away from the nearer grid edge), then the same side of the next rows outward (below, above, ...), then the rest."""

    def preference(p):
        px, py = p
        right = rule == "px" or px < grid_x / 2
        rows = [py] + [r for d in range(1, grid_y) for r in (py + d, py - d) if 0 <= r < grid_y]
        out = []
        for r in rows:
            xs = list(range(px, grid_x)) if right else list(range(px, -1, -1))
            if r != py:
                xs = list(range(px, grid_x)) if right else list(range(px, -1, -1))
            out += [(x, r) for x in xs]
        rest = [(x, r) for r in rows for x in range(grid_x) if (x, r) not in out]
        return out + rest

    prefs = [preference(tuple(p)) for p in primaries]
    if set(map(tuple, primaries)) & set(reserved):
        raise ValueError("a reserved core is a bank's primary reader")
    taken = set(reserved) | set(map(tuple, primaries))
    out = [[tuple(p)] for p in primaries]
    for _ in range(readers_per_bank - 1):
        for b, pref in enumerate(prefs):
            pick = next((c for c in pref if c not in taken), None)
            if pick is None:
                raise ValueError(f"could not place {readers_per_bank} readers per bank on a {grid_x}x{grid_y} grid")
            out[b].append(pick)
            taken.add(pick)
    return out
