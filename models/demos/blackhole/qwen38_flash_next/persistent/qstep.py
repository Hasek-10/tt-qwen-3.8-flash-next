# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA stage 2: a QSA layer's whole attention as one launch INSIDE the decode step (kernels/qc_*.cpp built with FRONT and
STEP), beside the route launch (oneshot.py).

What differs from stage 1 (qlayer.py):

  * a second hub core.  The route launch's hub keeps its core; this launch's hub is the idle core next to it.  L1 is
    allocated in lockstep on every core, so the range of the route hub's region tensor is free on every other core: the
    second hub's region (553 KB) and the streamers' region (32 KB) lie in that range on their own cores, and no L1 is
    taken.  This launch's multicasts leave both hub cores out (their rectangles are split around them).
  * today's tensors.  The layer input is the block tensor the launch before wrote; the K|V row goes into today's
    packed cache (row p: bank p mod 8), the block key into today's compressed index (TILE, on every chip); the selected
    blocks and the key tile rows are read from those; the attention output is written as a [1,1,1,640] tensor a chip.
  * the RoPE rows are read on the device from today's resident table (two 128-byte rows a token, two more on a token
    that completes a block); a layer's norm weights for the rotations are one fp32 tile read from DRAM each launch.
  * per-layer state in the hub's region: the open block's raw index keys (a tile a QSA layer).
  * kept blocks go to the cores in turn (no core is given more than 13 blocks and the tail).

    python -m models.demos.blackhole.qwen38_flash_next.persistent.qstep --capture CAPTURE.npz --out DIR
"""

from __future__ import annotations

import os
import argparse
import dataclasses
import json
import math
import struct
import sys
import types
from pathlib import Path

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
from models.demos.blackhole.qwen38_flash_next.persistent import qcore
from models.demos.blackhole.qwen38_flash_next.persistent import qlayer
from models.demos.blackhole.qwen38_flash_next.persistent import qsa_ref as ref
from models.demos.blackhole.qwen38_flash_next.persistent.qattn import bf16_bytes, read, write
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

def ring_slots(env=os.environ) -> int:
    """The QSA rings in hub 2's region: the twelve backbone QSA layers', and with ``PERSIST_MTP_LAUNCH=1`` a thirteenth for the MTP layer's
    (opt-in: the default region, and every build's binaries and layout, are the twelve's)."""

    return 13 if env.get("PERSIST_MTP_LAUNCH") == "1" else 12


N_QSA = ring_slots()
QC, QH = dict(qcore.QC), dict(qcore.QH)
QH.update(XIN=QH["OUT"] + 4096)
QH.update(XQ=QH["XIN"] + 4 * 1280)
QH.update(SLOT=QH["XQ"] + 1024)
QH.update(SS=QH["SLOT"] + 9 * 4096)
QH.update(GATEF=QH["SS"] + 2048)
QH.update(ONES=QH["GATEF"] + 2 * 4096)
QH.update(W=QH["ONES"] + 4096)
QH.update(CS=QH["W"] + 4096)
QH.update(TMP=QH["CS"] + 1024)
QH.update(RING=QH["TMP"] + 512 + 2560)
QH["REGION"] = QH["RING"] + N_QSA * 4096
QC["LISTS"], QC["PARAM"] = 12288, 128
S_IQ, S_K, S_V, S_Q, SS_IQ, SS_K, SS_Q = 0, 1, 2, 3, 0, 1, 2
K_CB, QI_CB, OUT_CB, IN_CB, T_CB, Q_CB, E_CB, ONES_CB, MASK_CB, F_CB, ACT_CB = range(11)
H_VG, H_VH, H_VB, H_TOK, H_OUT, H_VF, H_O2, H_X2, H_SS, H_RC, H_M, H_O1, H_Q, H_O3 = range(14)
STAMPS = qlayer.STAMPS
SWAP = qlayer.SWAP
SIGN = np.concatenate([-np.ones(32), np.ones(32)])
f64 = qlayer.f64


def second_hub(geo) -> tuple:
    """The idle core nearest the route launch's hub, its own column first."""

    taken = {geo.ctrl, *geo.streamers, *geo.primaries}
    free = [c for c in ((x, y) for x in range(geo.grid[0]) for y in range(geo.grid[1])) if c not in taken]
    return min(free, key=lambda c: (c[0] != geo.ctrl[0], abs(c[0] - geo.ctrl[0]) + abs(c[1] - geo.ctrl[1]), c))


def geometry(geo, hub2):
    """``geo`` with the second hub as the control core and multicast rectangles that leave both hub cores out."""

    W, H = geo.grid
    out, nm = {geo.ctrl, hub2}, geo.noc
    runs, run = [], [0]
    for x in range(1, W):
        if nm[(x, 0)][0] == nm[(x - 1, 0)][0] + 1:
            run.append(x)
        else:
            runs.append(run)
            run = [x]
    runs.append(run)
    rects = []

    def add(xa, xb, ya, yb):
        (x0, y0), (x1, y1) = nm[(xa, ya)], nm[(xb, yb)]
        rects.append((x0, y0, x1, y1, (xb - xa + 1) * (yb - ya + 1), 0))

    for r in runs:
        start = None
        for x in [*r, None]:
            holes = sorted(y for (cx, y) in out if cx == x) if x is not None else None
            if x is not None and not holes:
                start = x if start is None else start
                continue
            if start is not None:
                add(start, (x if x is not None else r[-1] + 1) - 1, 0, H - 1)
                start = None
            if x is not None:
                y = 0
                for hole in [*holes, H]:
                    if hole > y:
                        add(x, x, y, hole - 1)
                    y = hole + 1
    covered = sum(r[4] for r in rects)
    if covered != W * H - 2:
        raise RuntimeError(f"multicast rectangles cover {covered} cores, not {W * H - 2}")
    return dataclasses.replace(geo, ctrl=hub2, ctrl_noc=nm[hub2], rects=rects)


GAP_COLUMNS = (8, 9)  # Blackhole's NoC-0 columns between the two runs of Tensix columns: none of their cores is a Tensix core


def streamer_rects(geo):
    """Shrink disjoint QSA rectangles to streamers, preserving physical multicast counts and hub exclusions."""
    active = {tuple(geo.noc[c]) for c in geo.streamers}
    logical = {tuple(p) for p in geo.noc.values()}
    result = []
    seen = set()
    for x0, y0, x1, y1, _, loop in merged_rects(geo.rects):
        targets = {(x, y) for x, y in active if x0 <= x <= x1 and y0 <= y <= y1}
        if not targets:
            continue
        xs, ys = zip(*targets)
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        covered = {(x, y) for x, y in logical if left <= x <= right and top <= y <= bottom}
        if loop or seen & covered or tuple(geo.ctrl_noc) in covered:
            raise ValueError("overlapping QSA destinations or hub loopback")
        seen |= covered
        result.append((left, top, right, bottom, len(covered), 0))
    if not active or not active <= seen:
        raise ValueError("missing QSA streamers")
    return result


def merged_rects(rects) -> list[tuple]:
    """``geometry``'s rectangles (NoC-0 corners, cores, loopback) with every two that span the same NoC rows and lie side by
    side, or apart only by GAP_COLUMNS, made one: the same Tensix cores in fewer rectangles.  The NoC delivers a multicast to
    the Tensix cores of its rectangle alone and counts their acknowledgements, so a rectangle over the gap reaches its parts'
    cores, whose count it carries.  The QSA hub's four (logical columns 0 to 4, column 5 rows 0 to 7, column 6, columns 7 to
    10) become three: column 6 and columns 7 to 10 are apart only by the gap.  The order is the rectangles' own, a merged one
    at its first part's place."""

    out = [tuple(r) for r in rects]
    for x0, y0, x1, y1, _, _ in out:
        if x0 > x1 or y0 > y1:
            raise RuntimeError(f"a rectangle's corners are not in order: {(x0, y0, x1, y1)}")
    merged = True
    while merged:
        merged = False
        for i, j in ((i, j) for i in range(len(out)) for j in range(len(out)) if i != j):
            a, b = out[i], out[j]
            if (a[1], a[3]) == (b[1], b[3]) and a[2] < b[0] and set(range(a[2] + 1, b[0])) <= set(GAP_COLUMNS):
                out[min(i, j)] = (a[0], a[1], b[2], a[3], a[4] + b[4], a[5] | b[5])
                del out[max(i, j)]
                merged = True
                break
    for x0, y0, x1, y1, dests, _ in out:
        if dests != sum(x not in GAP_COLUMNS for x in range(x0, x1 + 1)) * (y1 - y0 + 1):
            raise RuntimeError(f"rectangle {(x0, y0, x1, y1)} holds {dests} cores, not its Tensix columns times its rows")
    if sum(r[4] for r in out) != sum(r[4] for r in rects):
        raise RuntimeError("the merged rectangles do not hold the same cores")
    return out


def all_kept(position: int, k: int) -> bool:
    """qc_common.h's qc_all_kept: the scored slots (32 a key tile row, ceil(complete / 32) rows) are at most K, so every complete
    block is kept and the launch skips the selection's rounds."""

    complete = (position + 1) // 4
    return -(-complete // 32) * 32 <= k


# The position on the device (kernels/qc_common.h): the hub's argument 7, and a streamer's "tile rows here" word.
POS_DEVICE, ROWS_DERIVED = 0xFFFFFFFF, 0x80000000


def position_rows_max(tile_rows: int) -> int:
    """The most key tile rows a streamer scores when it derives them: r = rank + 4 (core + 40 k) < tile_rows."""

    return -(-tile_rows // (fl.RING * fl.S)) if tile_rows else 0


def plan_rows(tile_rows: int) -> list[list[list[int]]]:
    """Per chip, per streamer: the key tile rows it scores.  Tile row r is chip r mod 4's; the chip's rows go to its cores in turn."""

    plan = [[[] for _ in range(fl.S)] for _ in range(fl.RING)]
    for r in range(tile_rows):
        plan[r % fl.RING][(r // fl.RING) % fl.S].append(r)
    return plan


def row_places(n: int, position: int, q: int) -> tuple[int, int]:
    """Where projection output row n goes in the hub's region, and where a second time (0: nowhere): the swapped pairs."""

    slot = lambda i, row: QH["SLOT"] + i * 4096 + row * 128
    pair = lambda i, t: QH["SS"] + i * 256 + (1 - t) * 128 if t < 2 else 0
    if n < 4:
        return slot(S_IQ, n), pair(SS_IQ, n)
    if n < 8:
        ring, t = QH["RING"] + q * 4096, n - 4
        return ring + (position % 4) * 512 + t * 128, (ring + 2048 + (position % 4) * 256 + (1 - t) * 128 if t < 2 else 0)
    if n < 16:
        return slot(S_K, 8 + n - 8), pair(SS_K, n - 8)
    if n < 24:
        return slot(S_V, n - 16), 0
    if n < 72:
        h, t = divmod(n - 24, 8)
        return slot(S_Q + h, t), pair(SS_Q + h, t)
    h, t = divmod(n - 72, 8)
    return (QH["GATEF"] + (8 * h + t) * 128 if h < 4 else QH["GATEF"] + 4096 + (8 * (h - 4) + t) * 128), 0


def as_held(m: np.ndarray, fixed: str) -> np.ndarray:
    """A weight matrix as the device holds it, the output index last: BF8 is sixteen consecutive outputs of one input sharing
    the largest exponent, a sign and seven bits each (a tile row's half); BF16 is every value rounded to bf16."""

    m = np.asarray(m, np.float32)
    if fixed == "bf16":
        return torch.from_numpy(m).to(torch.bfloat16).float().numpy()
    g = m.reshape(*m.shape[:-1], m.shape[-1] // 16, 16).astype(np.float64)
    top = np.abs(g).max(-1, keepdims=True)
    step = np.exp2(np.floor(np.log2(np.maximum(top, 1e-300))) - 6.0)
    q = np.clip(np.rint(g / step), -127, 127) * step
    return np.where(top > 0, q, 0.0).reshape(m.shape).astype(np.float32)


def weight_tile(w) -> np.ndarray:
    """A layer's rotation weights as the hub's fp32 tile: A (1 + w, scaled) of the index query at value 0, of the key at 128,
    of the query at 384, of the block key at 640; B ((1 + w)[swapped] with the rotation's signs, the first 64 values) at 768,
    832, 896, 960."""

    t = np.zeros(1024, np.float64)
    for (name, scale), a_at, b_at in zip((("index_q_norm", 1.0 / math.sqrt(128.0)), ("k_norm", 1.0), ("q_norm", 1.0 / 16.0), ("index_k_norm", 1.0)),
                                         (0, 128, 384, 640), (768, 832, 896, 960)):
        w1 = 1.0 + f64(getattr(w, name))
        t[a_at : a_at + len(w1)] = w1 * scale
        t[b_at : b_at + 64] = w1[SWAP] * SIGN * scale
    return t.astype(np.float32)


class QsaStep:
    """The launch for the QSA layers ``layers`` (their order is the order of the per-layer state).  ``base``: the address of
    the route hub's region tensor (free on every other core); ``geo``: the route launch's geometry."""

    def __init__(self, mesh, geo, base: int, region_bytes: int, layers: list[int], fixed: str, cos_table, sin_table, load: bool = True, sem_addrs=None):
        if QH["REGION"] > region_bytes:
            raise RuntimeError(f"the second hub's region ({QH['REGION']} bytes) does not fit the route hub's range ({region_bytes})")
        if base % 64:
            raise RuntimeError("the shared L1 range is not 64-byte aligned")
        self.mesh, self.base, self.layers, self.fixed = mesh, base, list(layers), fixed
        self.hub2 = second_hub(geo)
        self.geo = geometry(geo, self.hub2)
        # True: the hub multicasts to merged_rects(geo.rects), the same cores in three rectangles in place of four (hub_rects);
        # its runtime arguments alone change, so every build keeps its binaries.  The R-row launch takes its rectangles from
        # these arguments (b1/fused_ops/qsa_rows/op.py).
        self.three_rects = False
        self.tight_rects = None
        self.cos, self.sin = cos_table, sin_table
        # the two arrival counters: the route launch's own addresses on this hub's core when given (no L1 is taken), zeroed in reset()
        self.sems = None if sem_addrs else [ttnn.create_global_semaphore(mesh, bench.crs([self.hub2]), 0) for _ in range(2)]
        self.sem_addrs = list(sem_addrs) if sem_addrs else [int(ttnn.get_global_semaphore_address(s)) for s in self.sems]
        self.enabled = True
        # Where the launch takes its position (SERVING.md 5.1).  "args": the launch's runtime arguments, rebuilt every token.
        # "device": the QSA hub reads ``position_tensor`` (a UINT32 [1,1,1,1] scalar a chip, production's
        # ``state.position.scalar``) at the launch's start and the streamers derive their key rows from the count it sends,
        # so the arguments depend on the position modulo 4 alone and a trace replays inside its residue class.  With
        # QWEN38_QSA_POS=device the harness keeps a scalar of its own and writes the position into it before a token's launches.
        self.position_source, self.position_tensor, self._own_position, self._position_written = "args", None, False, None
        if os.environ.get("QWEN38_QSA_POS", "") == "device":
            self.position_tensor = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                   device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            self.position_source, self._own_position = "device", True
        self.zeros = ttnn.from_torch(torch.zeros((1, 1, 32, 512), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                     memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        self.out = osh.upload_sharded(mesh, torch.zeros((1, 1, 1, 2560)))
        self._out_topology = self.out.tensor_topology()
        self.strips, self.w1, self.eps, self.wstore = {}, {}, None, None
        self.strip_for = {}  # slot -> the layer whose strip the slot's launch reads (the diagnostic's hybrid controls; default the slot's own)
        self._mhz = {}
        self._mats = {}  # layer -> (the four chips' projection rows, the output projection), float32, for the checks
        self.launches = 0
        self._plans = {}
        self.deferred = None  # attention_route.AttentionRoute: launch() hands it the arguments, and it runs them with the route's
        if load:
            self.load()

    def load(self):
        tiles = []
        for layer in self.layers:
            strip = qlayer.load_strip(self.mesh, layer, self.fixed)
            w = strip["weights"].w
            self.strips[layer] = strip
            self.w1[layer] = {name: 1.0 + f64(getattr(w, name)) for name in ("index_q_norm", "index_k_norm", "q_norm", "k_norm")}
            self.eps = float(w.rms_norm_eps)
            tiles.append(weight_tile(w))
        self._tiles = list(tiles)
        tiles += [np.zeros(1024, np.float32)] * (N_QSA - len(tiles))
        self.wstore = ttnn.from_torch(torch.from_numpy(np.stack(tiles)).reshape(1, 1, N_QSA, 1024), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                      device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        for name in ("zeros", "wstore", "cos", "sin", "out"):
            if getattr(self, name).buffer_address() % 64:
                raise RuntimeError(f"{name} is not 64-byte aligned in DRAM")
        self.reset()

    def add_layer(self, layer: int) -> int:
        """The MTP layer's launch (opt-in, ``PERSIST_MTP_LAUNCH=1``, which gives the region a thirteenth ring): its strip, its norms' weights and
        its rotation tile are put beside the twelve's, in place (the weight store keeps its address).  -> its index q."""

        if len(self.layers) >= N_QSA:
            raise RuntimeError(f"all {N_QSA} QSA ring slots are taken (PERSIST_MTP_LAUNCH=1 makes thirteen)")
        if layer in self.layers:
            raise RuntimeError(f"layer {layer} is already a QSA launch layer")
        strip = qlayer.load_strip(self.mesh, layer, self.fixed)
        w = strip["weights"].w
        self.layers.append(layer)
        self.strips[layer] = strip
        self.w1[layer] = {name: 1.0 + f64(getattr(w, name)) for name in ("index_q_norm", "index_k_norm", "q_norm", "k_norm")}
        self._tiles.append(weight_tile(w))
        tiles = self._tiles + [np.zeros(1024, np.float32)] * (N_QSA - len(self._tiles))
        host = ttnn.from_torch(torch.from_numpy(np.stack(tiles)).reshape(1, 1, N_QSA, 1024), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        ttnn.copy_host_to_device_tensor(host, self.wstore)
        return len(self.layers) - 1

    def reset(self, *, writer=None, keep_rings: bool = False):
        """The second hub's region and the streamers' regions as a first launch needs them (zeros; the constants).  ``keep_rings``: the
        second hub's rings (the tail rows of every layer) are left as they are, everything else is written again."""

        if bench.MOCK:
            return
        emit = writer or write
        geo = self.geo
        zeros = QH["RING"] if keep_rings else QH["REGION"]
        for d in geo.device_ids:
            emit(d, geo.ctrl_noc, self.base, bytes(zeros))
            emit(d, geo.ctrl_noc, self.base + QH["ONES"], self.hub_ones())
            for address in self.sem_addrs:
                emit(d, geo.ctrl_noc, address, bytes(4))
            for core in geo.streamers:
                emit(d, geo.noc[core], self.base, bytes(QC["REGION"]))
                emit(d, geo.noc[core], self.base + QC["Q"] + 48 * 64, self.unit_tile())
                emit(d, geo.noc[core], self.base + QC["ONES"], self.streamer_ones())

    @staticmethod
    def hub_ones() -> bytes:
        ones = np.zeros((4, 16, 16), np.float32)
        ones[:, 0] = 1.0
        return bf16_bytes(ones.reshape(-1)) + bytes(2048)

    @staticmethod
    def unit_tile() -> bytes:
        unit = np.zeros(32, np.float32)
        unit[0] = 1.0
        return bf16_bytes(unit)

    @staticmethod
    def streamer_ones() -> bytes:
        return bf16_bytes(np.ones(1024, np.float32))

    def clobbered(self) -> tuple[int, int]:
        """(cores whose constants are not as ``reset`` wrote them, cores checked): the second hub's ones tile and each streamer's ones and unit
        tiles, read back.  Programs that ran in between and used these cores' free L1 (the range of the route hub's region tensor is free on
        every core but the route hub's) overwrite them."""

        if bench.MOCK:
            return 0, 0
        geo, bad, total = self.geo, 0, 0
        hub, unit, ones = self.hub_ones(), self.unit_tile(), self.streamer_ones()
        for d in geo.device_ids:
            total += 1
            bad += read(d, geo.ctrl_noc, self.base + QH["ONES"], len(hub)) != hub
            for core in geo.streamers:
                total += 1
                bad += (read(d, geo.noc[core], self.base + QC["ONES"], len(ones)) != ones
                        or read(d, geo.noc[core], self.base + QC["Q"] + 48 * 64, len(unit)) != unit)
        return int(bad), total

    def mats(self, layer: int):
        if layer not in self._mats:
            w = self.strips[layer]["weights"]
            ordered = [np.ascontiguousarray(w.ordered(c), np.float32) for c in range(fl.RING)]  # [3840 outputs, 2560 inputs]
            out = np.ascontiguousarray(w.out, np.float32)  # [2560 outputs, 6144 inputs]
            self._mats[layer] = (ordered, out, [np.ascontiguousarray(as_held(m.T, self.fixed).T) for m in ordered], np.ascontiguousarray(as_held(out.T, self.fixed).T))
        return self._mats[layer]

    def selected(self) -> np.ndarray:
        """After a launch: the kept blocks (the first chip's copy of the four lists), sorted."""

        d = self.geo.device_ids[0]
        lists = [self.peek(d, QH["XI"] + k * QH["XI_STRIDE"], QH["XI_STRIDE"], np.uint16) for k in range(fl.RING)]
        return np.sort(np.concatenate([l[1 : 1 + int(l[0])].astype(np.int64) for l in lists]))

    def rows_plan(self, tile_rows: int):
        if tile_rows not in self._plans:
            plan = plan_rows(tile_rows)
            if max((len(r) for chip in plan for r in chip), default=0) > qcore.MAX_ROWS:
                raise RuntimeError(f"{tile_rows} key tile rows are more than {qcore.MAX_ROWS} a core")
            self._plans[tile_rows] = plan
        return self._plans[tile_rows]

    # ---- the program
    def hub_rects(self) -> list[tuple]:
        """The hub's multicast rectangles (NoC-0 corners, cores, loopback): ``geo.rects``, or with ``three_rects`` the same cores
        in merged_rects' three."""

        if getattr(self, "tight_rects", None) is not None:
            return self.tight_rects
        return merged_rects(self.geo.rects) if self.three_rects else list(self.geo.rects)

    def write_position(self, position: int):
        """Refresh the private scalar for replay without rebuilding the QSA launch."""
        if not self._own_position:
            raise RuntimeError("cannot write an externally owned position")
        host = ttnn.from_torch(torch.full((1, 1, 1, 1), position, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        ttnn.copy_host_to_device_tensor(host, self.position_tensor)
        self._position_written = position

    def pieces(self, q: int, position: int, cache, keys, block, *, ids=None, sem0: int = 0, ring: int | None = None, handoff=None):
        """The launch's parts, before the fabric connections and the program: what ``program`` assembles into this launch, and
        the fused attention_route launch (b1/fused_ops/attention_route) assembles with the route's.

        ``ids``: the streamers' buffer indices (names as the module's *_CB; default this launch's own).  ``sem0``: the two DONE
        counters' semaphore ids are sem0 and sem0 + 1.  ``ring``: the F ring's tiles (default the strip's own).  ``handoff``:
        (semaphore id, noc x, noc y): once the output tensor is written the hub raises that semaphore on that core.
        -> a namespace: ``ranks`` (per rank: the streamers' runtime args per RISC, the hub's runtime args before the fabric's,
        the hub's compute kernel) and what the ranks share."""

        ids = {"K": K_CB, "QI": QI_CB, "OUT": OUT_CB, "IN": IN_CB, "T": T_CB, "Q": Q_CB, "E": E_CB, "ONES": ONES_CB, "MASK": MASK_CB, "F": F_CB,
               "ACT": ACT_CB, **(ids or {})}
        geo, strip = self.geo, self.strips[self.strip_for.get(q, self.layers[q])]
        ring = strip["ring"] if ring is None else ring
        complete = (position + 1) // 4
        tail_rows = position + 1 - 4 * complete
        completing = int(position % 4 == 3)
        device = self.position_source == "device"
        if device:
            if self.position_tensor is None:
                raise RuntimeError("position_source is 'device' and no position_tensor is set")
            if position_rows_max(-(-complete // 32)) > qcore.MAX_ROWS:
                raise RuntimeError(f"position {position}: a streamer would score more than {qcore.MAX_ROWS} key tile rows")
            if self._own_position and self._position_written != position:  # the harness's scalar: production's advances on the device
                self.write_position(position)
        rows_plan = None if device else self.rows_plan(-(-complete // 32))
        st, ctrl = osh.merged(geo.streamers), bench.crs([geo.ctrl])
        full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(geo.grid[0] - 1, geo.grid[1] - 1))])
        sreg = hub = self.base
        G = qcore.GROUPS
        stream_cbs = [fp.cb_descriptor(ids["K"], ttnn.bfloat16, 2048, 8, st), fl.tiny_cb(ids["QI"], ttnn.bfloat16, 64, 4, st), fl.tiny_cb(ids["OUT"], ttnn.float32, 128, 16, st),
                      fp.cb_descriptor(ids["IN"], ttnn.bfloat16, 2048, 16 * G, st), fp.cb_descriptor(ids["T"], ttnn.bfloat16, 2048, 16 * G, st),
                      fl.tiny_cb(ids["Q"], ttnn.bfloat16, 64, 4, st), fl.tiny_cb(ids["E"], ttnn.float32, 128, 6 * G, st),
                      fp.cb_descriptor(ids["ONES"], ttnn.bfloat16, 2048, 1, st), fp.cb_descriptor(ids["MASK"], ttnn.bfloat16, 2048, 1, st)]
        f_cb = fp.cb_descriptor(ids["F"], strip["dtype"], strip["tile"], ring, st)
        act_cb = fl.tiny_cb(ids["ACT"], ttnn.bfloat16, 64, 4, st)
        hub_cbs = []
        f, b = (ttnn.float32, 4096), (ttnn.bfloat16, 2048)
        for index, fmt, pages in ((H_VG, f, 1), (H_VH, f, 1), (H_VB, b, 1), (H_TOK, b, 4), (H_OUT, b, 2), (H_VF, f, 1), (H_O2, f, 1), (H_X2, f, 9), (H_SS, f, 9),
                                  (H_RC, f, 9), (H_M, f, 2), (H_O1, b, 3), (H_Q, b, 2), (H_O3, b, 1)):
            hub_cbs.append(fp.cb_descriptor(index, *fmt, pages, ctrl))
        semaphores = [fp.semaphore_descriptor(sem0, full), fp.semaphore_descriptor(sem0 + 1, full)]
        payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
        front = [("FRONT", "1"), ("STEP", "1")]
        hub_rects = self.hub_rects()
        rects = []
        for x0, y0, x1, y1, dests, loop in hub_rects:
            rects += [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]
        eps_bits = struct.unpack("<I", struct.pack("<f", self.eps))[0]
        front_args = [self.position_tensor.buffer_address() if device else position,  # the position, or where the hub reads it
                      cache.buffer_address(), keys.buffer_address(), self.cos.buffer_address(), self.sin.buffer_address(), self.wstore.buffer_address(),
                      q % fl.BANKS, (q // fl.BANKS) * 4096, block.buffer_address(), self.out.buffer_address()]
        if getattr(self, "tail_front", False):
            front_args[8] = QH["RING"] + q * 4096
        lines = gr_fold.line(self.mesh)
        core = ttnn.CoreCoord(*geo.ctrl)
        ranks = []
        exact = True  # every core's strip is exactly its units' tiles (a ring shared with a later block must be left empty)
        for rank, (coordinate, node) in enumerate(lines.ranks()):
            w_rt, r_rt, c_rt = [], [], []
            for j, scorer in enumerate(geo.streamers):
                c, rows = ttnn.CoreCoord(*scorer), ([] if device else rows_plan[rank][j])
                pad = [0] * (qcore.MAX_ROWS - len(rows))
                # the "tile rows here" word: the count, or (the position on the device) QC_ROWS_DERIVED | the chip's rank
                rows_word, sent = (ROWS_DERIVED | rank, 0) if device else (len(rows), complete)
                units = strip["plan"][j]
                proj, outs = [u for u in units if u[0] == -1], [u for u in units if u[0] != -1]
                off, total = strip["info"][j]
                if getattr(self, "tail_front", False):
                    # Keep the underlying strip intact for the multi-row verifier.
                    if units != proj + outs or len(proj) != 3 or any(u.tiles != 80 for _, u, _, _ in proj):
                        raise ValueError("unexpected QSA projection strip")
                    skip = sum(u.tiles for _, u, _, _ in proj)
                    off, total, units, proj = off + skip, total - skip, outs, []
                exact = exact and total == sum(u.tiles for _, u, _, _ in units)
                places = [v for _, _, (n,), _ in proj for v in row_places(n, position, q)]
                w_rt.append((c, [sreg, *geo.ctrl_noc, hub, j, sent, rows_word, *rows, *pad, len(outs), *[QH["OUTP"] + o for _, _, offs, _ in outs for _, o in offs],
                                 len(proj), *places]))
                r_rt.append((c, [j // fl.R, keys.buffer_address(), cache.buffer_address(), sreg, j, self.zeros.buffer_address(), rows_word, *rows, *pad,
                                 strip["tensor"].buffer_address() + off * strip["tile"], total, sum(u.tiles for _, u, _, _ in proj)]))
                c_rt.append((c, [rows_word | (j << 8) if device else len(rows), sreg, len(outs), *[u.act_start | (u.kt << 16) for _, u, _, _ in outs], len(proj),
                                 *[u.act_start | (u.kt << 16) for _, u, _, _ in proj]]))
            hub_compute = fp.compute_kernel(f"{fl.KDIR}/qc_hub_compute.cpp", ctrl,
                                            [H_VG, H_VH, H_VB, H_TOK, H_OUT, QH["PART"], QH["GATE"], H_VF, H_O2, QH["OUTP"], H_X2, H_SS, H_RC, H_M, H_O1, H_Q, QH["SLOT"],
                                             QH["W"], QH["ONES"], QH["GATEF"], eps_bits, QH["SS"], QH["CS"], H_O3],
                                            [(core, [hub, fl.S, completing, QH["RING"] + q * 4096])], front, fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True,
                                            dst_full_sync=True, unpack_to_dest_fp32=[H_VF])
            rt = [rank, hub, sreg, *self.sem_addrs, fl.S, qcore.K, POS_DEVICE if device else (complete if tail_rows else 0), tail_rows,
                  len(hub_rects), *rects, *front_args]
            ranks.append(types.SimpleNamespace(coordinate=coordinate, node=node, reader=r_rt, compute=c_rt, writer=w_rt, hub_compute=hub_compute, hub_rt=rt))
        hub_defines = front + [("MAX_PAYLOAD", str(payload))] + ([("QC_SEM0", str(sem0))] if sem0 else [])
        if handoff is not None:
            hub_defines += [("HANDOFF_SEM", str(handoff[0])), ("HANDOFF_X", str(handoff[1])), ("HANDOFF_Y", str(handoff[2]))]
        return types.SimpleNamespace(
            ranks=ranks, lines=lines, st=st, hub=ctrl, hub_core=core, sems=semaphores, stream_cbs=stream_cbs, f_cb=f_cb, act_cb=act_cb, hub_cbs=hub_cbs,
            ring=ring, f_dtype=strip["dtype"], f_tile=strip["tile"], ids=ids, front=front, strip_exact=exact,
            reader_ct=[ids["K"], ids["IN"], ids["F"]], reader_defines=front + [("F_RING", str(ring))],
            compute_ct=[ids[k] for k in ("K", "QI", "OUT", "IN", "T", "Q", "E", "ONES", "MASK", "F", "ACT")], writer_ct=[ids["OUT"]],
            hub_dm_ct=[H_TOK, H_OUT, H_O2, H_O1, H_Q, H_O3], hub_defines=hub_defines, hub_source=f"{fl.KDIR}/qc_hub_dm.cpp",
            tensors=[block, cache, keys, strip["tensor"], self.cos, self.sin, self.wstore, self.zeros, self.out, *([self.position_tensor] if device else [])])

    def program(self, q: int, position: int, cache, keys, block):
        if self.position_source == "device":
            raise RuntimeError("the standalone QSA launch's streamer kernels take the rows from their arguments: the position on the device "
                               "runs in the fused launches (attention_route, layer_route), whose streamers are the QsaStreamer block")
        p = self.pieces(q, position, cache, keys, block)
        cbs = p.stream_cbs + [p.f_cb, p.act_cb] + p.hub_cbs
        out = ttnn.MeshProgramDescriptor()
        for rank, rk in enumerate(p.ranks):
            kernels = [fp.reader_kernel(f"{fl.KDIR}/qc_stream_r.cpp", p.st, p.reader_ct, rk.reader, defines=p.reader_defines),
                       fp.compute_kernel(f"{fl.KDIR}/qc_compute.cpp", p.st, p.compute_ct, rk.compute, p.front,
                                         fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True),
                       fp.writer_kernel(f"{fl.KDIR}/qc_stream_w.cpp", p.st, p.writer_ct, rk.writer, defines=p.front),
                       rk.hub_compute]

            def hub_dm(fwd, bwd):
                return [fp.reader_kernel(p.hub_source, p.hub, p.hub_dm_ct, [(p.hub_core, rk.hub_rt + list(bwd))], defines=p.hub_defines),
                        fp.writer_kernel(p.hub_source, p.hub, p.hub_dm_ct, [(p.hub_core, rk.hub_rt + list(fwd))], defines=p.hub_defines)]

            seed = fp.program_descriptor(kernels + hub_dm([], []), cbs=cbs, semaphores=p.sems)
            bwd = ttnn.setup_fabric_connection(rk.node, p.lines.nodes[rank - 1], 0, seed, p.hub_core) if rank > 0 else []
            fwd = ttnn.setup_fabric_connection(rk.node, p.lines.nodes[rank + 1], 0, seed, p.hub_core) if rank + 1 < fl.RING else []
            out[ttnn.MeshCoordinateRange(rk.coordinate, rk.coordinate)] = ttnn.ProgramDescriptor(
                kernels=kernels + hub_dm(fwd, bwd), semaphores=list(seed.semaphores), cbs=list(cbs))
        return out

    def launch(self, q: int, position: int, cache, keys, block):
        """One launch: this token's attention of QSA layer ``q`` at ``position``.  -> the output tensor (rewritten every launch)."""

        if self.deferred is not None:  # the fused launch (attention_route) runs this with the layer's route
            self.deferred.defer(q, position, cache, keys, block)
            return self.out
        strip = self.strips[self.layers[q]]
        ttnn.generic_op([block, cache, keys, strip["tensor"], self.cos, self.sin, self.wstore, self.zeros, self.out], self.program(q, position, cache, keys, block))
        # the op gives its output the topology of an input (the cache's pair grouping was found on it, and then on the residual
        # the route launch wrote from it): the output is hidden-sharded, as it was made
        self.out.update_tensor_topology(self._out_topology)
        self.launches += 1
        return self.out

    # ---- the hook on today's layer
    def install(self, attention, q: int, block_of, check=None, today=None):
        """Replace ``attention.forward_decode`` (a Qwen38TTNNQSA) by the launch.  ``block_of()``: the layer's input tensor (the
        block tensor the launch before wrote).  ``check(q, position, state)``: called after a launch (untraced runs).
        Today's state object keeps its tensors; its counters advance as today's would; the raw-tail tensor is not kept (the
        open block's raw keys are in the hub's region), so the module's own state check is skipped for this layer."""

        from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module

        original, step, validate = attention.forward_decode, self, attention._validate_state
        attention._validate_state = lambda state: None if step.enabled else validate(state)

        def forward_decode(hidden_sharded, state, *, cos, sin, block_start_cos=None, block_start_sin=None, position=None, reuse_selection=None,
                           retain_input_state=False):
            if not step.enabled:  # today's attention on today's state (a comparison branch)
                result = original(hidden_sharded, state, cos=cos, sin=sin, block_start_cos=block_start_cos, block_start_sin=block_start_sin, position=position,
                                  reuse_selection=reuse_selection, retain_input_state=retain_input_state)
                if today is not None:
                    today(q, state.next_position, result)
                return result
            if reuse_selection is not None:
                raise RuntimeError("the launch does not reuse a selection")
            p = state.next_position
            if position is not None and position != p:
                raise ValueError(f"QSA decode position {position} does not match state position {p}")
            if state.raw_index_tail is not None:
                raise RuntimeError("the launch takes over only at a block boundary (today's raw tail is not carried over)")
            if getattr(step, "capture_tail", None) is not None:
                step.capture_tail(q, p)
            step.launch(q, p, state.packed_kv_cache, state.compressed_index_cache, block_of() if hidden_sharded is None else hidden_sharded)
            if check is not None:
                if step.deferred is not None:  # the launch has not run yet: check after the fused launch
                    step.deferred.after(lambda: check(q, p, state))
                else:
                    check(q, p, state)
            view = attention._allocate_view_id(state.epoch)
            nxt = dataclasses.replace(state, view_id=view, next_position=p + 1, compressed_blocks=(p + 1) // 4, raw_tail_count=(p + 1) % 4, raw_index_tail=None,
                                      kv_staging_owned=False, last_selection=None)
            if not retain_input_state:
                attention._live_views.pop(state.view_id)
                attention._protected_views.discard(state.view_id)
            return qsa_module.Qwen38TTNNQSAResult(step.out, nxt, None)

        attention.forward_decode = forward_decode
        return original

    # ---- reading the device (untraced runs)
    def peek(self, d, off, n, dtype=np.float32):
        return np.frombuffer(read(d, self.geo.ctrl_noc, self.base + off, n), dtype)

    def view(self, position: int, tail_inputs=None) -> dict:
        """After a launch: per chip the stamps, the kept lists, the pieces the hub holds, and every core's scores."""

        geo, complete = self.geo, (position + 1) // 4
        rows_plan = self.rows_plan(-(-complete // 32))
        chips = []
        for chip, d in enumerate(geo.device_ids):
            if d not in self._mhz:  # measured once a chip (0.2 s)
                self._mhz[d] = bench.wall_clock_mhz(d, *geo.ctrl_noc)
            mhz = self._mhz[d]
            s = struct.unpack("<27I", read(d, geo.ctrl_noc, self.base + QH["STAMP"], 108))
            lists = [self.peek(d, QH["XI"] + k * QH["XI_STRIDE"], QH["XI_STRIDE"], np.uint16) for k in range(fl.RING)]
            slot = lambda i: self.peek(d, QH["SLOT"] + i * 4096, 4096).astype(np.float64)
            gatef = self.peek(d, QH["GATEF"], 8192).astype(np.float64)
            scores = {}
            for j, core in enumerate(geo.streamers):
                rows = rows_plan[chip][j]
                if rows:
                    bits = np.frombuffer(read(d, geo.noc[core], self.base + QC["SCORES"], 64 * len(rows)), np.uint16).reshape(len(rows), 32)
                    scores.update({row: ref.bf16(bits[i]) for i, row in enumerate(rows)})
            chips.append({"us": [((s[i + 1] - s[i]) % (1 << 32)) / mhz for i in range(15)], "kept": int(s[26]), "ties_left": int(s[25]),
                          "lists": [l[1 : 1 + int(l[0])].astype(np.int64) for l in lists],
                          "x": tail_inputs[d] if tail_inputs is not None else ref.bf16(self.peek(d, QH["XIN"], 4 * 1280, np.uint16)),
                          "iq_raw": slot(S_IQ)[:128], "k_raw": slot(S_K)[256:512], "v_raw": slot(S_V)[:256], "q_raw": np.stack([slot(S_Q + h)[:256] for h in range(6)]),
                          "gate": np.concatenate([gatef[:1024], gatef[1024 : 1024 + 512]]),
                          "iq": ref.bf16(self.peek(d, QH["XQ"], 1024, np.uint16)).reshape(fl.RING, 128),
                          "q": ref.bf16(np.frombuffer(read(d, geo.noc[geo.streamers[0]], self.base + QC["Q"], 3072), np.uint16)).reshape(6, 256),
                          "gated": ref.bf16(self.peek(d, QH["RES"], 3072, np.uint16)), "out": self.peek(d, QH["OUT"], 2560).astype(np.float64),
                          "cs": self.peek(d, QH["CS"], 1024).astype(np.float64), "scores": scores})
        return {"chips": chips, "rows_plan": rows_plan}

    def ring(self, q: int) -> np.ndarray:
        """-> [chips, 4 positions, 128]: the open block's raw index keys as the hubs hold them."""

        return np.stack([self.peek(d, QH["RING"] + q * 4096, 2048).astype(np.float64).reshape(4, 128) for d in self.geo.device_ids])

    def examine(self, q: int, position: int, kv: list, keys: np.ndarray, row_dev: np.ndarray, key_dev, cos_rows, out_tensor: np.ndarray, tail_inputs=None) -> dict:
        """Every piece of the last launch against float64 on the device's own inputs to that piece.

        ``kv``: per chip [tokens, 512] float64, the cache as the device holds it INCLUDING this token's row (``row_dev``
        [chips, 512], read back).  ``keys``: [complete, 128] including this block's key when the token completes one
        (``key_dev`` [chips, 128], read back from every chip).  ``cos_rows``: (cos, sin, block-start cos, block-start sin)
        of the position, float64 [64] each (today's host rows).  ``out_tensor``: the output tensor read back, [2560]."""

        layer = self.layers[q]
        strip, w1, eps = self.strips[layer], self.w1[layer], self.eps
        if getattr(self, "tail_front", False) and tail_inputs is None:
            raise RuntimeError("missing QSA tail projection input")
        v = self.view(position, tail_inputs)
        chips, rows_plan = v["chips"], v["rows_plan"]
        complete = (position + 1) // 4
        tail_rows = position + 1 - 4 * complete
        cos, sin, bcos, bsin = cos_rows
        rot = qlayer.rotate
        x = chips[0]["x"].astype(np.float64)
        rec = {"layer": layer, "position": position, "blocks": complete, "tail_rows": tail_rows,
               "hubs_agree_on_input": all(np.array_equal(c["x"], chips[0]["x"]) for c in chips),
               "table_rows": float(max(np.abs(c["cs"][:128] - np.concatenate([cos, sin])).max() for c in chips))}
        mats, w_out, mats_held, w_out_held = self.mats(layer)
        x32 = x.astype(np.float32)
        ordered = [(mats_held[c] @ x32).astype(np.float64) for c in range(fl.RING)]
        exact = [(mats[c] @ x32).astype(np.float64) for c in range(fl.RING)]
        proj = [{"iq_raw": o[:128], "rawk": o[128:256], "k_raw": o[256:512], "v_raw": o[512:768], "q_raw": o[768:2304].reshape(6, 256), "gate": o[2304:]} for o in ordered]
        ring = self.ring(q)
        for c in range(fl.RING):
            chips[c]["rawk"] = ring[c][position % 4]
        cmp_ = lambda name: ref.compare(np.concatenate([np.ravel(chips[c][name]) for c in range(fl.RING)]), np.concatenate([np.ravel(proj[c][name]) for c in range(fl.RING)]))
        rec["projections"] = {name: cmp_(name) for name in ("iq_raw", "rawk", "k_raw", "v_raw", "q_raw", "gate")}
        got_all = np.concatenate([np.concatenate([np.ravel(chips[c][name]) for name in ("iq_raw", "rawk", "k_raw", "v_raw", "q_raw", "gate")]) for c in range(fl.RING)])
        rec["projections_against_exact_weights"] = ref.compare(got_all, np.concatenate(exact))
        iq_want = np.stack([rot(chips[c]["iq_raw"], w1["index_q_norm"], cos, sin, eps) / math.sqrt(128.0) for c in range(fl.RING)])
        q_want = [rot(chips[c]["q_raw"], w1["q_norm"], cos, sin, eps) / 16.0 for c in range(fl.RING)]
        row_want = [np.concatenate([chips[c]["v_raw"], rot(chips[c]["k_raw"], w1["k_norm"], cos, sin, eps)]) for c in range(fl.RING)]
        rec.update(index_query=ref.compare(chips[0]["iq"], iq_want), hubs_agree_on_index_queries=all(np.array_equal(c["iq"], chips[0]["iq"]) for c in chips),
                   query=ref.compare(np.stack([c["q"] for c in chips]), np.stack(q_want)), cache_row=ref.compare(row_dev, np.stack(row_want)))
        if position % 4 == 3:
            rec["block_key"] = max(ref.compare(key_dev[c], rot(ring[c].mean(0), w1["index_k_norm"], bcos, bsin, eps)) for c in range(fl.RING))
            rec["chips_agree_on_block_key"] = all(np.array_equal(key_dev[c], key_dev[0]) for c in range(fl.RING))
        scores = np.full(max(complete, 1), np.nan)
        for chip in chips:
            for row, values in chip["scores"].items():
                n = min(32, complete - 32 * row)
                scores[32 * row : 32 * row + n] = values[:n]
        scores = scores[:complete]
        chosen = [np.sort(np.concatenate(c["lists"])) if any(len(l) for l in c["lists"]) else np.zeros(0, np.int64) for c in chips]
        if complete:
            want_scores = ref.block_scores(chips[0]["iq"] * math.sqrt(128.0), keys[:complete])
            mine, ties = qcore.device_rule(scores, rows_plan, qcore.K)
            rec.update(scores=ref.compare(scores, want_scores), ties=ties,
                       not_in_float64_selection=int(len(np.setdiff1d(chosen[0], np.argsort(-want_scores, kind="stable")[: min(qcore.K, complete)]))))
        else:
            mine = np.zeros(0, np.int64)
            rec.update(scores=0.0, not_in_float64_selection=0)
        rec.update(chips_agree=all(np.array_equal(c, chosen[0]) for c in chosen), set_equals_device_rule=bool(np.array_equal(chosen[0], mine)),
                   kept=int(len(chosen[0])), scores_all_seen=bool(not np.isnan(scores).any()))
        tail = np.arange(4 * complete, 4 * complete + tail_rows)
        rows = np.concatenate([np.repeat(4 * chosen[0], 4) + np.tile(np.arange(4), len(chosen[0])), tail]).astype(np.int64)
        sig = lambda g: 1.0 / (1.0 + np.exp(-g))
        want_gated = np.stack([ref.attention(chips[c]["q"] * 16.0, kv[c], rows).reshape(-1) * sig(chips[c]["gate"]) for c in range(fl.RING)])
        logit = np.concatenate([(chips[c]["q"] @ kv[c][rows, 256:].T).reshape(-1) for c in range(fl.RING)]) if rows.size else np.zeros(1)
        rec.update(logit_max=float(logit.max()), logit_min=float(logit.min()))
        rec["logit_head_max"] = [(chips[c]["q"] @ kv[c][rows, 256:].T).max(1).tolist() if rows.size else [0.0] * 6 for c in range(fl.RING)]  # the exponents the streamers' exp takes (no max is subtracted)
        # The same attention in the eager layer's form (scores rounded to BF16 before the maximum) and with the query from the exact
        # weights: how far each moves the gated values on this row's own cache (float64, no device value in the comparison).
        gated_bf16 = np.stack([ref.attention_bf16_scores(chips[c]["q"] * 16.0, kv[c], rows).reshape(-1) * sig(chips[c]["gate"]) for c in range(fl.RING)])
        gated_xq = np.stack([ref.attention(rot(exact[c][768:2304].reshape(6, 256), w1["q_norm"], cos, sin, eps), kv[c], rows).reshape(-1) * sig(chips[c]["gate"])
                             for c in range(fl.RING)])
        rec.update(bf16_scores_effect=ref.compare(gated_bf16, want_gated), exact_query_effect=ref.compare(gated_xq, want_gated),
                   attended_rows=int(rows.size),
                   out_ref=(w_out @ want_gated.reshape(-1).astype(np.float32)).astype(np.float32),
                   out_ref_bf16_scores=(w_out @ gated_bf16.reshape(-1).astype(np.float32)).astype(np.float32))
        got = np.stack([c["gated"] for c in chips])
        out_dev = np.concatenate([c["out"] for c in chips])
        rec["gated_against_bf16_scores"] = ref.compare(got, gated_bf16)
        g32 = got.reshape(-1).astype(np.float32)
        rec.update(gated=ref.compare(got, want_gated), out=ref.compare(out_dev, (w_out_held @ g32).astype(np.float64)),
                   out_against_exact_weights=ref.compare(out_dev, (w_out @ g32).astype(np.float64)), out_tensor=ref.compare(out_tensor, out_dev),
                   us=[c["us"] for c in chips], selected=chosen[0].tolist(), out_dev=out_dev.astype(np.float32))
        pr = rec["projections"]
        rec["pass"] = bool(rec["hubs_agree_on_input"] and rec["table_rows"] == 0.0 and rec["chips_agree"] and rec["set_equals_device_rule"] and rec["scores_all_seen"]
                           and rec["hubs_agree_on_index_queries"] and max(pr.values()) < 1e-2 and rec["index_query"] < 1e-2 and rec["query"] < 1e-2
                           and rec["cache_row"] < 1e-2 and rec["scores"] < 2e-2 and rec["gated"] < 1e-2 and rec["out"] < 1e-2 and rec["out_tensor"] < 1e-2
                           and rec.get("block_key", 0.0) < 1e-2 and rec.get("chips_agree_on_block_key", True))
        return rec


class Checker:
    """After every launch (untraced runs): the device's row and block key read back into host mirrors of the cache and the
    keys, and ``QsaStep.examine`` on them.  ``rows``: the mirror's capacity in tokens."""

    PIECES = ("index_query", "query", "cache_row", "block_key", "scores", "gated", "out", "out_tensor", "projections_against_exact_weights", "out_against_exact_weights")

    def __init__(self, step: QsaStep, mesh, rows: int):
        self.step, self.mesh, self.rows = step, mesh, rows
        self.kv, self.keys, self.records, self.last, self.active = {}, {}, [], {}, True
        self.refs = []  # a launch's float64 attention outputs (exact softmax, and with BF16 scores): the draft probe reads them

    @staticmethod
    def chips(tensor) -> np.ndarray:
        return np.stack([ttnn.to_torch(t).float().numpy() for t in ttnn.get_device_tensors(tensor)])

    def capture_tail(self, one, q, p):
        # PD_FRONT uses XIN for raw key scratch. Sample the actual multicast
        # operand on each chip before the fused QSA route reuses ACT_H.
        if not self.active:
            return
        ttnn.synchronize_device(self.mesh)
        core = one.geo.noc[one.geo.streamers[0]]
        addr = one.act + fl.ACT["ACT_H"]
        self.pending_tail = (q, p, {
            d: ref.bf16(np.frombuffer(read(d, core, addr, 4 * 1280), np.uint16))
            for d in one.geo.device_ids
        })

    def mirror(self, q: int, state, upto: int):
        """The first ``upto`` tokens' rows and block keys of QSA layer ``q`` from the device (0: an empty cache)."""

        self.kv[q] = np.zeros((fl.RING, self.rows, 512), np.float32)
        self.keys[q] = np.zeros((self.rows // 4 + 1, 128), np.float32)
        if upto:
            t = ttnn.slice(state.packed_kv_cache, (0, 0, 0, 0), (1, 1, upto, 512), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.kv[q][:, :upto] = self.chips(t).reshape(fl.RING, upto, 512)
            ttnn.deallocate(t)
            blocks = -(-(upto // 4) // 32) * 32
            t = ttnn.slice(state.compressed_index_cache, (0, 0, 0, 0), (1, 1, blocks, 128), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.keys[q][: upto // 4] = self.chips(t)[0].reshape(blocks, 128)[: upto // 4]
            ttnn.deallocate(t)

    def __call__(self, q: int, p: int, state):
        if not self.active:
            return
        ttnn.synchronize_device(self.mesh)
        if q not in self.kv:
            self.mirror(q, state, 0)
        t = ttnn.slice(state.packed_kv_cache, (0, 0, p, 0), (1, 1, p + 1, 512), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        row = self.chips(t).reshape(fl.RING, 512).astype(np.float64)
        ttnn.deallocate(t)
        self.kv[q][:, p] = row
        key_dev = None
        if p % 4 == 3:
            first = (p // 4) // 32 * 32
            t = ttnn.slice(state.compressed_index_cache, (0, 0, first, 0), (1, 1, first + 32, 128), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            key_dev = self.chips(t).reshape(fl.RING, 32, 128)[:, p // 4 - first].astype(np.float64)
            ttnn.deallocate(t)
            self.keys[q][p // 4] = key_dev[0]
        out_t = osh.download_sharded(self.step.out).reshape(-1).astype(np.float64)
        tail_inputs = None
        if getattr(self.step, "tail_front", False):
            pending = getattr(self, "pending_tail", None)
            if pending is None or pending[:2] != (q, p):
                raise RuntimeError(f"missing QSA tail operand for layer {q}, position {p}")
            tail_inputs = pending[2]
            self.pending_tail = None
        rec = self.step.examine(q, p, self.kv[q], self.keys[q], row, key_dev, host_rows(p), out_t, tail_inputs)
        self.last[q] = {"out": rec.pop("out_dev"), "selected": np.array(rec["selected"], np.int64)}
        self.refs.append({"position": p, "out_ref": rec.pop("out_ref"), "out_ref_bf16_scores": rec.pop("out_ref_bf16_scores")})
        rec["phases_us"] = [[float(v) for v in u] for u in rec["us"]]  # the QSA hub's 15 intervals (STAMPS), chip by chip
        rec["us"] = [float(sum(u)) for u in rec["us"]]
        rec.pop("selected")
        self.records.append(rec)
        if not rec["pass"]:
            print("== " + describe(rec), flush=True)

    def summary(self) -> dict:
        r = self.records
        worst = {name: float(max((x.get(name, 0.0) for x in r), default=0.0)) for name in self.PIECES}
        worst["projections"] = float(max((max(x["projections"].values()) for x in r), default=0.0))
        return {"launches": len(r), "passed": int(sum(x["pass"] for x in r)), "worst": worst,
                "not_in_float64_selection": int(sum(x["not_in_float64_selection"] for x in r)),
                "launches_with_a_block_not_in_float64_selection": int(sum(x["not_in_float64_selection"] > 0 for x in r)),
                "median_us": float(np.median([np.median(x["us"]) for x in r])) if r else 0.0,
                "phases_us_last_position": self.phases()}

    def phases(self) -> dict:
        """Each QSA hub phase's median (chip 0) over the launches at the last position checked: where a QSA launch's time goes."""

        r = [x for x in self.records if "phases_us" in x]
        if not r:
            return {}
        last = max(x["position"] for x in r)
        rows = np.array([x["phases_us"][0] for x in r if x["position"] == last])
        return {"position": int(last), "launches": int(len(rows)), **{name: float(v) for name, v in zip(STAMPS, np.median(rows, 0))}}


def describe(rec: dict) -> str:
    pr = rec["projections"]
    return (f"{'PASS' if rec['pass'] else 'WRONG'} layer {rec['layer']} position {rec['position']}: {rec['blocks']} blocks (+{rec['tail_rows']} tail rows), kept "
            f"{rec['kept']}; projections {max(pr.values()):.2e}, index query {rec['index_query']:.2e}, query {rec['query']:.2e}, cache row {rec['cache_row']:.2e}"
            + (f", block key {rec['block_key']:.2e} (chips agree {rec['chips_agree_on_block_key']})" if "block_key" in rec else "")
            + f", scores {rec['scores']:.2e}, chips agree {rec['chips_agree']}, set = device rule {rec['set_equals_device_rule']}, gated {rec['gated']:.2e}, "
            f"output projection {rec['out']:.2e} (with the weights as held; exact weights: projections {rec['projections_against_exact_weights']:.2e}, output "
            f"projection {rec['out_against_exact_weights']:.2e}), output tensor against the hub's fp32 {rec['out_tensor']:.2e}, table rows off by {rec['table_rows']:.1e}, "
            f"inputs agree {rec['hubs_agree_on_input']}")


def host_rows(position: int):
    """Today's host RoPE rows of a position and of its block's start: float64 [64] cos, sin, cos, sin."""

    from models.demos.blackhole.qwen38_flash_next import mrope

    inv = mrope.rope_inverse_frequency()
    c, s = mrope.rope_row(position, inv)
    bc, bs = mrope.rope_row(position - position % 4, inv)
    return tuple(t.float().reshape(-1).numpy().astype(np.float64) for t in (c, s, bc, bs))


def rope_tables(mesh, length: int):
    """Two BF16 ROW_MAJOR [1,1,length,64] replicated tables as today's Qwen38TTNNRoPETable builds them (row p is rope_row(p))."""

    from models.demos.blackhole.qwen38_flash_next import mrope

    cos, sin = mrope.rope_table(length, mrope.rope_inverse_frequency())
    up = lambda t: ttnn.from_torch(t.reshape(1, 1, length, 64).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    return up(cos), up(sin)


def self_test(mesh, a, out: Path) -> bool:
    """Two QSA layers' launches on the captured 8K context, in today's tensor layouts, three consecutive tokens each (the
    last completes a block; the block's first raw key is a stand-in, the capture does not hold it)."""

    z = np.load(a.capture)
    layers = [int(v) for v in a.layers.split(",")]
    geo = bench.geometry(mesh, fl.R)
    hub_t = fl.sharded_l1(mesh, [geo.ctrl], osh.HUB_BYTES)  # as the route launch allocates its hub's region
    positions = ref.positions(z, layers[0])
    ctx = (max(positions) // 32 + 2) * 32
    cos_t, sin_t = rope_tables(mesh, ctx)
    step = QsaStep(mesh, geo, hub_t.buffer_address(), osh.HUB_BYTES, layers, a.fixed, cos_t, sin_t)
    print(f"second hub {step.hub2} beside {geo.ctrl}; {len(step.geo.rects)} multicast rectangles; region {QH['REGION']} of {osh.HUB_BYTES} bytes", flush=True)
    ok, recs = True, []
    for q, layer in enumerate(layers):
        kv_bits = z[f"L{layer}_kv_bf16"].copy()  # [4, tokens, 512]
        key_bits = z[f"L{layer}_block_keys_bf16"].copy()
        todays_rows = {p: ref.bf16(kv_bits[:, p]) for p in positions}
        for p in positions:
            kv_bits[:, p] = 0
        todays_key = ref.bf16(key_bits[max(positions) // 4])
        key_bits[max(positions) // 4] = 0
        host = np.zeros((fl.RING, 1, ctx, 512), np.uint16)
        host[:, 0, : kv_bits.shape[1]] = kv_bits
        blocks = ctx // 4
        hk = np.zeros((1, 1, blocks, 128), np.uint16)
        hk[0, 0, : min(blocks, len(key_bits))] = key_bits[:blocks]
        as_bf16 = lambda u: torch.from_numpy(u.view(np.int16).copy()).view(torch.bfloat16)
        cache = ttnn.from_torch(as_bf16(host), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        keys = ttnn.from_torch(as_bf16(hk), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        if cache.buffer_address() % 64 or keys.buffer_address() % 64:
            raise RuntimeError("today's layouts are not 64-byte aligned in DRAM")
        kv = [ref.bf16(kv_bits[c]) for c in range(fl.RING)]
        keys64 = ref.bf16(key_bits)
        first = min(positions)
        if not bench.MOCK:  # the stand-in for the raw key of the block's first position: the first captured position's
            raw = ref.record(z, layer, first)["raw_key"].reshape(fl.RING, 128).astype(np.float32)
            for c, d in enumerate(geo.device_ids):
                slot = (first - 1) % 4
                write(d, step.geo.ctrl_noc, step.base + QH["RING"] + q * 4096 + slot * 512, raw[c].tobytes())
                write(d, step.geo.ctrl_noc, step.base + QH["RING"] + q * 4096 + 2048 + slot * 256, raw[c][SWAP].tobytes())
        for p in positions:
            r = ref.record(z, layer, p)
            block = osh.upload_sharded(mesh, torch.from_numpy(r["input"].reshape(1, 1, 1, 2560).astype(np.float32)))
            us = []
            for rep in range(a.repeats):
                osh.guarded(mesh, lambda: step.launch(q, p, cache, keys, block), a.timeout, f"layer {layer} position {p}")
                if bench.MOCK:
                    print("compiled", flush=True)
                    return True
                us.append([step.view(p)["chips"][c]["us"] for c in range(fl.RING)] if rep else None)
            cache_dev = [ttnn.to_torch(t).float().numpy().reshape(ctx, 512).astype(np.float64) for t in ttnn.get_device_tensors(cache)]
            keys_dev = [ttnn.to_torch(t).float().numpy().reshape(blocks, 128).astype(np.float64) for t in ttnn.get_device_tensors(keys)]
            out_t = osh.download_sharded(step.out).reshape(-1).astype(np.float64)
            row_dev = np.stack([cache_dev[c][p] for c in range(fl.RING)])
            for c in range(fl.RING):
                kv[c][p] = row_dev[c]
            key_dev = None
            if p % 4 == 3:
                key_dev = np.stack([keys_dev[c][p // 4] for c in range(fl.RING)])
                keys64[p // 4] = key_dev[0]
            rec = step.examine(q, p, kv, keys64, row_dev, key_dev, host_rows(p), out_t)
            todays_out = r["output"].reshape(-1).astype(np.float64)
            timed = np.array([l for launch in us[1:] for l in launch]) if len(us) > 1 else np.zeros((1, 15))
            rec.update(out_against_today=ref.compare(rec["out_dev"], todays_out), cache_row_against_today=ref.compare(row_dev, todays_rows[p]),
                       not_in_todays=int(len(np.setdiff1d(np.array(rec["selected"]), np.sort(r["block_ids"][: min(qcore.K, rec["blocks"])])))),
                       total_us=float(np.median(timed.sum(1))), phase_us=dict(zip(STAMPS, [float(x) for x in np.median(timed, 0)])))
            if key_dev is not None:
                rec["block_key_against_today"] = ref.compare(key_dev[0], todays_key)
            rec.pop("out_dev")
            rec.pop("us")
            ok = ok and rec["pass"]
            recs.append(rec)
            print("== " + describe(rec), flush=True)
            print(f"   against today's: output {rec['out_against_today']:.2e}, cache row {rec['cache_row_against_today']:.2e}, {rec['not_in_todays']} blocks not in today's"
                  + (f", block key {rec['block_key_against_today']:.2e} (with the stand-in)" if key_dev is not None else "")
                  + f"; {rec['total_us']:.1f} us: " + ", ".join(f"{n} {rec['phase_us'][n]:.1f}" for n in STAMPS), flush=True)
            ttnn.deallocate(block)
        ttnn.deallocate(cache)
        ttnn.deallocate(keys)
    (out / "qstep-self.json").write_text(json.dumps({"layers": layers, "fixed": a.fixed, "second_hub": list(step.hub2), "rects": len(step.geo.rects), "cases": recs}, indent=1))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layers", default="3,47")
    ap.add_argument("--fixed", default="bf8", choices=("bf8", "bf16"))
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mesh = osh.open_mesh()
    ok = False
    try:
        ok = self_test(mesh, a, out)
    finally:
        osh.close_mesh(mesh)
    sys.exit(0 if ok else 4)


if __name__ == "__main__":
    main()
