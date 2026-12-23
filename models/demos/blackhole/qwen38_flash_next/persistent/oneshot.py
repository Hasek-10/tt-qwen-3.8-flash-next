# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The one-pair persistent kernels as ONE LAUNCHED PROGRAM a layer inside today's decode step ("program B"): it stands in
for ``Qwen38TTNNDecoderLayer._route_through_gr_and_moe`` (attention GR write, MLP GR read, MoE, MLP GR write).  Today's
attention GR read and attention (GDN, QSA) run unchanged before it.

The program reads today's tensors itself: the attention output, the attention pair's injection and, when the residual did
not come from the launch before, the residual; it writes the new residual into one fixed tensor (row 0 of its 80 tiles; the
padding stays zero) and keeps a copy in the hub's L1.  It is not persistent: the kernels are relayed on every launch.

    python -m ...persistent.oneshot --mode self --layers 2,3 --rows 50,17 --out DIR     program B alone, captured inputs
    python -m ...persistent.oneshot --mode m2 --layers 2,3,4,5 --out DIR                real attention, today's path beside it
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench, bfp
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

# the injection as FP32 words and as read, and the second halves of the tiles' rows as read
# OUTP: the GDN output projection's partial rows, an fp32 slab a source chip.  They are summed before the step's own phases
# start, so they lie in the gate|up partials' area (GU), which is written later in the step: every byte of the hub's
# region is L1 taken from all cores, and today's attention GR read leaves only about 6 KB spare beside this harness.
HUB = {**fl.HUB, "INJA_OFF": fl.HUB_BYTES, "INJB_OFF": fl.HUB_BYTES + 64, "STAGE_OFF": fl.HUB_BYTES + 128, "OUTP_OFF": fl.HUB["GU_OFF"]}
HUB_BYTES = fl.HUB_BYTES + 128 + 100 * 64
assert 4 * 4096 <= 4 * fl.SIZES["GU_STRIDE"]
F_RING = {"bf8": 300, "bf16": 150}  # tiles: the streamers' fixed-weight ring when a launch carries a projection (about 320 KB)
CAPTURES = os.path.expanduser("~/flash-next-persistent/captures-attn")
ORACLE = os.path.expanduser("~/flash-next-persistent/captures-full/oracle.npz")


def upload_sharded(mesh, host: torch.Tensor):
    """``[1,B,1,2560]`` as today's HIDDEN_SHARDED tensor: each chip its 640 columns, BF16 tiles in DRAM (tp_harness)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

    return ttnn.from_torch(host.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)))


def upload_replicated(mesh, host: torch.Tensor):
    return ttnn.from_torch(host.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def download_sharded(tensor) -> np.ndarray:
    return torch.cat([ttnn.to_torch(s).to(torch.float32) for s in ttnn.get_device_tensors(tensor)], dim=3).reshape(-1).numpy()


def merged(cores) -> ttnn.CoreRangeSet:
    """Each row's runs of adjacent cores as one range.  ``bench.crs`` makes one range a core, and the dispatcher relays every
    kernel binary once per range on every launch: 40 times for the streamers, measured as about 85 us a launch."""

    rows: dict[int, list[int]] = {}
    for x, y in cores:
        rows.setdefault(y, []).append(x)
    ranges = []
    for y in sorted(rows):
        xs = sorted(rows[y])
        start = prev = xs[0]
        for x in xs[1:]:
            if x != prev + 1:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(start, y), ttnn.CoreCoord(prev, y)))
                start = x
            prev = x
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(start, y), ttnn.CoreCoord(prev, y)))
    return ttnn.CoreRangeSet(ranges)


def checksum(local: np.ndarray) -> int:
    """fl_hub_dm.cpp's CHECK_STEPS word for one chip's new residual: ``local`` is [4 branches, 640] float values that are exact BF16."""

    words = torch.from_numpy(np.ascontiguousarray(local, dtype=np.float32)).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint32).reshape(4, 320)
    h = 0
    for b in range(4):
        for v in words[b].tolist():
            h = (((h << 5) | (h >> 27)) & 0xFFFFFFFF) ^ v
    return h


class TailWeights(fl.Weights):
    """A layer's own (MLP) gated-residual pair, then the NEXT layer's attention pair: what a launch with a tail read streams."""

    def __init__(self, layer: int):
        super().__init__(layer, 1)
        self.gr.append(fl.Weights(layer + 1, 2).gr[0])


PROJ_WIDTH, PROJ_TILES = 4160, 130  # today's fused GDN projection row a chip: q 512 | k 512 | v 1536 | z 1536 | a | b (a tile each)


def gdn_projection(layer: int, chip: int) -> np.ndarray:
    """Layer ``layer``'s fused qkvzab projection for one chip in matmul orientation, float [2560, 4160]: tt/gdn.py's device
    shard with a and b each padded to a tile of columns, as today's ``weights.qkvzab`` is laid out."""

    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.tt.gdn import Qwen38GDNWeights

    shard = Qwen38GDNWeights.from_checkpoint(Qwen38Checkpoint(Path(bench.CHECKPOINT)), layer).device_shard(chip)
    pad = lambda m: torch.cat([m.float(), torch.zeros(32 - m.shape[0], m.shape[1])])
    fused = torch.cat([shard.qkv.float(), shard.z.float(), pad(shard.a), pad(shard.b)])
    assert tuple(fused.shape) == (PROJ_WIDTH, 2560), tuple(fused.shape)
    return fused.T.contiguous().numpy()


def gdn_out(layer: int, chip: int) -> np.ndarray:
    """Layer ``layer``'s output projection for one chip's 640 hidden columns from EVERY chip's gated values, in matmul
    orientation, float [6144, 640] (source chip d's 12 value heads are rows 1536 d .. 1536 d + 1535)."""

    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.tt.gdn import Qwen38GDNWeights

    w = Qwen38GDNWeights.from_checkpoint(Qwen38Checkpoint(Path(bench.CHECKPOINT)), layer).out.float()
    assert tuple(w.shape) == (2560, 6144), tuple(w.shape)
    return w[640 * chip : 640 * (chip + 1)].T.contiguous().numpy()


class LaunchWeights(fl.Weights):
    """What one launch streams besides the layer's own MLP pair: the next layer's attention pair (``tail``), the next GDN
    layer's fused projection (``proj``), this GDN layer's output projection (``out``)."""

    def __init__(self, layer: int, tail: bool, proj: bool, out: bool):
        super().__init__(layer, 1)
        if tail:
            self.gr.append(fl.Weights(layer + 1, 2).gr[0])
        self.launch_layer, self.with_proj, self.with_out = layer, proj, out

    def fixed(self, chip: int) -> dict:
        f = dict(super().fixed(chip))
        if self.with_proj == 2:
            from models.demos.blackhole.qwen38_flash_next.persistent import qlayer
            if not hasattr(self, "_front"):
                self._front = qlayer.LayerWeights(self.launch_layer + 1)
            f[("prj", 0)] = np.ascontiguousarray(self._front.ordered(chip).T)
        elif self.with_proj:
            f[("prj", 0)] = gdn_projection(self.launch_layer + 1, chip)
        if self.with_out:  # 48 K-tiles a source chip, and two of zeros: a unit is 50 tiles, a whole number of the reader's chunks
            m = gdn_out(self.launch_layer, chip)
            for d in range(fl.RING):
                f[("out", d)] = np.concatenate([m[1536 * d : 1536 * (d + 1)], np.zeros((64, 640), np.float32)])
        return f


def helper_banks(helpers: int) -> list[int]:
    """Helper core h reads its strip from DRAM bank h % BANKS."""

    return [h % fl.BANKS for h in range(helpers)]


def core_banks(helpers: int = 0) -> list[int]:
    """Each core's DRAM bank in a plan's order: the streamers', then the helper cores'."""

    return [j // fl.R for j in range(fl.S)] + helper_banks(helpers)


def launch_plan(tail: bool, proj: bool, out: bool, helpers: int = 0):
    """A streamer's units in the order it consumes them.  ``out``: first of all (phase -1) two of the 80 (output tile, source
    chip) units of the GDN output projection, their activations at the head of the activation region (48 tiles a chip).
    ``helpers``: that many helper cores follow the streamers in the plan (idle cores that run the streamer block for the two
    projections alone): helper h takes the second of streamer h's two output-projection units (h < S), and a share of the
    fused projection's (``proj_plan``).  Each unit is still one core's whole multiply, so the arithmetic is unchanged."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layout

    plan = [list(p) for p in (proj_plan(helpers) if proj else tail_plan() if tail else fl.fixed_plan(1))]
    plan += [[] for _ in range(fl.S + helpers - len(plan))]
    if proj == 2:
        plan = [[item for item in p if item[0] != 7 or item[2][0][1] < 120] for p in plan]
    if out:
        pre = [[] for _ in plan]
        for i in range(2 * fl.S):
            n, d = divmod(i, fl.RING)
            j = fl.S + i // 2 if (i % 2 and i // 2 < helpers) else i // 2
            pre[j].append((-1, layout.Unit("out", d, n, 0, 48 * d, kt=50), [("OUTP", d * 4096 + n * 128)], 0))
        plan = [pre[j] + plan[j] for j in range(len(plan))]
    return plan


class ProjWeights(fl.Weights):
    """TailWeights plus the next layer's fused GDN projection (the launch's third tail phase)."""

    def __init__(self, layer: int):
        super().__init__(layer, 1)
        self.gr.append(fl.Weights(layer + 1, 2).gr[0])
        self.next_layer = layer + 1

    def fixed(self, chip: int) -> dict:
        return {**super().fixed(chip), ("prj", 0): gdn_projection(self.next_layer, chip)}


def proj_plan(helpers: int = 0):
    """``tail_plan`` and, as phase 7, the 130 output tiles of the fused projection (80 K-tiles each) dealt round the streamers,
    then round the ``helpers`` helper cores (which follow the streamers in the plan), and so on: with 40 helpers no core has
    more than two of them (four on ten streamers without)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layout

    plan = tail_plan() + [[] for _ in range(helpers)]
    # Dealt with the banks interleaved, as layer.fixed_plan deals its extra units: the 130 tiles leave 10 over after three rounds,
    # and n % S put all 10 on banks 0 and 1 (2,730 and 2,710 tiles a launch against 2,310; ROOFLINE.md).  Each output tile is still
    # one streamer's whole multiply, so the arithmetic is unchanged.
    inter = [b * fl.R + i for i in range(fl.R) for b in range(fl.BANKS)] + [fl.S + h for h in range(helpers)]
    for n in range(PROJ_TILES):
        plan[inter[n % len(inter)]].append((7, layout.Unit("prj", 0, n, 0, fl.ACT["ACT_H"] // 64, kt=80), [("PRJ", n)], 0))
    return plan


def tail_plan():
    """``layer.fixed_plan(2)`` with its second pair moved behind the step: phases 0, 1 the first pair, 2 RTR, 3 SHG, 4 the shared
    down, 5 and 6 the tail read's GRD and GRU; each streamer's units in the order it consumes them."""

    order = {0: 0, 1: 1, 2: 5, 3: 6, 4: 2, 5: 3, 6: 4}
    return [sorted(((order[q], u, offs, par) for q, u, offs, par in units), key=lambda e: e[0]) for units in fl.fixed_plan(2)]


class LeadWeights(fl.Weights):
    """A lead launch's weights (``lead_plan``, persistent/lead.py): the layer's own attention pair in the tail's place (pair 1;
    pair 0 repeats it and is not streamed, so that the gamma pages and the plan's names are a tail launch's) and the layer's
    fused GDN projection."""

    def __init__(self, layer: int):
        super().__init__(layer, 2)
        self.gr = [self.gr[0], self.gr[0]]
        self.lead_layer = layer

    def fixed(self, chip: int) -> dict:
        return {**super().fixed(chip), ("prj", 0): gdn_projection(self.lead_layer, chip)}


def lead_plan(helpers: int = 0):
    """``proj_plan`` without the step's own phases: the tail read's GRD and GRU (phases 5 and 6) and the projection (7), each
    streamer's units in the order it consumes them (a lead launch's compute skips the experts and the shared down)."""

    return [[e for e in units if e[0] >= 5] for units in proj_plan(helpers)]


UNIFORM_COUNTS = 7  # with uniform: the compute's phase counts are always phases 0-3, the tail's 5 and 6, and 7 (the projection's)


def core_lists(plan, j: int, tail: bool, proj: bool, pre: bool, region: dict, lead: bool = False, early_gu: bool = False) -> tuple[list, list, list]:
    """Streamer ``j``'s units by phase (0-3, then 5 and 6 with the tail, then 7 with the projection), its output projection's
    units (``pre``), and its writer's outputs ((offset, word) pairs), as ``OneShot.pieces`` passes them.  ``lead``: a lead
    launch's (``lead_plan``): no experts and no shared down, so none of their outputs.  A helper core (``j >= S``) has none
    of them in any launch."""

    lead = lead or j >= fl.S
    n, kc = divmod(j, 4)
    units = [[u for q, u, _, _ in plan[j] if q == p] for p in (0, 1, 2, 3) + ((5, 6) if tail else ()) + ((7,) if proj else ())]
    first = [u for q, u, _, _ in plan[j] if q == -1]  # the output projection's: counted last, consumed first

    def phase_outs(p, done):
        ph = [(region[r_] + o_, par) for q, _, offs, par in plan[j] if q == p for r_, o_ in offs]
        return [(o_, par | (done if i == len(ph) - 1 else 0)) for i, (o_, par) in enumerate(ph)]

    outs = (phase_outs(-1, 7) if pre else []) + phase_outs(0, 1) + phase_outs(1, 2) + phase_outs(2, 3)
    if not lead:  # the shared gate's output, the experts' gate|up and the summed down (the shared expert's too)
        outs += [(region["GU"] + fl.gu_offset(kc, n, 10), 0)]
        # The first slab has 1024 values, spanning 6 full experts and 64
        # values of the seventh. Phase 3 is free after the router ID GO.
        outs += [(region["GU"] + fl.gu_offset(kc, n, e), 4 if e == fl.N_SEL - 1 else 3 if early_gu and e == 6 else 0)
                 for e in range(fl.N_SEL)]
        x4 = 4 * fl.SIZES["X4_STRIDE"]
        outs += [(region["X4"] + 2 * j * 128, x4), (region["X4"] + (2 * j + 1) * 128, x4 | 5)]
    if tail:
        outs += phase_outs(5, 1) + phase_outs(6, 2)
    if proj:  # the projection's tiles go to today's tensor, a page each; the last one raises counter 5
        pages = [n_ for q, _, offs, _ in plan[j] if q == 7 for _, n_ in offs]
        if proj == 2:
            from models.demos.blackhole.qwen38_flash_next.persistent import qstep
            for i, n_ in enumerate(pages):
                first_off, second = qstep.row_places(n_, 0, 0)
                if 4 <= n_ < 8:
                    first_off = qstep.QH["XIN"] + (n_ - 4) * 128
                    second = qstep.QH["XIN"] + 512 + (5 - n_) * 128 if n_ < 6 else 0
                assert not second & 15
                outs.append((first_off, 0x40000000 | second | (6 if i == len(pages) - 1 else 0)))
        else:
            outs += [(n_, 0x80000000 | (6 if i == len(pages) - 1 else 0)) for i, n_ in enumerate(pages)]
    return units, first, outs


def uniform_counts(units, tail: bool, proj: bool) -> list[int]:
    """The phase counts in the uniform layout: phases 0-3, 5, 6 and 7, 0 for a phase the launch lacks."""

    k = [len(u) for u in units]
    return k[:4] + (k[4:6] if tail else [0, 0]) + ([k[6]] if proj else [0])


def uniform_caps(plans: dict, streamers: int, every: bool = False) -> dict:
    """``OneShot.uniform_caps`` for the kinds of ``plans`` (kind -> plan)."""

    region = dict.fromkeys(("X120", "X121", "X3", "X4", "Z", "GU", "OUTP"), 0)  # lengths only: the offsets do not matter
    caps = {}
    for kind, plan in plans.items():
        tail, proj, pre = kind
        if not pre and not every:
            continue
        for j in range(max(streamers, len(plan))):
            units, first, outs = core_lists(plan, j, tail, proj, pre, region)
            compute = 3 + UNIFORM_COUNTS + 1 + int(every) + len(first) + sum(len(u) for u in units)
            writer = 5 + 2 * len(outs) + 1
            old = caps.get(j, (0, 0))
            caps[j] = (max(old[0], compute), max(old[1], writer))
    if not caps:
        raise RuntimeError("uniform: no kind of the launch is loaded")
    return caps


# ---- the start write of the activation row's last 128 bytes
ACT_START = (fl.ACT["ACT_IDS"], fl.ACT_BYTES)  # the activation row's ids slot and GO slot, 64 bytes each


def rect_cores(geo) -> list:
    """The logical cores the route's multicast rectangles (``geo.rects``, NoC-0 corners) cover: the activation row's and GO's
    destinations."""

    return [c for c, (x, y) in sorted(geo.noc.items()) if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1, *_ in geo.rects)]


def act_start(geo, act: int) -> list:
    """The start write of the one-row activation row's last 128 bytes, its ids slot and its GO slot, on every core of the route's
    rectangles of every chip: (chip, NoC x y, address, zeros).  The route multicasts the activation row and GO, a phase counter,
    to every core of its rectangles, and the streamers' and the helpers' readers and compute wait on GO with a signed comparison
    (route_streamer.hpp), so a GO word that holds bytes another program left lets a core take the row before the route has
    written it.  The activation tensor is uploaded (from zeros) on the streamers alone, and on every other core its range holds
    what the last program left there; so the install writes it.  Every launch ends with GO zero on every core again."""

    lo, hi = ACT_START
    data = bytes(hi - lo)
    return [(int(d), tuple(geo.noc[c]), act + lo, data) for d in geo.device_ids for c in rect_cores(geo)]


def act_start_missing(writes, geo, act: int) -> list:
    """What of ``act_start``'s bytes the host writes ``writes`` (chip, NoC x y, address, bytes) leave unwritten or not zero, a
    line a core; empty when every core of the rectangles of every chip has the 128 bytes zero."""

    lo, hi = ACT_START
    got = {}
    for d, noc, addr, data in writes:
        img = got.setdefault((int(d), tuple(noc)), np.full(hi - lo, -1, np.int16))
        a, b = max(addr, act + lo), min(addr + len(data), act + hi)
        if a < b:
            img[a - act - lo : b - act - lo] = np.frombuffer(bytes(data), np.uint8)[a - addr : b - addr]
    out = []
    for d in geo.device_ids:
        for c in rect_cores(geo):
            img = got.get((int(d), tuple(geo.noc[c])))
            if img is None or (img != 0).any():
                out.append(f"chip {d} core {c}: " + ("nothing written" if img is None else
                                                     f"{int((img < 0).sum())} bytes unwritten, {int((img > 0).sum())} not zero"))
    return out


class OneShot:
    def __init__(self, mesh, layers: list[int], opts: dict | None = None, tail=(), proj=(), out=(), defer: bool = False,
                 hub_reserve: int = 0, hub_spare: int = 0):
        """``tail``: the layers whose launch also runs the next layer's attention GR read (it needs that layer's weights).
        ``proj`` (a subset of ``tail``): the layers whose launch also runs the next layer's fused GDN projection.
        ``out``: the GDN layers whose launch starts with their own output projection, on today's gated tensor.
        ``defer``: allocate the L1 tensors only; ``load()`` puts the weights on the mesh later (the whole model checks that
        today's programs still fit beside this harness's L1 before spending ten minutes on the weights).
        ``hub_reserve``: bytes of L1 held above the hub's region while it is allocated, freed right after.  L1 tensors are
        allocated in lockstep, top-down, in the highest free block that fits, so the launches' smaller L1 tensors allocated later
        fill the reserve and the hub's region is the lowest of them (serving/prefill.py frees it alone around a prefill chunk).
        ``hub_spare``: bytes allocated before the reserve, so above every launch tensor, and kept as ``spare_t`` for the caller to
        free once the launches' L1 is all allocated: a hole bounded on both sides, where later small L1 allocations land first."""

        self.mesh = mesh
        self.opts = {"f_depth": 1, "w_depth": 3, "f_depth_w": 1, "fidelity": "HiFi4", "fixed": "bf16", "w_fidelity": "HiFi4", **(opts or {})}
        # w_fidelity: the expert weights' (bfp4) matmuls.  HiFi3 gives HiFi4's bits for bfp4 weights (NOTES 27); nothing else does.
        if self.opts["w_fidelity"] not in ("HiFi4", "HiFi3"):
            raise ValueError("the experts' fidelity is HiFi4 or HiFi3 (the only one with HiFi4's bits for bfp4 weights)")
        # the fixed weights' format on the streamers: BF16 as built, or BF8 (today's default for the dense attention weights)
        self.f_dtype, self.f_tile = {"bf16": (ttnn.bfloat16, 2048), "bf8": (ttnn.bfloat8_b, 1088)}[self.opts["fixed"]]
        self.geo = bench.geometry(mesh, fl.R)
        self.plans, self.t, self.infos = {}, {}, {}  # plans and strips by kind: (tail read, projection, output projection)
        self.out_layers = set(out)
        self.held = set()  # ids of tensors today's GDN must not free (keep_tensors)
        self.todays_out = None  # read_checks: today's output projection of the gated tensor the next launch takes
        self.proj = self.full_hidden = None  # today's projection tensor ([1,1,1,4160] BF16 in L1) and gathered input, kept
        self._load = (list(layers), set(tail), set(proj))
        self.load_s = 0.0
        if not defer:
            self.load()
        self.spare_t = fl.sharded_l1(mesh, [self.geo.ctrl], hub_spare) if hub_spare else None
        reserve = fl.sharded_l1(mesh, [self.geo.ctrl], hub_reserve) if hub_reserve else None
        self.hub_t = fl.sharded_l1(mesh, [self.geo.ctrl], HUB_BYTES)
        if reserve is not None:
            ttnn.deallocate(reserve)
        self.act_t = fl.sharded_l1(mesh, self.geo.streamers, fl.ACT_BYTES)
        self.sems = [ttnn.create_global_semaphore(mesh, bench.crs([self.geo.ctrl]), 0) for _ in range(2)]
        self.hub, self.act = self.hub_t.buffer_address(), self.act_t.buffer_address()
        self.residual = upload_sharded(mesh, torch.zeros((1, 4, 1, 2560)))  # the one residual tensor every launch rewrites
        self.protect = set()  # ids of tensors a held launch still reads (gdn_route's pairs): the route hook leaves them
        self.block = upload_sharded(mesh, torch.zeros((1, 1, 1, 2560)))  # the attention input a tail read writes
        self.check = False
        self.read_checks = None  # a list: compare every tail read with today's read (untraced runs only)
        self.launches = 0
        self._uniform_caps = None
        self.lead_t, self.lead_plan, self.lead_info = {}, None, None  # load_lead
        self.helpers = []  # set_helpers: idle cores that take a share of the two projections' units
        # True: a one-step launch with a tail step leaves the residual's DRAM copy alone (the hub's argument 0); the next launch
        # reads the hubs' L1 copy, and only the host (observing), the PLE after layer 0 and the mixer after layer 47 read DRAM
        self.skip_rout = False  # uniform_caps(): streamer j -> (compute, writer) runtime args, the longest of the GDN kinds
        # True: the hub multicasts to one rectangle, the bounding rectangle of geo.rects' column runs (hub_rects, bench.one_rect:
        # the same cores, as the columns between the runs hold no Tensix core).  The hub reads the rectangles' count and the
        # arguments after them at run time, so only its runtime arguments change and every binary stays the same.
        self.one_rect = False
        if not bench.MOCK:
            self.init_hub_constants()
            for d, noc, address, data in act_start(self.geo, self.act):  # the activation row's ids and GO slots, every core
                ttnn.cluster.write_to_core(d, *noc, address, data)

    def init_hub_constants(self):
        """Initialize CTRL after its zero-filled L1 buffer is allocated or recreated."""
        ones = np.zeros((4, 16, 16), np.float32)
        ones[:, 0] = 1.0
        mask = np.zeros(1024, np.float32)
        mask[:640] = 1.0
        bf = lambda v: torch.from_numpy(np.ascontiguousarray(v)).bfloat16().view(torch.int16).numpy().tobytes()
        for d in self.geo.device_ids:
            self.poke(d, HUB["ONES_OFF"], bf(ones))
            self.poke(d, HUB["MASK_OFF"], mask.tobytes())

    def set_helpers(self, cores):
        """Before ``load``: ``cores`` (idle in every launch: no streamer, hub or head core) become helper cores.  A helper runs
        the streamers' kernel with units of the two projections alone (``launch_plan``), in layer_route's layout only."""

        if self.t or self.plans:
            raise RuntimeError("the helper cores are set before the weights are loaded (the strips hold their units)")
        cores = [tuple(int(v) for v in c) for c in cores]
        taken = {tuple(self.geo.ctrl), *(tuple(c) for c in self.geo.streamers)}
        if len(set(cores)) != len(cores) or taken & set(cores):
            raise ValueError("helper cores are distinct and are neither the hub nor streamers")
        self.helpers = cores
        self._uniform_caps = None

    def load(self):
        """The layers' weights onto the mesh (DRAM)."""

        mesh = self.mesh
        layers, tail, proj = self._load
        t0 = time.time()
        # A debugging aid, never for serving: PERSIST_DEBUG_EXPERT_LAYERS=N converts only the first N layers' experts (the
        # load's eleven seconds a layer) and hands every later layer one of those tensors, so a start reaches the warm passes in
        # about a minute with every allocation and program as served; the answers are wrong.
        share = int(os.environ.get("PERSIST_DEBUG_EXPERT_LAYERS", "0") or 0)
        loaded = []
        from models.demos.blackhole.qwen38_flash_next.persistent import weight_cache as wc

        # PERSIST_WEIGHT_CACHE=DIR (weight_cache.py): the experts and the BF8 fixed banks come from DIR when converted once
        # before; unset, weight_cache.experts and weight_cache.Fixed are this loop's own conversions and uploads, in this order
        for i, layer in enumerate(layers):
            has_tail = layer in tail
            kind = (has_tail, 2 if layer in getattr(self, "front_layers", ()) else layer in proj, layer in self.out_layers)
            if kind not in self.plans:
                self.plans[kind] = launch_plan(*kind, helpers=len(self.helpers))
            w = LaunchWeights(layer, *kind)
            if not share and i + 1 < len(layers):  # the next layer's expert entry into the page cache while this one loads
                nxt = wc.expert_entry(layers[i + 1], LaunchWeights)
                if nxt is not None:
                    wc.prefetch(nxt)
            fixed = wc.Fixed(mesh, w, self.plans[kind], core_banks(len(self.helpers)), self.f_dtype, layer=layer, kind=kind, helpers=len(self.helpers))
            self.infos[kind], T = fixed.info, fixed.T
            gam = np.stack([np.concatenate([fl.slab(g) for g in w.gamma(c)], 1) for c in range(fl.RING)])[:, None]
            if share and len(loaded) >= share:
                banks = loaded[len(self.t) % share]
            else:
                banks = wc.experts(mesh, w, layer)
                loaded.append(banks)
            self.t[layer] = {
                "f": fixed.upload(mesh),
                "gamma": fl.per_chip(mesh, torch.from_numpy(gam.copy()), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG),
                "w": banks,
                "tail": has_tail, "kind": kind}
            print(f"one-shot weights, layer {layer}: on the mesh at {time.time() - t0:.0f} s", flush=True)
        self.load_s = time.time() - t0
        if wc.directory() is not None:
            print(wc.summary(), flush=True)

    def load_extra(self, layer: int, kind=(False, False, False)):
        """One more layer's weights after ``load`` (the MTP layer, ``layer.MTP_LAYER``): its strip in the plan of ``kind`` (a QSA layer
        without a tail, layer 47's, by default), its gamma pages and its experts, as ``load`` puts a layer's."""

        from models.demos.blackhole.qwen38_flash_next.persistent import weight_cache as wc

        if kind not in self.plans:
            raise RuntimeError(f"no launch plan of kind {kind} (the layers' load makes it)")
        w = LaunchWeights(layer, *kind)
        fixed = wc.Fixed(self.mesh, w, self.plans[kind], core_banks(len(self.helpers)), self.f_dtype, layer=layer, kind=kind, helpers=len(self.helpers))
        gam = np.stack([np.concatenate([fl.slab(g) for g in w.gamma(c)], 1) for c in range(fl.RING)])[:, None]
        self.t[layer] = {"f": fixed.upload(self.mesh),
                         "gamma": fl.per_chip(self.mesh, torch.from_numpy(gam.copy()), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG),
                         "w": wc.experts(self.mesh, w, layer), "tail": kind[0], "kind": kind}

    def load_lead(self, layers):
        """The lead launches' weights (persistent/lead.py), after ``load``: each layer's attention pair and fused GDN projection
        in a fixed-weight strip of ``lead_plan``, its gamma pages, and the layer's own expert tensor (the reader takes its address;
        a lead launch streams no experts)."""

        if self.proj is None:
            raise RuntimeError("a lead launch writes the projection tensor (OneShot.proj)")
        mesh, t0 = self.mesh, time.time()
        if self.lead_plan is None:
            self.lead_plan = lead_plan(len(self.helpers))
        for layer in layers:
            w = LeadWeights(layer)
            fixed, self.lead_info, T = fl.fixed_banks(w, self.lead_plan, core_banks(len(self.helpers)))
            gam = np.stack([np.concatenate([fl.slab(g) for g in w.gamma(c)], 1) for c in range(fl.RING)])[:, None]
            self.lead_t[layer] = {
                "f": fl.per_chip(mesh, torch.from_numpy(fixed), self.f_dtype, fl.bank_config(T)),
                "gamma": fl.per_chip(mesh, torch.from_numpy(gam.copy()), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG),
                "w": self.t[layer]["w"], "tail": True, "kind": "lead"}
            print(f"one-shot lead weights, layer {layer}: on the mesh at {time.time() - t0:.0f} s", flush=True)

    # ---- the program
    def hub_rects(self) -> list:
        """The hub's multicast rectangles (NoC-0 corners, cores, loopback flag): ``geo.rects``, one a run of columns, or with
        ``one_rect`` their bounding rectangle alone."""

        return [bench.one_rect(self.geo.rects)] if self.one_rect else list(self.geo.rects)

    def pieces(self, layer: int, attn, inj, rin, rout, *, ids=None, force_ring: bool = False, input_sem: int | None = None, input_count: int = 1,
               then=(), attn_in_l1: bool = False, uniform: bool = False, lead: bool = False, early_gu: bool = False):
        """The route launch's parts, before the fabric connections and the program: what ``program`` assembles into the route
        launch, and the fused attention_route launch (b1/fused_ops/attention_route) assembles with a QSA layer's attention.

        ``ids``: the streamers' buffer indices, {"F", "W", "ACT", "OUT"} (default the route launch's own).  ``force_ring``: the
        wrapping fixed-weight ring whatever the launch carries (a ring shared with a block before the route's).  ``input_sem``:
        the hub waits for this semaphore to reach ``input_count`` before it reads the attention output (cores elsewhere in the same
        launch write it: the QSA hub once, or each GDN head core once).  ``then``: (layer, attention output) of the layers that
        follow in the same launch, one step each (the hubs' RUN_STEPS mode): every layer of the launch is a GDN layer followed by a GDN
        layer (the same plan), and the later ones take their residual and injection from the hubs' L1 and write ``self.residual``.
        -> a namespace: ``ranks`` (per rank: the streamers' runtime args per RISC, the hub's runtime args before the fabric's,
        the hub's compute kernel) and what the ranks share (buffers, semaphores, CT args, defines).  ``attn_in_l1``: the first
        step's attention output (a GDN layer's gated tensor) is written into the hub's X3 slot by the cores that make it (gdn_route's
        out_hub), so the hub's argument for its address is 0 and the hub does not read it.  ``uniform``: a GDN launch (one step)
        whose streamer kernels and arguments have one shape for every GDN kind (``uniform_caps``): the compute's counts are
        always UNIFORM_COUNTS phases and the output projection's, the writer always has the projection row's tensor, and each
        core's arguments are padded to the longest any GDN kind gives it, so that every GDN layer's launch is one program.
        ``uniform="all"``: the same for every layer kind (b1/fused_ops/layer_route, RouteStreamer's rt_variant): a QSA layer's
        launch too, the compute's output projection count always present and followed by a word that says whether the launch
        has one, the reader's ids phase and reads hold as two words after its addresses, and seven route semaphores.  ``lead``:
        a lead launch (persistent/lead.py, ``load_lead``'s weights): the tail and the projection alone, on the residual ``rin``;
        the hub's LEAD_TAIL step, the compute's lead bit, an ids phase of 0 (no expert stream) and no reads hold."""

        ids = {"F": fl.F_CB, "W": fl.W_CB, "ACT": fl.ACT_CB, "OUT": fl.OUT_CB, **(ids or {})}
        geo, o = self.geo, self.opts
        if lead:
            if uniform != "all" or then or input_sem is not None or attn_in_l1 or inj is not None or rout is not None or rin is None:
                raise ValueError("a lead launch is one step in layer_route's layout (uniform='all') on a residual in DRAM, with no input, "
                                 "injection or residual write")
            t, tail, kind, proj, pre = self.lead_t[layer], True, "lead", True, False
            plan, info = self.lead_plan, self.lead_info
        else:
            t = self.t[layer]
            tail, kind = t["tail"], t["kind"]
            _, proj, pre = kind
            plan, info = self.plans[kind], self.infos[kind]
        ring = bool(proj or pre or force_ring)  # a strip longer than the ring: the ring wraps, the streamers take ten tiles at a time
        if proj and self.proj is None:
            raise RuntimeError("a launch with the GDN projection needs the projection tensor (OneShot.proj)")
        if ring and any(u.kt % 10 for p in plan for _, u, _, _ in p if u.kt != 5):
            raise RuntimeError("with a wrapping ring every unit is a whole number of ten-tile chunks")
        later = [self.t[l] for l, _ in then]
        steps = 1 + len(later)
        if uniform not in (False, True, "all"):
            raise ValueError(f"uniform is False, True (the GDN kinds) or 'all' (every kind), got {uniform!r}")
        every = uniform == "all"
        # Multi-row launches share this builder but have their own expert
        # union and counters. Only the single-row layer union opts in.
        if early_gu and not every:
            raise ValueError("early gate/up needs the single-row layer union")
        if self.helpers and not every:
            raise RuntimeError("helper cores run in layer_route's layout only (uniform='all'): their kernel takes the lead bit and the holds from runtime words")
        if uniform and (later or (not pre and not every) or self.proj is None):
            raise RuntimeError("uniform: a one-step launch (with True, a GDN layer's) with the projection tensor allocated")
        caps = self.uniform_caps(every) if uniform else None
        if later and not (tail and proj and pre and all(t2["tail"] and t2["kind"] == kind for t2 in later)):
            raise RuntimeError("a launch runs several layers only if each is a GDN layer followed by a GDN layer (one plan, the hubs' RUN_STEPS mode)")
        if later and any(fp.accessor_args(a2) != fp.accessor_args(attn) for _, a2 in then):
            raise RuntimeError("the layers of one launch read their attention outputs through one tensor accessor")
        stride = 2 * 1 + 5 + int(pre) + 3 if later else 0  # GO values a step: the step's own, the output projection's, the tail's three
        merge = o.get("merge", True)
        cores, banks = [*geo.streamers, *self.helpers], core_banks(len(self.helpers))  # the plan's order: the streamers, then the helpers
        st, hub = (merged if merge else bench.crs)(cores), bench.crs([geo.ctrl])
        full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(geo.grid[0] - 1, geo.grid[1] - 1))])
        sems = [fp.semaphore_descriptor(i, full) for i in range(7 if pre or every else 6 if proj else 5)]
        fmt = {"f": (ttnn.float32, 4096), "b": (ttnn.bfloat16, 2048)}
        hub_cbs = [fp.cb_descriptor(i, *fmt[f], n, hub) for i, f, n in fl.HUB_CBS.values()]
        f_cbs = []
        if merge:
            # One fixed-weight ring size for every streamer.  A buffer's configuration is written per core range, so two
            # sizes of one buffer index inside a merged row gave the 21 cores with an extra unit the smaller ring: their
            # last unit (the shared down) then read tiles that had wrapped (found 2026-12-18 on layers 0, 2 and 6).  A
            # launch runs one step from the ring's start, so a ring longer than the step's share never wraps.
            f_cbs.append(fp.cb_descriptor(ids["F"], self.f_dtype, self.f_tile, F_RING[o["fixed"]] if ring else max(n for _, n in info), st))
        for total in () if merge else sorted({n for _, n in info}):
            group = bench.crs([c for c, (_, n) in zip(geo.streamers, info) if n == total])
            f_cbs.append(fp.cb_descriptor(ids["F"], self.f_dtype, self.f_tile, total, group))
        stream_cbs = [fp.cb_descriptor(ids["W"], ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, fl.N_SEL * fl.SHARE, st),
                      fl.tiny_cb(ids["ACT"], ttnn.bfloat16, 64, 4, st), fl.tiny_cb(ids["OUT"], ttnn.float32, 128, 8, st)]
        payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
        names = {**HUB, **fl.ACT, **fl.SIZES, "MAX_PAYLOAD": payload, "PAIRS": 1, "LAYERS": steps, "STAMP_WORDS": fl.STAMP_WORDS, "GAMMA_ADDRS": "0",
                 "ONESHOT": 1, **{k: v[0] for k, v in fl.HUB_CBS.items()}, **({"RUN_STEPS": 1} if later else {})}
        defines = [(k, str(v)) for k, v in names.items()] + ([("CHECK_STEPS", "1")] if self.check else []) + ([("TAIL_READ", "1")] if tail else []) + ([("GDN_PROJ", "1")] if proj else []) + ([("GDN_OUT", "1")] if pre else []) + ([("LEAD_TAIL", "1")] if lead else [])
        stream_defines = ([("F_RING", str(F_RING[o["fixed"]]))] if ring else [])
        if ring and not merge:
            raise RuntimeError("the wrapping ring is built for merged core ranges only")
        raising = lambda phase: len({j for j in range(len(plan)) for (q, *_r) in plan[j] if q == phase})
        # a lead launch's DONE 0 and 1 are its tail's (no step of its own), and it raises no DONE 2 to 4
        counts = [raising(5), raising(6), 0, 0, 0] if lead else [raising(0), raising(1), raising(2), fl.S, fl.S]
        if tail and not lead and (raising(5), raising(6)) != (counts[0], counts[1]):
            raise RuntimeError("the tail read shares the pair's DONE counters, so the same number of cores must raise them")
        a = {k: v // 64 for k, v in fl.ACT.items()}
        experts = 1 if bench.MOCK else fl.EXPERTS
        lines = gr_fold.line(self.mesh)
        ranks = []
        for rank, (coordinate, node) in enumerate(lines.ranks()):
            region = {"X120": HUB["X12_OFF"] + rank * fl.SIZES["X12_STRIDE"], "X121": HUB["X12_OFF"] + (8 + rank) * fl.SIZES["X12_STRIDE"],
                      "X3": HUB["X3_OFF"] + rank * fl.SIZES["X3_STRIDE"],
                      "X4": HUB["X4_OFF"] + rank * fl.SIZES["X4_STRIDE"], "Z": HUB["Z_OFF"], "GU": HUB["GU_OFF"], "OUTP": HUB["OUTP_OFF"]}
            reader_rt, compute_rt, writer_rt = [], [], []
            for j, core in enumerate(cores):
                c = ttnn.CoreCoord(*core)
                off, total = info[j]
                n, kc = divmod(j, 4)
                helper = j >= fl.S  # no experts (ids phase 0, the lead bit); its strip is the two projections' units alone
                addrs = [a_ for t_ in [t, *later] for a_ in (t_["f"].buffer_address() + off * self.f_tile,
                                                             t_["w"].buffer_address() + (0 if helper else j % fl.R) * experts * fl.SHARE * bfp.BFP4_TILE_BYTES)]
                # with "all": the ids phase and the hold word after the addresses (RouteStreamer rt_variant).  The hold: a GDN
                # launch's reads hold (bit 0); a helper in a QSA layer's launch waits for the route's first GO (bit 1), so the
                # attention has DRAM to itself as it has from the streamers
                words = [0, 0] if lead else [0, 1 if pre else 2] if helper else [5 + int(pre), int(bool(pre))]
                reader_rt.append((c, [steps, banks[j], steps, total, self.act + fl.ACT["ACT_IDS"], *addrs, *(words if every else [])]))
                units, first, outs = core_lists(plan, j, tail, proj, pre, region, lead=lead,
                                                early_gu=early_gu)
                # (not ``counts``: that name is the hub's DONE counts, read below for every rank's hub args)
                unit_counts = uniform_counts(units, tail, proj) if uniform else [len(u) for u in units]
                compute = [steps, self.act, a["ACT_H"] + 20 * kc, *unit_counts, *([len(first)] if pre or every else []), *([int(bool(pre)) | (2 if lead or helper else 0)] if every else []),
                           *[u.word for u in first], *[u.word for us in units for u in us]]
                writer = [steps, *geo.ctrl_noc, self.hub, len(outs), *[v for e in outs for v in e],
                          *([self.proj.buffer_address()] if proj or uniform else [])]
                if uniform and (len(compute) > caps[j][0] or len(writer) > caps[j][1]):
                    raise RuntimeError(f"streamer {j}: {len(compute)} compute and {len(writer)} writer args, more than the uniform layout's {caps[j]}")
                if uniform:  # every GDN kind's arguments for this core, padded to the longest
                    compute += [0] * (caps[j][0] - len(compute))
                    writer += [0] * (caps[j][1] - len(writer))
                compute_rt.append((c, compute))
                writer_rt.append((c, writer))
            hub_compute = fp.compute_kernel(f"{fl.KDIR}/fl_hub_compute.cpp", hub, [], [(ttnn.CoreCoord(*geo.ctrl), [steps, self.hub, rank, int(tail)])], defines,
                                            fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True,
                                            unpack_to_dest_fp32=[fl.HUB_CBS[k][0] for k in fl.UNPACK_TO_DEST])
            hub_rects = self.hub_rects()
            rects = []
            for x0, y0, x1, y1, dests, loop in hub_rects:
                rects += [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]
            def oneshot_args(t_, attn_, inj_, rin_, rout_):  # a step's block of the hub's ONESHOT args
                return [t_["gamma"].buffer_address(), attn_.buffer_address(), 0 if inj_ is None else inj_.buffer_address(), 0 if rin_ is None else rin_.buffer_address(),
                        0 if rout_ is None else rout_.buffer_address(), *([self.block.buffer_address()] if tail else []), *([1, raising(7)] if proj else []), *([raising(-1)] if pre else [])]

            rt = [steps, rank, self.hub, self.act, *[int(ttnn.get_global_semaphore_address(s)) for s in self.sems], 0, *counts, len(hub_rects), *rects,
                  *oneshot_args(t, attn, inj, rin, None if self.rout_skipped(layer, steps) else rout), *[v for t2, (_, a2) in zip(later, then) for v in oneshot_args(t2, a2, None, None, self.residual)]]
            if attn_in_l1:
                assert rt[12] == len(hub_rects), "fl_hub_dm.cpp reads the rectangles' count at arg 12"
                if not pre or later:
                    raise ValueError("only a one-step GDN launch's gated tensor can be written into the hub's slot")
                rt[13 + 6 * len(hub_rects) + 1] = 0  # fl_hub_dm.cpp xa + 1: the gated tensor's address; 0, already in the slot
            ranks.append(types.SimpleNamespace(coordinate=coordinate, node=node, reader=reader_rt, compute=compute_rt, writer=writer_rt, hub_compute=hub_compute, hub_rt=rt))
        return types.SimpleNamespace(
            ranks=ranks, lines=lines, st=st, hub=hub, hub_core=ttnn.CoreCoord(*geo.ctrl), hub_noc=tuple(geo.ctrl_noc), sems=sems, hub_cbs=hub_cbs,
            f_cbs=f_cbs, stream_cbs=stream_cbs, ring=F_RING[o["fixed"]] if ring else 0, f_dtype=self.f_dtype, f_tile=self.f_tile,
            # the helper cores' own ring (layer_route takes the streamers' from the attention's parts, which name the streamers alone)
            helper_f_cbs=[fp.cb_descriptor(ids["F"], self.f_dtype, self.f_tile, F_RING[o["fixed"]], merged(self.helpers))] if self.helpers else [],
            helpers=len(self.helpers),
            reader_ct=[ids["F"], ids["W"], fl.ACT["ACT_GO"] - fl.ACT["ACT_IDS"], 10, o["f_depth"], o["w_depth"], o["f_depth_w"], stride or 7, 5 + int(pre)],
            compute_ct=[ids["F"], ids["W"], ids["ACT"], ids["OUT"], fl.ACT["ACT_GO"], a["ACT_HP"], 1],
            compute_defines=([("TAIL", "3" if proj else "2")] if tail else []) + ([("PRE", "1")] if pre else []) + stream_defines
            + ([("W_FIDELITY", "3")] if o["w_fidelity"] == "HiFi3" else []),
            w_fidelity=3 if o["w_fidelity"] == "HiFi3" else 0,
            writer_ct=[ids["OUT"], 0, *(fp.accessor_args(self.proj) if proj or uniform else [])], writer_defines=[("TENSOR_OUT", "1")] if proj else [],
            stream_defines=stream_defines, fidelity=getattr(ttnn.MathFidelity, o["fidelity"]),
            hub_ct=fp.accessor_args(t["gamma"]) + (fp.accessor_args(attn) if pre else []),
            hub_defines=defines + ([("INPUT_SEM", str(input_sem)), ("INPUT_COUNT", str(input_count))] if input_sem is not None else []),
            hub_source=f"{fl.KDIR}/fl_hub_dm.cpp", input_sem=input_sem, input_count=input_count,
            tail=int(bool(tail)), proj=int(bool(proj)), pre=int(bool(pre)), steps=steps, stride=stride, tensor_ack=int(bool(later)), uniform=uniform,
            tensors=[t["f"], t["gamma"], t["w"], self.hub_t, self.act_t] + [x for t2 in later for x in (t2["f"], t2["gamma"], t2["w"])])

    def rout_skipped(self, layer: int, steps: int = 1) -> bool:
        """True if ``layer``'s launch leaves the residual's DRAM copy alone (``skip_rout``, one step, a tail step)."""

        return bool(self.skip_rout and steps == 1 and self.t[layer]["tail"])

    def uniform_caps(self, every: bool = False) -> dict:
        """Streamer j -> (compute, writer): the most runtime args any GDN kind (a launch with its own output projection; with
        ``every``, any kind) gives that core's compute and writer in ``pieces``'s uniform layout.  The kinds are the loaded ones
        (``self.plans``)."""

        if self._uniform_caps is None:
            self._uniform_caps = {}
        if every not in self._uniform_caps:
            self._uniform_caps[every] = uniform_caps(self.plans, len(self.geo.streamers) + len(self.helpers), every)
        return self._uniform_caps[every]

    def program(self, layer: int, attn, inj, rin, rout):
        p = self.pieces(layer, attn, inj, rin, rout)
        out = ttnn.MeshProgramDescriptor()
        cbs = p.hub_cbs + p.f_cbs + p.stream_cbs
        for rank, rk in enumerate(p.ranks):
            coordinate, node, lines = rk.coordinate, rk.node, p.lines
            kernels = [
                fp.reader_kernel(f"{fl.KDIR}/fl_reader.cpp", p.st, p.reader_ct, rk.reader, defines=p.stream_defines),
                fp.compute_kernel(f"{fl.KDIR}/fl_compute.cpp", p.st, p.compute_ct, rk.compute, p.compute_defines, fidelity=p.fidelity, fp32_dest=True),
                fp.writer_kernel(f"{fl.KDIR}/fl_writer.cpp", p.st, p.writer_ct, rk.writer, defines=p.writer_defines),
                rk.hub_compute,
            ]

            def hub_dm(fwd, bwd):
                return [fp.reader_kernel(p.hub_source, p.hub, p.hub_ct, [(p.hub_core, rk.hub_rt + list(bwd))], defines=p.hub_defines),
                        fp.writer_kernel(p.hub_source, p.hub, p.hub_ct, [(p.hub_core, rk.hub_rt + list(fwd))], defines=p.hub_defines)]

            seed = fp.program_descriptor(kernels + hub_dm([], []), cbs=cbs, semaphores=p.sems)
            bwd = ttnn.setup_fabric_connection(node, lines.nodes[rank - 1], 0, seed, p.hub_core) if rank > 0 else []
            fwd = ttnn.setup_fabric_connection(node, lines.nodes[rank + 1], 0, seed, p.hub_core) if rank + 1 < fl.RING else []
            out[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
                kernels=kernels + hub_dm(fwd, bwd), semaphores=list(seed.semaphores), cbs=list(cbs))
        return out

    def launch(self, layer: int, attention_hidden, injection, rin=None):
        """One launch: the new residual is in ``self.residual`` (and in the hubs' L1) when the program is done."""

        t = self.t[layer]
        prog = self.program(layer, attention_hidden, injection, rin, self.residual)
        ttnn.generic_op([t["f"], t["gamma"], t["w"], self.hub_t, self.act_t, attention_hidden, self.residual if injection is None else injection,
                         self.residual if rin is None else rin, self.block, *([self.proj] if t["kind"][1] else []), self.residual], prog)
        self.launches += 1
        return self.residual

    # ---- the hook
    def install(self, layer, layer_index: int, keep=frozenset(), clone_out: bool = False):
        """Replace ``layer``'s ``_route_through_gr_and_moe`` by one launch.  -> the original method.  ``keep``: ids of tensors
        the route must not free (a trace's own inputs).  ``clone_out``: return a copy of the fixed residual tensor, for a
        caller that frees the residual it is given (layer 1's PLE, the final mixer)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.layer import _deallocate_unique

        original = layer._route_through_gr_and_moe
        one = self

        def route(attention_hidden, attention_gr_state, *, observe, return_routing, observe_moe):
            kept = attention_gr_state.residual is one.residual  # the hub wrote it: its copy in L1 is the same values
            one.launch(layer_index, attention_hidden, attention_gr_state.injection, None if kept else attention_gr_state.residual)
            if one.todays_out is not None:
                # read_checks: the launch's output projection against today's of the same gated tensor.  A checked build
                # leaves the sum of its four partial slabs (fp32) at the attention slab's place in each hub.
                ttnn.synchronize_device(one.mesh)
                mine = np.concatenate([one.peek(d, HUB["ATTN_OFF"], 2560, np.float32).astype(np.float64) for d in one.geo.device_ids])
                one.read_checks.append({"out": bench.compare(mine, one.todays_out)})
                one.todays_out = None
            used = (attention_hidden, *(() if attention_gr_state.injection is None else (attention_gr_state.injection,)),
                    *(() if kept else (attention_gr_state.residual,)))
            never = keep | {id(one.residual), id(one.block)} | one.protect
            _deallocate_unique(*(t for t in used if id(t) not in never))
            result = ttnn.clone(one.residual, memory_config=ttnn.DRAM_MEMORY_CONFIG) if clone_out else one.residual
            return result, types.SimpleNamespace(routing=None, hidden_sharded=None)

        layer._route_through_gr_and_moe = route
        return original

    def install_read(self, layer):
        """The layer AFTER a tail layer: its attention GR read is already done.  ``attention_gr.read`` hands back the block
        tensor the launch before wrote; the injection stayed in the hubs' L1.  -> the original read."""

        original = layer.attention_gr.read
        one = self

        def read(residual, checks=None):
            if one.read_checks is not None:  # untraced runs: today's read of the same residual, beside the tail read's
                block, state = original(residual)
                ttnn.synchronize_device(one.mesh)
                mine, todays = download_sharded(one.block), download_sharded(block)
                inj = ttnn.to_torch(ttnn.get_device_tensors(state.injection)[0]).float().reshape(-1)[:4].numpy()
                kept = one.peek(one.geo.device_ids[0], HUB["INJA_OFF"], 16)
                one.read_checks.append({"block": bench.compare(mine, todays), "injection_max_abs": float(np.abs(kept - inj).max()),
                                        "injection_max": float(np.abs(inj).max())})
                ttnn.deallocate(block)
                ttnn.deallocate(state.injection)
            return one.block, types.SimpleNamespace(residual=one.residual, injection=None)

        layer.attention_gr.read = read
        return original

    def make_projection_tensor(self, h, gdn):
        """Today's projection tensor, made by today's own ``_all_gather_hidden`` and ``_project`` on a zero input (so its
        placement, layout and zero padding are today's), kept for every launch to write row 0 of."""

        zeros = h.upload_sharded(torch.zeros((1, 1, 1, 2560)))
        self.full_hidden = gdn._all_gather_hidden(zeros)
        self.proj = gdn._project(self.full_hidden)
        ttnn.deallocate(zeros)
        if self.out_layers:
            # Today's output projection is not run either, so nothing reads the gathered input's placement: do not keep its
            # 20 KB of L1 on every core.  And today's projection tensor was allocated below its own temporaries, where it
            # stays after they are freed; today's attention GR read then does not fit in the whole model (L1 is allocated
            # in lockstep on every core).  So the kept tensor is a fresh one of the same shape, layout and topology.
            ttnn.deallocate(self.full_hidden)
            ttnn.deallocate(self.proj)
            self.full_hidden = None
            self.proj = ttnn.from_torch(torch.zeros((1, 1, 1, PROJ_WIDTH), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                        memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
            fp.stamp_topology(self.proj, self.block, shard_dim=3)
        return self.proj

    def install_project(self, gdn):
        """A GDN layer whose fused projection the launch before already wrote: its gather and its projection are not run,
        ``_project`` hands that tensor back.  With ``read_checks`` set, today's gather and projection of the same block input
        run first and are compared.  -> the two original methods."""

        originals = (gdn._all_gather_hidden, gdn._project)
        one = self

        def gather(hidden_sharded):
            if one.read_checks is not None:
                full = originals[0](hidden_sharded)
                todays = originals[1](full)
                ttnn.synchronize_device(one.mesh)
                flat = lambda t: np.concatenate([ttnn.to_torch(x).float().reshape(-1).numpy() for x in ttnn.get_device_tensors(t)])
                one.read_checks.append({"projection": bench.compare(flat(one.proj), flat(todays))})
                ttnn.deallocate(todays)
                if one.full_hidden is None:
                    return full  # today's output projection (run for the check) reads its placement and frees it
                ttnn.deallocate(full)
            return one.full_hidden  # None when the launch runs the output projection too: nothing reads it

        gdn._all_gather_hidden = gather
        gdn._project = lambda full_hidden: one.proj
        return originals

    def install_out(self, gdn):
        """A GDN layer whose launch runs the output projection: ``_out_project`` hands the gated tensor on as the layer's
        attention output (the route hook gives it to the launch and frees it).  With ``read_checks`` set, today's output
        projection of the same gated tensor runs first and is kept for the comparison.  -> the original method."""

        from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module

        original = gdn._out_project
        one = self

        def out_project(gated, full_hidden):
            if one.read_checks is not None:
                one.held.add(id(gated))
                try:
                    todays = original(gated, full_hidden)  # frees the gathered input unless it is the kept one
                finally:
                    one.held.discard(id(gated))
                ttnn.synchronize_device(one.mesh)
                one.todays_out = download_sharded(todays).astype(np.float64)
                ttnn.deallocate(todays)
            else:
                gdn_module._deallocate(full_hidden)
            return gated

        gdn._out_project = out_project
        return original

    def keep_tensors(self):
        """Today's layer frees its attention input after the attention; the tail read's block tensor (and the residual) must
        stay.  -> a function that undoes the patch."""

        from models.demos.blackhole.qwen38_flash_next.ttnn import layer as layer_module

        free, never = layer_module._deallocate_unique, {id(self.block), id(self.residual)}
        layer_module._deallocate_unique = lambda *ts: free(*(t for t in ts if id(t) not in never))
        step_module, real, gdn_module, gdn_free = None, None, None, None
        if self.proj is not None or self.out_layers:  # today's GDN frees the projection and the gathered input it is given
            from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module

            gdn_free, held = gdn_module._deallocate, self.held
            held.update({id(self.proj), *([id(self.full_hidden)] if self.full_hidden is not None else [])} if self.proj is not None else ())
            gdn_module._deallocate = lambda *ts: gdn_free(*(t for t in ts if id(t) not in held))
        if self.proj is not None:
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as step_module

            real, kept = step_module.ttnn, id(self.proj)

            class Keeping:
                def __getattr__(self, name):
                    return getattr(real, name)

                def deallocate(self, tensor, *args, **kwargs):
                    if id(tensor) != kept:
                        return real.deallocate(tensor, *args, **kwargs)

            step_module.ttnn = Keeping()

        def undo():
            layer_module._deallocate_unique = free
            if step_module is not None:
                step_module.ttnn = real
            if gdn_module is not None:
                gdn_module._deallocate = gdn_free

        return undo

    # ---- L1 access (untraced runs only)
    def poke(self, dev, off, data: bytes):
        for i in range(0, len(data), 4096):
            ttnn.cluster.write_to_core(dev, *self.geo.ctrl_noc, self.hub + off + i, data[i : i + 4096])

    def peek(self, dev, off, n, dtype=np.float32):
        raw = b"".join(ttnn.cluster.read_from_core(dev, *self.geo.ctrl_noc, self.hub + off + i, min(4096, n - i)) for i in range(0, n, 4096))
        if dtype == "bf16":
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float().numpy()
        return np.frombuffer(raw, dtype=dtype)

    def hub_view(self) -> dict:
        """After a launch (the device is synchronised first): the hubs' copy of the new residual, each chip's checksum word and
        expert ids, and the last launch's stamps."""

        ttnn.synchronize_device(self.mesh)
        devs = self.geo.device_ids
        residual = np.concatenate([self.peek(d, HUB["XIN_OFF"], 8192, "bf16").reshape(4, 1024)[:, :640] for d in devs], axis=1)
        names = fl.stamp_names(1)
        stamps = [self.peek(d, HUB["STAMP_OFF"], 4 * fl.STAMP_WORDS, np.uint32)[: len(names)].astype(np.int64) for d in devs]
        mhz = bench.wall_clock_mhz(devs[0], *self.geo.ctrl_noc)
        mid = np.concatenate([self.peek(d, HUB["XMID_OFF"], 8192, "bf16").reshape(4, 1024)[:, :640] for d in devs], axis=1)
        block = np.concatenate([self.peek(d, HUB["X3_OFF"] + c * fl.SIZES["X3_STRIDE"], 1280, "bf16") for c, d in enumerate(devs)])
        sem = [[struct.unpack("<I", ttnn.cluster.read_from_core(d, *self.geo.ctrl_noc, int(ttnn.get_global_semaphore_address(s)), 4))[0] for s in self.sems] for d in devs]
        attn = np.concatenate([self.peek(d, HUB["ATTN_OFF"], 1280, "bf16") for d in devs])
        inja = [self.peek(d, HUB["INJA_OFF"], 16, np.float32).tolist() for d in devs]
        return {"residual": residual.reshape(-1), "mid": mid.reshape(-1), "block": block, "sems_after": sem, "attn": attn, "inja": inja,
                "sums": [int(self.peek(d, HUB["SUMS_OFF"], 4, np.uint32)[0]) for d in devs],
                "ids": [self.peek(d, HUB["KEPT_OFF"], 40, np.uint32).tolist() for d in devs],
                "step_us": [float((s[-1] - s[0]) % (1 << 32)) / mhz for s in stamps],
                "segments": dict(zip(names[1:], [round(float(v), 2) for v in (np.diff(stamps[0]) % (1 << 32)) / mhz]))}


def hub_stamps(one) -> dict:
    """After a launch (the device is synchronised first): every chip's hub stamp words of step 0, in µs from word 0 (the
    step's start; signed, None for a zero word).  With INPUT_SEM, words 31 and 30 are the hub's own start and the handoffs'
    arrival (fl_hub_dm.cpp), so they come out negative.  Words past the launch's own stamps may be left from other launches."""

    ttnn.synchronize_device(one.mesh)
    devs = one.geo.device_ids
    mhz = bench.wall_clock_mhz(devs[0], *one.geo.ctrl_noc)
    words = []
    for d in devs:
        w = one.peek(d, HUB["STAMP_OFF"], 4 * fl.STAMP_WORDS, np.uint32).astype(np.int64)
        words.append([None if v == 0 else round(float(((v - w[0] + (1 << 31)) % (1 << 32)) - (1 << 31)) / mhz, 2) for v in w])
    return {"mhz": float(mhz), "words_us": words}


def dump_hubs(one, path):
    """Every hub's partials after a launch, for debugging: the four chips' X12, X3 and X4 slots, gate|up, z, the scores."""

    ttnn.synchronize_device(one.mesh)
    S, out = fl.SIZES, {}
    for c, d in enumerate(one.geo.device_ids):
        out[f"x4_{c}"] = one.peek(d, HUB["X4_OFF"], 4 * S["X4_STRIDE"]).reshape(4, -1)
        out[f"x3_{c}"] = one.peek(d, HUB["X3_OFF"], 4 * S["X3_STRIDE"], np.uint8).reshape(4, -1)
        out[f"x12_{c}"] = one.peek(d, HUB["X12_OFF"], 4 * S["X12_STRIDE"]).reshape(4, -1)
        out[f"gu_{c}"] = one.peek(d, HUB["GU_OFF"], 4 * S["GU_STRIDE"]).reshape(4, -1)
        out[f"z_{c}"] = one.peek(d, HUB["Z_OFF"], 10240)
        out[f"svec_{c}"] = one.peek(d, HUB["SVEC_OFF"], 8192)
        out[f"scin_{c}"] = one.peek(d, HUB["SCIN_OFF"], 4096)
        out[f"ids_{c}"] = one.peek(d, HUB["KEPT_OFF"], 40, np.uint32)
        out[f"xin_{c}"] = one.peek(d, HUB["XIN_OFF"], 8192, "bf16")
        out[f"mid_{c}"] = one.peek(d, HUB["XMID_OFF"], 8192, "bf16")
    np.savez(path, **out)


# tests/tp_harness.py DEVICE_PARAMS' l1_small_size: the chips' L1 tensors start that much lower than with none
L1_SMALL = 24576


def open_mesh():
    """Today's device parameters (tests/tp_harness.py); the mock opens the persistent harness's, with the chips' L1_SMALL region
    (``L1_SMALL``), so that every L1 address and every L1 margin a mock run reports is the chips'."""

    if bench.MOCK:
        return bench.open_mesh(l1_small_size=L1_SMALL)
    from models.demos.blackhole.qwen38_flash_next.tests.tp_harness import DEVICE_PARAMS
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

    p = dict(DEVICE_PARAMS)
    ttnn.set_fabric_config(p.pop("fabric_config"), ttnn.FabricReliabilityMode.STRICT_INIT, None, ttnn.FabricTensixConfig.DISABLED,
                           ttnn.FabricUDMMode.DISABLED, ttnn.FabricManagerMode.DEFAULT, p.pop("fabric_router_config"))
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH_SHAPE), **p)
    mesh.enable_program_cache()
    return mesh


def close_mesh(mesh):
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def guarded(mesh, fn, timeout: float, what: str):
    """Run ``fn`` and wait for the device; a launch that does not come back in ``timeout`` s exits 3 for a board reset."""

    import threading

    box = {}

    def work():
        try:
            box["value"] = fn()
            ttnn.synchronize_device(mesh)
        except BaseException as error:  # noqa: BLE001
            box["error"] = error

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        print(f"WATCHDOG: {what} did not finish in {timeout:.0f} s; exiting 3 for a board reset", flush=True)
        os._exit(3)
    if "error" in box:
        raise box["error"]
    return box.get("value")


# ------------------------------------------------------------------------------------------------ program B alone


def self_test(mesh, a, out: Path) -> bool:
    """Program B with captured inputs: for each row, the first layer reads the captured residual from its tensor; every
    further layer reads the residual the launch before it left in L1.  Reference: float64 on the device's own input."""

    layers = [int(v) for v in a.layers.split(",")]
    tail = set(layers[:-1]) if a.tail else set()  # every launch but the last also runs the next layer's attention GR read
    gdn = lambda l: l % 4 != 3  # config.LAYER_PATTERN: every fourth layer is a QSA layer
    proj = {l for l in tail if gdn(l + 1)} if a.proj else set()
    outp = {l for l in layers if gdn(l)} if a.outproj else set()  # a GDN layer's launch starts with its output projection
    rng = np.random.default_rng(11)
    one = OneShot(mesh, layers, {"fixed": a.fixed, "fidelity": a.fidelity, "f_depth": a.f_depth}, tail=tail, proj=proj, out=outp)
    if proj:  # the tensor today's ``_project`` returns: one row of 130 BF16 tiles in L1, a chip's own
        one.proj = ttnn.from_torch(torch.zeros((1, 1, 1, PROJ_WIDTH), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    one.check = True
    caps = {l: np.load(f"{a.captures}/layer{l}.npz") for l in layers}
    ws = {l: fl.Weights(l, 1) for l in layers}
    ws2 = {l: fl.Weights(l, 2) for l in layers[1:]} if tail else {}
    recs, ok = [], True
    for repeat in range(a.repeats):
        for row in (int(v) for v in a.rows.split(",")):
            x = None
            # a GDN layer whose launch runs the output projection gets gated values (48 tiles a chip in L1) in place of the
            # attention output; its attention output is then float64 on those values
            gates = {l: torch.from_numpy(rng.standard_normal((4, 1, 1, 1536)).astype(np.float32) * 0.5).to(torch.bfloat16) for l in layers if l in outp}

            def attention_ref(l):
                if l in outp:
                    g64 = gates[l].float().numpy().astype(np.float64).reshape(-1)
                    return np.concatenate([g64 @ gdn_out(l, k).astype(np.float64) for k in range(fl.RING)])
                return torch.from_numpy(caps[l]["attn_out"][row].copy()).to(torch.bfloat16).float().numpy().astype(np.float64)

            for i, l in enumerate(layers):
                c = caps[l]
                if l in outp:
                    attn = fl.per_chip(mesh, gates[l], ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
                else:
                    attn = upload_sharded(mesh, torch.from_numpy(c["attn_out"][row].copy()).reshape(1, 1, 1, 2560))
                after_tail = i > 0 and layers[i - 1] in tail  # the injection is in the hubs' L1, from the launch before
                inj = None if after_tail else upload_replicated(mesh, torch.from_numpy(c["attn_injection"][row].copy()).reshape(1, 1, 1, 4))
                rin = upload_sharded(mesh, torch.from_numpy(c["attn_residual"][row].copy()).reshape(1, 4, 1, 2560)) if i == 0 else None
                if i == 0:
                    x = torch.from_numpy(c["attn_residual"][row].copy()).to(torch.bfloat16).float().numpy().astype(np.float64).reshape(4, 2560)
                guarded(mesh, lambda: one.launch(l, attn, inj, rin), a.timeout, f"layer {l} row {row}")
                if bench.MOCK:
                    continue
                got = download_sharded(one.residual)
                view = one.hub_view()
                inj_bf = torch.from_numpy(c["attn_injection"][row].copy()).to(torch.bfloat16).float().numpy().astype(np.float64).reshape(4)
                attn_bf = attention_ref(l)
                # after a tail read the injection is the device's own: the float64 read of this layer's attention pair on x
                mid = pair["mid"].reshape(4, 2560) if after_tail else x + inj_bf[:, None] * attn_bf[None]
                ref = fl.reference(ws[l], mid.reshape(-1))  # float64, as the two-pair reference takes the attention write
                sums = [checksum(got.reshape(4, 2560)[:, 640 * k : 640 * (k + 1)]) for k in range(fl.RING)]
                rec = {"repeat": repeat, "row": row, "layer": l, "from_tensor": i == 0, "residual_out": bench.compare(got, ref["residual"]),
                       "tensor_equals_hub": bool(np.array_equal(got, view["residual"])), "checksums_match": sums == view["sums"],
                       "chips_agree": all(v == view["ids"][0] for v in view["ids"]), "ids": view["ids"][0], "ids_ref": ref["ids"].tolist(),
                       "step_us": view["step_us"], "segments": view["segments"]}
                rec["top10_set_matches"] = sorted(rec["ids"]) == sorted(rec["ids_ref"])
                if l in tail:  # the next layer's attention block input, against float64 on the residual just written
                    nxt = layers[i + 1]
                    pair = fl.reference(ws2[nxt], got, attention_ref(nxt))
                    rec["tail_block"] = bench.compare(download_sharded(one.block), pair["attn_block"])
                if l in proj:  # the next layer's fused projection of the block input the tail read just wrote, a chip's own rows
                    h_a = download_sharded(one.block).astype(np.float64)
                    got_p = [ttnn.to_torch(x).float().reshape(-1).numpy() for x in ttnn.get_device_tensors(one.proj)]
                    want_p = [h_a @ gdn_projection(layers[i + 1], c).astype(np.float64) for c in range(fl.RING)]
                    rec["projection"] = bench.compare(np.concatenate(got_p), np.concatenate(want_p))
                rec.update(mid=bench.compare(view["mid"], mid.reshape(-1)), block_in=bench.compare(view["block"], ref["block"]), sems_after=view["sems_after"])
                if l in outp:  # the checked build's copy of the attention output: the four partial slabs summed, fp32
                    mine = np.concatenate([one.peek(d, HUB["ATTN_OFF"], 2560, np.float32).astype(np.float64) for d in one.geo.device_ids])
                    rec["out_projection"] = bench.compare(mine, attn_bf)
                good = rec["tensor_equals_hub"] and rec["checksums_match"] and rec["chips_agree"] and rec["residual_out"]["rms_rel"] < (1e-2 if rec["top10_set_matches"] else 6e-2)
                good = good and rec.get("tail_block", {"rms_rel": 0.0})["rms_rel"] < 1e-2 and rec.get("projection", {"rms_rel": 0.0})["rms_rel"] < 2e-2 and rec.get("out_projection", {"rms_rel": 0.0})["rms_rel"] < 2e-2
                ok &= good
                recs.append(rec)
                print(f"== {'PASS' if good else 'WRONG'} layer {l} row {row} ({'tensor' if i == 0 else 'kept'}): residual rms {rec['residual_out']['rms_rel']:.2e}, top-10 set {rec['top10_set_matches']}, "
                      f"tensor = hub {rec['tensor_equals_hub']}, checksums {rec['checksums_match']}, chips agree {rec['chips_agree']}, step {max(view['step_us']):.1f} us; "
                      f"mid rms {rec['mid']['rms_rel']:.2e}, block rms {rec['block_in']['rms_rel']:.2e}"
                      + (f", next layer's attention block rms {rec['tail_block']['rms_rel']:.2e}" if "tail_block" in rec else "")
                      + (f", its GDN projection rms {rec['projection']['rms_rel']:.2e}" if "projection" in rec else "")
                      + (f"; this layer's output projection rms {rec['out_projection']['rms_rel']:.2e}" if "out_projection" in rec else ""), flush=True)
                if not good and len(recs) <= 3:
                    print("   segments", view["segments"], flush=True)
                    np.savez(out / f"dbg-{len(recs)}.npz", mid=view["mid"], mid_ref=mid.reshape(-1), attn=view["attn"], attn_ref=attn_bf, inja=np.array(view["inja"]), inj_ref=inj_bf,
                             got=got, x=x.reshape(-1), block=view["block"], block_ref=ref["block"])
                x = got.astype(np.float64).reshape(4, 2560)
                ttnn.deallocate(attn)
                if inj is not None:
                    ttnn.deallocate(inj)
                if rin is not None:
                    ttnn.deallocate(rin)
    if bench.MOCK:
        print("compiled", flush=True)
        return True
    (out / "self.json").write_text(json.dumps(recs, indent=1))
    print("   segments, last launch", recs[-1]["segments"], flush=True)
    print(f"== self test: {sum(1 for r in recs if r['tensor_equals_hub'] and r['checksums_match'])} of {len(recs)} launches consistent, "
          f"top-10 set right on {sum(r['top10_set_matches'] for r in recs)}, median step {np.median([max(r['step_us']) for r in recs]):.1f} us", flush=True)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="self", choices=("self", "m2"))
    ap.add_argument("--layers", default="2,3")
    ap.add_argument("--rows", default="50,17")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=51)
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--time-only", action="store_true", help="m2: skip the token-by-token passes")
    ap.add_argument("--no-merge", action="store_true", help="one core range a streamer, as first built")
    ap.add_argument("--tail", action="store_true", help="each launch but the last also runs the next layer's attention GR read")
    ap.add_argument("--proj", action="store_true", help="with --tail: a launch before a GDN layer also runs that layer's fused projection")
    ap.add_argument("--outproj", action="store_true", help="a GDN layer's launch starts with its own output projection, on the gated tensor")
    ap.add_argument("--f-depth", type=int, default=1, help="the streamers' fixed-weight reads in flight")
    ap.add_argument("--fixed", default="bf16", choices=("bf16", "bf8"), help="the fixed weights' format on the streamers")
    ap.add_argument("--fidelity", default="HiFi4", choices=("HiFi4", "HiFi3", "HiFi2", "LoFi"), help="the streamers' matmul fidelity")
    ap.add_argument("--captures", default=CAPTURES)
    ap.add_argument("--oracle", default=ORACLE)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=30.0)
    a = ap.parse_args(argv)
    bench.require_clone_ttnn()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mesh = open_mesh()
    try:
        if a.mode == "self":
            ok = self_test(mesh, a, out)
        else:
            from models.demos.blackhole.qwen38_flash_next.persistent import hybrid

            ok = hybrid.m2(mesh, a, out)
    finally:
        close_mesh(mesh)
    sys.exit(0 if ok else 4)


if __name__ == "__main__":
    main()
