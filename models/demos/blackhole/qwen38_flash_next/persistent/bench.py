# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Persistent-decode spike bench: one persistent program per chip of the 1x4 line, driven through an L1 mailbox.

    python -m models.demos.blackhole.qwen38_flash_next.persistent.bench --sweep NAME --out DIR [--layer L]

Every configuration is one program launch per chip: CTRL (mailbox, GO multicasts, DONE wait, the in-kernel line
all-gather, the device-clock timing ring), S strip streamers (NCRISC streams its bank-local strips with read-ahead,
TRISCs run the matvec units, BRISC drains and raises DONE), and every other core idle.  Arms:

  stream    real layer-L routed experts (bfp4_b, the checkpoint quantised by ttnn) for E experts per chip: x @ W01
            (2560 x 1280) and h @ W2 (640 x 2560) per expert, R readers per DRAM bank; checked against the CPU
            reference (reference_np) and against ttnn.matmul on the same weights
  fixed     bf16 stand-ins for the per-layer fixed weights (GR down/inject + up, router, shared): bandwidth only
  exchange  no streaming; the CTRL cores' line all-gather of PING bytes per step
  mailbox   host-stepped: the host releases each step and polls the ack on all four chips

Watchdog: a step that does not complete within --step-timeout seconds makes the host write the abort word; a
program that still does not finish exits the process with status 3, and the fish window script resets the boards.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import struct
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bfp, layout, reference_np
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.gr_read import noc_map

KDIR = "models/demos/blackhole/qwen38_flash_next/persistent/kernels"
GO, DONE, NC = 0, 1, 2
W_CB, ACT_CB, OUT_CB = 0, 1, 2
RING = 4
CTL_WORDS = 16 + 8 * 1024  # mailbox + timing ring for up to 1024 steps
WALL_CLOCK_L = 0xFFB121F0
CHECKPOINT = "/data/Qwen3.8-Flash-Next"
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))  # off-chip compile check: build and enqueue only


def require_clone_ttnn():
    """Refuse to run on any ttnn but the clone's (production's tree must never be imported by the spike)."""

    home = os.path.realpath(os.environ.get("TT_METAL_HOME", ""))
    if not home or not os.path.realpath(ttnn.__file__).startswith(home + os.sep) or "/data/flash-next/" in ttnn.__file__:
        raise SystemExit(f"ttnn imported from {ttnn.__file__}, not from TT_METAL_HOME={home}; refusing")


@dataclass
class Config:
    arm: str  # stream | fixed | exchange | mailbox
    experts: int = 0
    readers: int = 2
    ch_units: int = 1
    steps: int = 200
    ping: int = 0
    math: bool = True
    fidelity: str = "HiFi4"
    host_stepped: bool = False
    fixed_tiles: int = 0
    label: str = ""
    fp32_dest: bool = True
    placement: str = "px"  # px: the primary's row, +x side first; away: away from the nearer grid edge
    quarters: int = 0  # stream: hidden-unit slices of this many experts instead of whole experts; layer: phase C
    fixed_a: int = 0  # layer: bf16 tiles of phase A (GR down|inject)
    fixed_b: int = 0  # layer: bf16 tiles of phase B (GR up + router rows + shared)
    ping_b: int = 0  # layer: X3 bytes
    ping_c: int = 0  # layer: X4 bytes
    prefetch: bool = True
    layout: str = "dealt"  # stream: "dealt" (units dealt over one strip a core, W1/W2) or "expert" (expert-major)
    ch_tiles: int = 0  # expert layout / layer phase C: tiles a chunk (0: the quarter share, or a quarter of a whole share)
    nslot: int = 3  # weight ring slots


def sweep(name: str) -> list[Config]:
    if name == "smoke":
        return [
            Config("mailbox", steps=20, host_stepped=True, label="smoke-mailbox"),
            Config("exchange", steps=20, ping=64, label="smoke-exchange"),
            Config("stream", experts=1, readers=2, steps=20, label="smoke-stream"),
        ]
    if name == "w1":
        out = [Config("mailbox", steps=200, host_stepped=True, label="mailbox")]
        out += [Config("exchange", steps=200, ping=p, label=f"exchange-{p}") for p in (64, 1280, 6208)]
        for r in (2, 4, 6, 10):
            for e in (1, 2, 4, 6, 8):
                out.append(Config("stream", experts=e, readers=r, steps=120, label=f"stream-e{e}-r{r}"))
        for r in (2, 6, 10):
            out.append(Config("stream", experts=4, readers=r, steps=120, math=False, label=f"dram-e4-r{r}"))
            out.append(Config("stream", experts=8, readers=r, steps=120, math=False, label=f"dram-e8-r{r}"))
        for r in (6, 10):
            out.append(Config("stream", experts=4, readers=r, steps=120, fidelity="HiFi2", label=f"stream-e4-r{r}-hifi2"))
            out.append(Config("stream", experts=4, readers=r, steps=120, ch_units=2, label=f"stream-e4-r{r}-ch2"))
        for r in (2, 6, 10):
            out.append(Config("fixed", readers=r, steps=120, fixed_tiles=3882, label=f"fixed-r{r}"))
        out.append(Config("stream", experts=4, readers=10, steps=120, ping=6208, label="stream-e4-r10-x12"))
        return out
    if name == "w2":
        out = []
        for r in (1, 2, 3, 4, 5, 6, 8, 10):
            out.append(Config("stream", experts=8, readers=r, steps=120, math=False, label=f"dram-e8-r{r}"))
        for r in (2, 6):
            out.append(Config("stream", experts=8, readers=r, steps=120, math=False, placement="away", label=f"dram-e8-r{r}-away"))
        for r in (4, 6, 8, 10):
            for e in (1, 2, 4, 5, 6, 8):
                out.append(Config("stream", experts=e, readers=r, steps=120, fidelity="LoFi", label=f"lofi-e{e}-r{r}"))
        for r in (6, 10):
            out.append(Config("stream", experts=4, readers=r, steps=120, fidelity="LoFi", fp32_dest=False, label=f"lofi-bf16dst-e4-r{r}"))
            out.append(Config("stream", experts=4, readers=r, steps=120, fidelity="HiFi2", label=f"hifi2-e4-r{r}"))
            out.append(Config("stream", experts=4, readers=r, steps=120, label=f"hifi4-e4-r{r}"))
        for r in (2, 4, 6, 10):
            out.append(Config("fixed", readers=r, steps=120, fixed_tiles=3882, fidelity="LoFi", label=f"fixed-lofi-r{r}"))
            out.append(Config("fixed", readers=r, steps=120, fixed_tiles=3882, math=False, label=f"fixed-dram-r{r}"))
        out += [Config("exchange", steps=300, ping=p, label=f"exchange-{p}") for p in (64, 1280, 2560, 6208)]
        out.append(Config("stream", experts=4, readers=8, steps=120, fidelity="LoFi", ping=6208, label="lofi-e4-r8-x12"))
        out.append(Config("mailbox", steps=300, host_stepped=True, label="mailbox"))
        return out
    lofi = dict(steps=120, fidelity="LoFi")
    if name == "w3":
        out = [Config("exchange", steps=300, label="go-floor")]
        out += [Config("exchange", steps=300, ping=p, label=f"exchange-{p}") for p in (64, 2560, 3328, 6208)]
        for r in (5, 10):  # equal bytes: Q = 4 E, each expert at its own address, the same chunk size
            for q in (4, 8, 10, 12, 16):
                out.append(Config("stream", quarters=q, readers=r, layout="expert", nslot=4, label=f"q{q}-r{r}", **lofi))
                out.append(Config("stream", quarters=q, readers=r, layout="expert", nslot=4, math=False, label=f"q{q}-r{r}-dram", **lofi))
            for e in (1, 2, 3, 4):
                out.append(Config("stream", experts=e, readers=r, layout="expert", nslot=4, label=f"e{e}-r{r}", **lofi))
                out.append(Config("stream", experts=e, readers=r, layout="expert", nslot=4, math=False, label=f"e{e}-r{r}-dram", **lofi))
        for q in (8, 10):  # half the chunk: more, shorter reads
            out.append(Config("stream", quarters=q, readers=5, layout="expert", nslot=6, ch_tiles=15, label=f"q{q}-r5-ch15", **lofi))
        out.append(Config("stream", quarters=10, readers=5, layout="expert", nslot=4, steps=120, fidelity="HiFi2", label="q10-r5-hifi2"))
        return out
    if name == "skeleton":  # data movement of a whole layer, synthetic activations: NOT the gate measurement
        vol = dict(fixed_a=960, fixed_b=1968, quarters=10, ping=6208, ping_b=3328, ping_c=2560, steps=200, fidelity="LoFi")
        out = [Config("layer", readers=r, label=f"skel-r{r}", **vol) for r in (5, 10)]
        out += [Config("layer", readers=r, prefetch=False, label=f"skel-r{r}-nopre", **vol) for r in (5, 10)]
        return out
    raise SystemExit(f"unknown sweep {name}")


# ------------------------------------------------------------------------------------------------ the mesh


def open_mesh(l1_small_size: int = 0):
    """The persistent harness's mesh.  ``l1_small_size``: the L1_SMALL region at the top of each core's L1, below which the L1
    tensors start (oneshot.open_mesh passes the chips' on the mock, so that the mock's L1 addresses are the chips')."""

    ttnn.set_fabric_config(
        ttnn.FabricConfig.FABRIC_1D, ttnn.FabricReliabilityMode.STRICT_INIT, None, ttnn.FabricTensixConfig.DISABLED
    )
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, RING), l1_small_size=l1_small_size, trace_region_size=0)
    return mesh


def close_mesh(mesh):
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


@dataclass
class Geometry:
    grid: tuple
    ctrl: tuple
    ctrl_noc: tuple
    cores_by_bank: list
    streamers: list
    idle: list
    rects: list  # (x0, y0, x1, y1, dests) in NoC-0 corners
    noc: dict
    device_ids: list
    primaries: list


def mock_noc_map(grid) -> dict:
    """The map read from the QuietBox's chips on 2026-12-17 (NoC x jumps from 7 to 10); the probe cannot run on the mock."""

    return {(x, y): (x + 1 if x < 7 else x + 3, y + 2) for x in range(grid[0]) for y in range(grid[1])}


def geometry(mesh, readers: int, placement: str = "px") -> Geometry:
    g = mesh.compute_with_storage_grid_size()
    grid = (int(g.x), int(g.y))
    nm = noc_map(mesh) if not MOCK else mock_noc_map(grid)
    prim = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(mesh, ttnn.NOC.NOC_0)
    primaries = [(int(c.x), int(c.y)) for c in prim]
    cx, cy = grid[0] // 2, grid[1] - 1
    candidates = sorted(
        ((x, y) for x in range(grid[0]) for y in range(grid[1])), key=lambda c: (abs(c[0] - cx) + abs(c[1] - cy), c)
    )
    ctrl = next(c for c in candidates if c not in primaries)
    cores_by_bank = layout.place_streamers(primaries, readers, grid[0], grid[1], reserved=[ctrl], rule=placement)
    streamers = [c for cores in cores_by_bank for c in cores]
    idle = [(x, y) for y in range(grid[1]) for x in range(grid[0]) if (x, y) != ctrl and (x, y) not in streamers]
    # GO multicast rectangles: maximal runs of logical columns whose NoC x is contiguous, each over every row (the
    # NoC y of a column is contiguous); the run holding CTRL multicasts with loopback (CTRL's own GO word is scratch)
    runs, run = [], [0]
    for x in range(1, grid[0]):
        if nm[(x, 0)][0] == nm[(x - 1, 0)][0] + 1:
            run.append(x)
        else:
            runs.append(run)
            run = [x]
    runs.append(run)
    for y in range(grid[1]):
        for x in range(grid[0]):
            if nm[(x, y)] != (nm[(x, 0)][0], nm[(0, 0)][1] + y):
                raise RuntimeError(f"NoC map is not a product of column and row runs at {(x, y)}: {nm[(x, y)]}")
    rects = []
    for r in runs:
        x0, y0 = nm[(r[0], 0)]
        x1, y1 = nm[(r[-1], grid[1] - 1)]
        rects.append((x0, y0, x1, y1, len(r) * grid[1], int(ctrl[0] in r)))
    return Geometry(grid, ctrl, nm[ctrl], cores_by_bank, streamers, idle, rects, nm, [int(i) for i in mesh.get_device_ids()], primaries)


GAP_COLUMNS = (8, 9)  # Blackhole's NoC-0 columns between the two runs of Tensix columns: none of their cores is a Tensix core


def one_rect(rects) -> tuple:
    """One multicast rectangle over the cores of ``rects`` (``Geometry.rects``: NoC-0 corners, cores, loopback flag): their
    bounding rectangle, with their cores and the loopback flag set.  Every rectangle spans the same NoC rows and the columns
    between them are Blackhole's columns without Tensix cores (GAP_COLUMNS), so the bounding rectangle's Tensix cores are
    theirs.  The NoC delivers a multicast to those alone and counts their acknowledgements, as when tt-metal's dispatcher
    multicasts its GO to the whole worker grid in one rectangle.  The route hubs take it with ``OneShot.one_rect`` at one row
    and with gdn_rows/op.py's ``one_rect`` at R rows (b1/REDUCE.md 22 and 23)."""

    rects = list(rects)
    if not rects:
        raise ValueError("no multicast rectangles")
    rows = {(r[1], r[3]) for r in rects}
    if len(rows) != 1:
        raise RuntimeError(f"the rectangles span different NoC rows: {sorted(rows)}")
    (y0, y1), = rows
    cols = [x for r in rects for x in range(r[0], r[2] + 1)]
    if len(set(cols)) != len(cols):
        raise RuntimeError("the rectangles share columns")
    x0, x1 = min(cols), max(cols)
    gap = sorted(set(range(x0, x1 + 1)) - set(cols))
    if not set(gap) <= set(GAP_COLUMNS):
        raise RuntimeError(f"NoC columns {gap} lie between the rectangles; only {list(GAP_COLUMNS)} are known to hold no Tensix core")
    dests = sum(r[4] for r in rects)
    if dests != len(cols) * (y1 - y0 + 1):
        raise RuntimeError(f"the rectangles hold {dests} cores, not their columns times their rows")
    return (x0, y0, x1, y1, dests, 1)


def crs(cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])


def l1_words(mesh, core, n_words):
    spec = ttnn.ShardSpec(crs([core]), (1, n_words), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    return ttnn.from_torch(
        torch.zeros(1, 1, 1, n_words, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def dram_banks_tensor(mesh, banks_matrix: np.ndarray, n_banks: int, dtype):
    T = banks_matrix.shape[1] // (n_banks * 32)
    spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n_banks - 1, 0))]),
        (32, T * 32),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    return ttnn.from_torch(
        torch.from_numpy(banks_matrix).reshape(1, 1, *banks_matrix.shape),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def dram_tensor(mesh, array: np.ndarray, dtype):
    return ttnn.from_torch(
        torch.from_numpy(np.ascontiguousarray(array)).reshape(1, 1, *array.shape),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


# ------------------------------------------------------------------------------------------------ the program


def mesh_program(mesh, cfg: Config, geo: Geometry, t: dict, plan: dict, sems: tuple):
    full = crs([(x, y) for y in range(geo.grid[1]) for x in range(geo.grid[0])])
    semaphores = [fp.semaphore_descriptor(i, full) for i in (GO, DONE, NC)]
    st = crs(geo.streamers)
    kmax = plan["k_max"]
    fidelity = dict(fidelity=getattr(ttnn.MathFidelity, cfg.fidelity), fp32_dest=cfg.fp32_dest, approx=cfg.fidelity == "LoFi")
    if cfg.arm == "layer":
        F_CB, LW_CB, GATE_CB = 3, 4, 5
        fch, wch = layout.KB, plan["wch"]
        cbs = [
            fp.cb_descriptor(F_CB, ttnn.bfloat16, 2048, 3 * fch, st),
            fp.cb_descriptor(LW_CB, ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, 4 * wch, st),
            fp.cb_descriptor(ACT_CB, ttnn.bfloat16, 2048, kmax, st),
            fp.cb_descriptor(GATE_CB, ttnn.bfloat16, 2048, 2, st),
            fp.cb_descriptor(OUT_CB, ttnn.float32, 4096, 2, st),
        ]
        reader_rt, compute_rt, writer_rt = [], [], []
        for j, core in enumerate(geo.streamers):
            bank, ((off_a, tot_a), (off_b, tot_b)) = plan["info_f"][j]
            _, strips = plan["info_w"][j]
            c = ttnn.CoreCoord(*core)
            flat = [v for (o, n) in strips for v in (o * bfp.BFP4_TILE_BYTES, n // wch)]
            reader_rt.append((c, [cfg.steps, bank, t["f"].buffer_address(), off_a * 2048, tot_a // fch, off_b * 2048, tot_b // fch,
                                  t["w"].buffer_address(), t["act"].buffer_address(), sum(n for _, n in strips) // wch, len(strips), *flat]))
            words, outs = plan["words"][j], plan["outs"][j]
            compute_rt.append((c, [cfg.steps, *[len(w) for w in words], *[v for w in words for v in w]]))
            writer_rt.append((c, [cfg.steps, *outs, *geo.ctrl_noc, t["result"].buffer_address(), plan["out_base"][j]]))
        stream_kernels = [
            fp.reader_kernel(f"{KDIR}/layer_reader.cpp", st, [F_CB, LW_CB, ACT_CB, GATE_CB, fch, wch, kmax, GO, int(cfg.prefetch)] + fp.accessor_args(t["act"]), reader_rt),
            fp.compute_kernel(f"{KDIR}/layer_compute.cpp", st, [F_CB, LW_CB, ACT_CB, GATE_CB, OUT_CB, kmax], compute_rt, **fidelity),
            fp.writer_kernel(f"{KDIR}/layer_writer.cpp", st, [OUT_CB, DONE] + fp.accessor_args(t["result"]), writer_rt),
        ]
    else:
        wdt = ttnn.bfloat16 if cfg.arm == "fixed" else ttnn.bfloat4_b
        wtile = 2048 if cfg.arm == "fixed" else bfp.BFP4_TILE_BYTES
        ch = plan["ch"]
        cbs = [
            fp.cb_descriptor(W_CB, wdt, wtile, cfg.nslot * ch, st),
            fp.cb_descriptor(ACT_CB, ttnn.bfloat16, 2048, kmax, st),
            fp.cb_descriptor(OUT_CB, ttnn.float32, 4096, 2, st),
        ]
        reader_rt, compute_rt, writer_rt = [], [], []
        for j, core in enumerate(geo.streamers):
            bank, strips = plan["info"][j]
            words = plan["words"][j]
            chunks = sum(n for _, n in strips) // ch
            c = ttnn.CoreCoord(*core)
            flat = [v for (o, n) in strips for v in (o * wtile, n // ch)]
            reader_rt.append((c, [cfg.steps, bank, t["w"].buffer_address(), t["act"].buffer_address(), chunks, len(strips), *flat]))
            compute_rt.append((c, [cfg.steps, len(words), *words]))
            writer_rt.append((c, [cfg.steps, plan["outs"][j] if cfg.math else chunks, *geo.ctrl_noc, t["result"].buffer_address(), plan["out_base"][j]]))
        reader = fp.reader_kernel(f"{KDIR}/stream_reader.cpp", st, [W_CB, ACT_CB, ch, kmax, GO, cfg.nslot, 2] + fp.accessor_args(t["act"]), reader_rt)
        if cfg.math:
            compute = fp.compute_kernel(f"{KDIR}/stream_compute.cpp", st, [W_CB, ACT_CB, OUT_CB, kmax, 0], compute_rt, **fidelity)
            writer = fp.writer_kernel(f"{KDIR}/stream_writer.cpp", st, [OUT_CB, DONE, 1] + fp.accessor_args(t["result"]), writer_rt)
            stream_kernels = [reader, compute, writer]
        else:  # the DRAM-only arm: BRISC drains the weight CB a chunk at a time, no compute kernel
            writer = fp.writer_kernel(
                f"{KDIR}/stream_writer.cpp", st, [W_CB, DONE, ch] + fp.accessor_args(t["result"]), writer_rt, defines=[("DRAIN_W", "1")]
            )
            stream_kernels = [reader, writer]
    idle_kernels = [fp.writer_kernel(f"{KDIR}/idle.cpp", crs(geo.idle), [], [(ttnn.CoreCoord(*c), []) for c in geo.idle])] if geo.idle else []
    max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    phases = 3 if cfg.arm == "layer" else 1
    slot = -(-max(cfg.ping, cfg.ping_b, cfg.ping_c, 16) // 16) * 16
    ctrl_ct = [GO, DONE, RING, cfg.ping, NC, max_payload, phases, cfg.ping_b, cfg.ping_c, slot]
    ctrl_core = ttnn.CoreCoord(*geo.ctrl)
    rects_brisc = []
    for x0, y0, x1, y1, _, _ in geo.rects:
        rects_brisc += list(fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC))
    dests = [r[4] for r in geo.rects] + [r[5] for r in geo.rects]
    lines = gr_fold.line(mesh)
    out = ttnn.MeshProgramDescriptor()
    for rank, (coordinate, node) in enumerate(lines.ranks()):
        base = [cfg.steps, rank, t["ctl"].buffer_address(), len(geo.streamers), t["slots"].buffer_address(), sems[0], sems[1], len(geo.rects)]
        base += rects_brisc + dests

        def ctrl(fwd, bwd):
            return [
                fp.reader_kernel(f"{KDIR}/ctrl.cpp", crs([geo.ctrl]), ctrl_ct, [(ctrl_core, base + list(bwd))]),
                fp.writer_kernel(f"{KDIR}/ctrl.cpp", crs([geo.ctrl]), ctrl_ct, [(ctrl_core, base + list(fwd))]),
            ]

        others = stream_kernels + idle_kernels
        seed = fp.program_descriptor(others + ctrl([], []), cbs=cbs, semaphores=semaphores)
        bwd, fwd = [], []
        if cfg.ping + cfg.ping_b + cfg.ping_c > 0:
            bwd = ttnn.setup_fabric_connection(node, lines.nodes[rank - 1], 0, seed, ctrl_core) if rank > 0 else []
            fwd = ttnn.setup_fabric_connection(node, lines.nodes[rank + 1], 0, seed, ctrl_core) if rank + 1 < RING else []
        out[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
            kernels=others + ctrl(fwd, bwd), semaphores=list(seed.semaphores), cbs=list(cbs)
        )
    return out


# ------------------------------------------------------------------------------------------------ weights


def load_expert_mats(layer: int, experts: list[int]) -> dict:
    """{("w01", i): x @ [gate|up] (2560 x 1280), ("w2", i): h @ down (640 x 2560)} float32 from the checkpoint."""

    from safetensors import safe_open

    idx = json.load(open(f"{CHECKPOINT}/model.safetensors.index.json"))["weight_map"]
    pre = f"model.language_model.layers.{layer}.mlp.experts."
    mats = {}
    with safe_open(f"{CHECKPOINT}/{idx[pre + 'gate_up_proj']}", framework="pt") as f:
        sl = f.get_slice(pre + "gate_up_proj")
        for i, e in enumerate(experts):
            mats[("w01", i)] = sl[e].float().numpy().T.copy()  # (1280, 2560) -> (2560, 1280)
    with safe_open(f"{CHECKPOINT}/{idx[pre + 'down_proj']}", framework="pt") as f:
        sl = f.get_slice(pre + "down_proj")
        for i, e in enumerate(experts):
            mats[("w2", i)] = sl[e].float().numpy().T.copy()  # (2560, 640) -> (640, 2560)
    return mats


def quantize_bfp4(mats: dict) -> dict:
    """The device's view of each matrix: ttnn's host bfp4_b quantisation, decoded by bfp.decode_bfp4_tiles from the
    dumped tile blob (test_bfp checks this decoder against ttnn.to_torch bitwise)."""

    out = {}
    tmp = Path(os.environ.get("PD_SCRATCH", "/tmp")) / f"pd-q-{os.getpid()}.tensorbin"
    for key, m in mats.items():
        K, N = m.shape
        host = ttnn.from_torch(torch.from_numpy(m).reshape(1, 1, K, N), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
        ttnn.dump_tensor(str(tmp), host)
        tiles = bfp.decode_bfp4_tiles(bfp.tensorbin_tile_blob(str(tmp), (K // 32) * (N // 32)))
        out[key] = bfp.untile(tiles, K // 32, N // 32)
    tmp.unlink(missing_ok=True)
    return out


# ------------------------------------------------------------------------------------------------ one run


def wall_clock_mhz(dev: int, x: int, y: int) -> float:
    def sample():
        return time.perf_counter_ns(), ttnn.cluster.read_reg(dev, x, y, WALL_CLOCK_L)

    h0, c0 = sample()
    time.sleep(0.2)
    h1, c1 = sample()
    return ((c1 - c0) & 0xFFFFFFFF) / ((h1 - h0) / 1e3)


def stats(values):
    v = sorted(values)
    if not v:
        return {}
    return {
        "n": len(v),
        "median": statistics.median(v),
        "p10": v[int(0.1 * (len(v) - 1))],
        "p90": v[int(0.9 * (len(v) - 1))],
        "min": v[0],
        "max": v[-1],
    }


def pcc(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def compare(dev, ref):
    dev = np.asarray(dev, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    return {
        "pcc": pcc(dev, ref),
        "rms_rel": float(np.sqrt(np.mean((dev - ref) ** 2)) / max(np.sqrt(np.mean(ref**2)), 1e-30)),
        "max_abs_rel": float(np.max(np.abs(dev - ref)) / max(np.max(np.abs(ref)), 1e-30)),
    }


def run(mesh, cfg: Config, layer: int, step_timeout: float, cache: dict) -> dict:
    geo = geometry(mesh, cfg.readers, cfg.placement)
    n_banks = len(geo.cores_by_bank)
    rec = {"config": asdict(cfg), "grid": geo.grid, "ctrl": geo.ctrl, "primaries": geo.primaries,
           "cores_by_bank": geo.cores_by_bank, "rects": len(geo.rects), "device_ids": geo.device_ids}
    rng = np.random.default_rng(1234)
    x = (rng.standard_normal(layout.D) * 1.0).astype(np.float32)
    x_bf = torch.from_numpy(x).bfloat16().float().numpy()

    # units, weights, activation
    def experts(n):
        key = ("experts", layer, n)
        if key not in cache:
            cache[key] = quantize_bfp4(load_expert_mats(layer, list(range(n))))
        return cache[key]

    def quarter_mats(n):
        dec = experts(n)
        q = {}
        for e in range(n):
            s01, s2 = reference_np.expert_slice(dec[("w01", e)], dec[("w2", e)], 0)
            q[("w01q", e)], q[("w2q", e)] = np.ascontiguousarray(s01), np.ascontiguousarray(s2)
        return q

    def words_outs(units, idxs, padded_units):
        w = [units[u].word for u in idxs] + [layout.PAD_WORD] * (padded_units - len(idxs))
        return w, sum(units[u].outputs for u in idxs) + (padded_units - len(idxs))

    def expert_major(kind, n, mats, nslot):
        """-> (units, per core units, bank matrix, per core (bank, strips), chunk tiles)"""
        us, pc, share = layout.expert_major(kind, n, len(geo.streamers))
        ch_ = cfg.ch_tiles or (share if kind == "q" else share // 4)
        for idxs in pc:
            layout.check_ring([us[u].tiles for u in idxs], ch_, nslot)
        m_, inf = layout.build_expert_major(us, pc, share, n, geo.cores_by_bank, mats, ch_)
        return us, pc, m_, inf, ch_

    ref, plan = None, {}
    if cfg.arm == "layer":
        nq = cfg.quarters
        qm = quarter_mats(nq)
        ref = reference_np.quarters_reference(x_bf, qm, nq)
        act_row = np.concatenate([x_bf] + [ref["h_bf16"][q] for q in range(nq)])
        c_units, c_per, w_matrix, info_w, wch = expert_major("q", nq, qm, 4)
        seg = [layout.fixed_units(cfg.fixed_a), layout.fixed_units(cfg.fixed_b), c_units]
        fx = rng.standard_normal((layout.D, 32 * max(len(seg[0]), len(seg[1]), 1))).astype(np.float32) * 0.02
        fx = torch.from_numpy(fx).bfloat16().float().numpy()
        mats = {("fx", 0): fx}
        per = [layout.deal(u, geo.cores_by_bank) for u in seg[:2]] + [c_per]
        f_matrix, info_f = layout.build_banks_segments(seg[:2], per[:2], geo.cores_by_bank, mats, 1)
        words, outs, out_base, acc = [], [], [], 0
        for j in range(len(geo.streamers)):
            wj, oj = [], []
            for sg in range(3):
                n_pad = info_f[j][1][sg][1] // layout.KB if sg < 2 else len(per[2][j])
                w_, o_ = words_outs(seg[sg], per[sg][j], n_pad)
                wj.append(w_)
                oj.append(o_)
            words.append(wj)
            outs.append(oj)
            out_base.append(acc)
            acc += sum(oj)
        k_max = len(act_row) // 32
        plan = {"info_f": info_f, "info_w": info_w, "words": words, "outs": outs, "out_base": out_base, "k_max": k_max,
                "seg": seg, "per": per, "wch": wch}
        tensors = {"f": (f_matrix, ttnn.bfloat16), "w": (w_matrix, ttnn.bfloat4_b)}
        bytes_streamed = sum(t_ for (_, sg) in info_f for (_, t_) in sg) * 2048 + sum(t_ for (_, sg) in info_w for (_, t_) in sg) * bfp.BFP4_TILE_BYTES
        info = [(b_, sg) for (b_, sg) in info_w]
    else:
        if cfg.arm == "stream" and cfg.quarters:
            mats = quarter_mats(cfg.quarters)
            units = layout.expert_quarter_units(cfg.quarters)
            ref = reference_np.quarters_reference(x_bf, mats, cfg.quarters)
            act_row = np.concatenate([x_bf] + [ref["h_bf16"][q] for q in range(cfg.quarters)])
            wdt = ttnn.bfloat4_b
        elif cfg.arm == "stream":
            mats = experts(cfg.experts)
            units = layout.expert_units(cfg.experts)
            ref = reference_np.experts_reference(x_bf, mats, cfg.experts)
            act_row = np.concatenate([x_bf] + [ref["h_bf16"][e] for e in range(cfg.experts)])
            wdt = ttnn.bfloat4_b
        elif cfg.arm == "fixed":
            units = layout.fixed_units(cfg.fixed_tiles)
            mats = {("fx", 0): rng.standard_normal((layout.D, 32 * len(units))).astype(np.float32) * 0.02}
            act_row, wdt = x_bf, ttnn.bfloat16
        else:
            units, mats, act_row, wdt = [], {}, x_bf, ttnn.bfloat4_b
        k_max = len(act_row) // 32
        if cfg.arm == "stream" and cfg.layout == "expert":
            kind, n_items = ("q", cfg.quarters) if cfg.quarters else ("e", cfg.experts)
            units, per_core, banks_matrix, info, ch = expert_major(kind, n_items, mats, cfg.nslot)
        else:
            per_core = layout.deal(units, geo.cores_by_bank)
            banks_matrix, dealt = layout.build_banks(units, per_core, geo.cores_by_bank, mats, cfg.ch_units)
            ch = cfg.ch_units * layout.KB
            info = [(b_, [(off, total)] if total else []) for (b_, off, total) in dealt]
        words, outs, out_base, acc = [], [], [], 0
        for j, (_, strips) in enumerate(info):
            n_pad = len(per_core[j]) if cfg.layout == "expert" else sum(n for _, n in strips) // layout.KB
            w_, o_ = words_outs(units, per_core[j], n_pad)
            words.append(w_)
            outs.append(o_)
            out_base.append(acc)
            acc += o_
        plan = {"info": info, "words": words, "outs": outs, "out_base": out_base, "k_max": k_max, "ch": ch}
        tensors = {"w": (banks_matrix, wdt)}
        bytes_streamed = sum(n for (_, strips) in info for (_, n) in strips) * (2048 if cfg.arm == "fixed" else bfp.BFP4_TILE_BYTES)
    n_result = max(acc, 1)
    act = np.zeros((32, k_max * 32), dtype=np.float32)
    act[0] = act_row

    t = {}
    for name, (matrix, dt) in tensors.items():
        if matrix.shape[1] == 0:  # no streaming: one zero tile per bank keeps the tensor valid
            matrix = np.zeros((32, n_banks * 32), dtype=np.float32)
        t[name] = dram_banks_tensor(mesh, matrix, n_banks, dt)
    t["act"] = dram_tensor(mesh, act, ttnn.bfloat16)
    t["result"] = dram_tensor(mesh, np.zeros((32, n_result * 32), dtype=np.float32), ttnn.float32)
    t["ctl"] = l1_words(mesh, geo.ctrl, CTL_WORDS)
    slot = -(-max(cfg.ping, cfg.ping_b, cfg.ping_c, 16) // 16) * 16
    t["slots"] = l1_words(mesh, geo.ctrl, 2 * RING * slot // 4)
    if cfg.arm in ("stream", "layer") and not MOCK:  # the bytes on the device are the reference's weights
        key = "w"
        back = ttnn.to_torch(ttnn.get_device_tensors(t[key])[0]).float().numpy()
        rec["weights_on_device_equal_reference"] = bool(np.array_equal(back.reshape(-1), tensors[key][0].reshape(-1))) if tensors[key][0].size else None
    if "sems" not in cache:
        cores = crs([geo.ctrl])
        cache["sems"] = (ttnn.create_global_semaphore(mesh, cores, 0), ttnn.create_global_semaphore(mesh, cores, 0))
    sems = tuple(int(ttnn.get_global_semaphore_address(s)) for s in cache["sems"])
    prog = mesh_program(mesh, cfg, geo, t, plan, sems)

    devs = geo.device_ids
    cx, cy = geo.ctrl_noc
    ctl = t["ctl"].buffer_address()

    def ack(d):
        return struct.unpack("<I", ttnn.cluster.read_from_core(d, cx, cy, ctl + 4, 4))[0]

    def release(n):
        for d in devs:
            ttnn.cluster.write_to_core_immediate(d, cx, cy, ctl, struct.pack("<I", n))

    def abort_and_exit(why):
        for d in devs:
            ttnn.cluster.write_to_core_immediate(d, cx, cy, ctl + 8, struct.pack("<I", 1))
        print(f"WATCHDOG: {why}; abort written", flush=True)
        th = threading.Thread(target=ttnn.synchronize_device, args=(mesh,), daemon=True)
        th.start()
        th.join(10)
        if th.is_alive():
            print("WATCHDOG: the program did not finish after the abort; exiting 3 for a board reset", flush=True)
            os._exit(3)
        raise RuntimeError(f"aborted: {why}")

    t_launch = time.perf_counter()
    ttnn.generic_op(list(t.values()), prog)
    rec["launch_s"] = time.perf_counter() - t_launch
    if MOCK:  # compiled and enqueued on the mock cluster: nothing ran
        ttnn.synchronize_device(mesh)
        for v in t.values():
            ttnn.deallocate(v)
        rec["compiled_only"] = True
        return rec
    host_ns = []
    if cfg.host_stepped:
        for s in range(cfg.steps):
            a = time.perf_counter_ns()
            release(s + 1)
            deadline = time.monotonic() + step_timeout
            while not all(ack(d) >= s + 1 for d in devs):
                if time.monotonic() > deadline:
                    abort_and_exit(f"step {s} not acked in {step_timeout} s")
            host_ns.append(time.perf_counter_ns() - a)
    else:
        release(cfg.steps)
        deadline = time.monotonic() + step_timeout + cfg.steps * 0.01
        while not all(ack(d) >= cfg.steps for d in devs):
            if time.monotonic() > deadline:
                abort_and_exit(f"{cfg.steps} free-run steps not acked; acks {[ack(d) for d in devs]}")
            time.sleep(0.001)
    th = threading.Thread(target=ttnn.synchronize_device, args=(mesh,), daemon=True)
    th.start()
    th.join(step_timeout)
    if th.is_alive():
        print("WATCHDOG: acked but the program did not finish; exiting 3 for a board reset", flush=True)
        os._exit(3)

    mhz = wall_clock_mhz(devs[0], cx, cy)
    rec["wall_clock_mhz"] = mhz
    per_chip = []
    phases = 3 if cfg.arm == "layer" else 1
    warm = slice(min(10, cfg.steps // 4), cfg.steps)
    to_us = lambda c: [float(v) / mhz for v in c]
    for d in devs:
        raw = ttnn.cluster.read_from_core(d, cx, cy, ctl + 64, 32 * cfg.steps)
        w = np.frombuffer(raw, dtype=np.uint32).reshape(cfg.steps, 8).astype(np.int64)
        dt = lambda b_, a_: (w[:, b_] - w[:, a_]) % (1 << 32)  # 32-bit wall-clock words
        chip = {"device": d}
        for j in range(phases):
            start = 0 if j == 0 else 2 * j
            chip[f"phase{j}_stream_us"] = stats(to_us(dt(1 + 2 * j, start)[warm]))
            chip[f"phase{j}_exchange_us"] = stats(to_us(dt(2 + 2 * j, 1 + 2 * j)[warm]))
        chip["stream_us"] = chip["phase0_stream_us"]
        chip["exchange_us"] = chip["phase0_exchange_us"]
        chip["step_us"] = stats(to_us(dt(2 * phases, 0)[warm]))
        if cfg.steps > 1:
            chip["period_us"] = stats(to_us(((w[1:, 0] - w[:-1, 0]) % (1 << 32))[warm.start:]))
        per_chip.append(chip)
    rec["per_chip"] = per_chip
    if host_ns:
        rec["host_step_us"] = stats([v / 1e3 for v in host_ns[min(10, len(host_ns) // 4):]])
    rec["bytes_streamed_per_chip"] = bytes_streamed
    worst = max(c["stream_us"].get("median", 0) for c in per_chip)
    if cfg.arm != "layer":
        rec["gbps_streamed_worst_chip"] = bytes_streamed / (worst * 1e3) if worst else None
    else:
        worst_period = max(c.get("period_us", {}).get("median", 0) for c in per_chip)
        rec["gbps_streamed_per_period_worst_chip"] = bytes_streamed / (worst_period * 1e3) if worst_period else None

    pings = [p_ for p_ in (cfg.ping, cfg.ping_b, cfg.ping_c) if p_ > 0][: phases if cfg.arm == "layer" else 1]
    if pings:  # every chip's slots hold every peer's last two exchanges (payload word 0 = exchange index + 1)
        n_x = len(pings) * cfg.steps
        bad = []
        for d in devs:
            raw = np.frombuffer(ttnn.cluster.read_from_core(d, cx, cy, t["slots"].buffer_address(), 2 * RING * slot), dtype=np.uint32)
            for par in (0, 1):
                xs = [x_ for x_ in range(n_x) if x_ % 2 == par]
                last = (max(xs) + 1) if xs else 0
                for r in range(RING):
                    v = int(raw[(par * RING + r) * slot // 4])
                    if v != last:
                        bad.append((d, par, r, v, last))
        rec["exchange_slots_ok"] = not bad
        rec["exchange_slots_bad"] = bad[:8]

    if cfg.math and cfg.arm in ("stream", "layer"):
        res = ttnn.to_torch(ttnn.get_device_tensors(t["result"])[0]).float().numpy().reshape(32, n_result, 32)[0]
        if cfg.arm == "layer":
            out_base_c = [plan["out_base"][j] + plan["outs"][j][0] + plan["outs"][j][1] for j in range(len(geo.streamers))]
            got = reference_np.assemble_outputs(plan["seg"][2], plan["per"][2], out_base_c, res)
            for sg in (0, 1):  # a fixed unit is one k chunk of one column: its exact partial is the reference
                bases = [plan["out_base"][j] + (0 if sg == 0 else plan["outs"][j][0]) for j in range(len(geo.streamers))]
                if not plan["seg"][sg]:
                    continue
                part = reference_np.assemble_outputs(plan["seg"][sg], plan["per"][sg], bases, res)[("fx", 0)]
                want = np.concatenate([
                    x_bf[u.k0 * 32 : (u.k0 + u.kt) * 32].astype(np.float32) @ mats[("fx", 0)][u.k0 * 32 : (u.k0 + u.kt) * 32, u.n * 32 : (u.n + 1) * 32]
                    for u in plan["seg"][sg]])
                rec[f"phase{sg}_fixed_vs_cpu"] = compare(part, want)
            nq = cfg.quarters
        else:
            got = reference_np.assemble_outputs(units, per_core, out_base, res)
            nq = cfg.quarters
        if (cfg.arm == "layer" or cfg.quarters) and nq:
            rec["vs_cpu_reference"] = {
                "gate_up": compare(np.stack([got[("w01q", q)] for q in range(nq)]), np.stack(ref["gu"])),
                "down": compare(np.stack([got[("w2q", q)] for q in range(nq)]), np.stack(ref["y"])),
            }
        elif cfg.arm == "stream":
            rec["vs_cpu_reference"] = {
                "gate_up": compare(np.stack([got[("w01", e)] for e in range(cfg.experts)]), np.stack(ref["gu"])),
                "down": compare(np.stack([got[("w2", e)] for e in range(cfg.experts)]), np.stack(ref["y"])),
            }
        if cfg.arm == "stream":
            # the current ttnn path on the same weights: ttnn.matmul, DRAM interleaved bfp4_b, same fidelity and acc
            ck = ttnn.init_device_compute_kernel_config(
                mesh.arch(), math_fidelity=getattr(ttnn.MathFidelity, cfg.fidelity), fp32_dest_acc_en=cfg.fp32_dest, packer_l1_acc=False, math_approx_mode=cfg.fidelity == "LoFi"
            )
            key0 = ("w01q", 0) if cfg.quarters else ("w01", 0)
            xa = dram_tensor(mesh, act[:, : layout.X_TILES * 32], ttnn.bfloat16)
            w01 = dram_tensor(mesh, mats[key0], ttnn.bfloat4_b)
            mm = ttnn.matmul(xa, w01, compute_kernel_config=ck, dtype=ttnn.float32)
            gu_tt = ttnn.to_torch(ttnn.get_device_tensors(mm)[0]).float().numpy().reshape(32, -1)[0]
            rec["ttnn_matmul_gate_up_e0"] = {"persistent_vs_ttnn": compare(got[key0], gu_tt), "ttnn_vs_cpu": compare(gu_tt, ref["gu"][0])}
            for x_ in (xa, w01, mm):
                ttnn.deallocate(x_)
    for v in t.values():
        ttnn.deallocate(v)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="smoke")
    ap.add_argument("--only", default="", help="comma list of labels to run from the sweep")
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step-timeout", type=float, default=20.0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    configs = sweep(args.sweep)
    if args.only:
        keep = set(args.only.split(","))
        configs = [c for c in configs if c.label in keep]
    print(f"ttnn from {ttnn.__file__}", flush=True)
    require_clone_ttnn()
    mesh = open_mesh()
    cache: dict = {}
    try:
        for cfg in configs:
            print(f"== {cfg.label}", flush=True)
            t0 = time.perf_counter()
            rec = run(mesh, cfg, args.layer, args.step_timeout, cache)
            rec["wall_s"] = time.perf_counter() - t0
            (out / f"{cfg.label}.json").write_text(json.dumps(rec, indent=1, default=str))
            if rec.get("compiled_only"):
                print(f"compiled {cfg.label} in {rec['wall_s']:.1f} s", flush=True)
                continue
            brief = {k: rec.get(k) for k in ("gbps_streamed_worst_chip", "vs_cpu_reference", "ttnn_matmul_gate_up_e0", "exchange_slots_ok", "host_step_us")}
            brief["step_us_chip0"] = rec["per_chip"][0]["step_us"].get("median")
            brief["exchange_us_chip0"] = rec["per_chip"][0]["exchange_us"].get("median")
            print(json.dumps(brief, default=str), flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
