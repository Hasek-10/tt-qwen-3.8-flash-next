# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA stage 1: one QSA layer's whole attention as ONE launch on the four chips, from the layer input to the attention
output, on tensors captured from today's eager body (``full.py --qsa-capture``).  The kernels are qcore.py's built with
FRONT (kernels/qc_*.cpp):

  layer input exchanged -> projections on the streamers (index query, raw index key, key, value, six queries, six gates)
  -> the hub norms and rotates them -> index queries exchanged; this token's cache row appended in DRAM -> index scoring
  -> selection over the four chips -> gather, attention product -> hub sums, division, gate -> gated values exchanged
  -> output projection on the streamers -> the hub's sum: the attention output.

Every piece is checked against float64 on the device's own inputs to that piece, the output against float64 all the way from
the layer input and against today's output for the same input.  The RoPE rows of the position are given (as slabs A and B
for the hub); ``--blocks 65536`` repeats the captured blocks for the timing of production's allocation; ``--append-key``
also runs the block-key append on a token that completes a block (with a stand-in for the block's first raw key, which
the capture does not hold).

    python -m models.demos.blackhole.qwen38_flash_next.persistent.qlayer --capture CAPTURE.npz --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
from models.demos.blackhole.qwen38_flash_next.persistent import qcore
from models.demos.blackhole.qwen38_flash_next.persistent import qsa_ref as ref
from models.demos.blackhole.qwen38_flash_next.persistent.qattn import bf16_bytes, cache_tiles, read, write
from models.demos.blackhole.qwen38_flash_next.persistent.qscore import key_tiles, plan_rows
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

QC, QH = dict(qcore.QC), dict(qcore.QH)
QH.update(XIN=QH["OUT"] + 4096)
QH.update(XQ=QH["XIN"] + 4 * 1280)
QH.update(SLOT=QH["XQ"] + 1024)
QH.update(GATEF=QH["SLOT"] + 25 * 4096)
QH.update(AB=QH["GATEF"] + 2 * 4096)
QH.update(ONES=QH["AB"] + 8 * 4096)
QH["REGION"] = QH["ONES"] + 4096
S_IQ, S_IQS, S_K, S_KS, S_V, S_Q, S_QS, S_RING, S_RINGS = 0, 1, 2, 3, 4, 5, 11, 17, 21
K_CB, QI_CB, OUT_CB, IN_CB, T_CB, Q_CB, E_CB, ONES_CB, MASK_CB, F_CB, ACT_CB = range(11)
H_VG, H_VH, H_VB, H_TOK, H_OUT, H_VF, H_O2, H_X2, H_SS, H_RC, H_M, H_O1, H_Q = range(13)
F_RING = {"bf8": 240, "bf16": 240}
STAMPS = ("input exchanged, projection rows in", "norms, rotations, exchanges, appends", "scores in", "round 1", "round 2", "round 3", "round 4", "lists in",
          "lists exchanged", "lists out", "partial sums in", "gated out", "gated exchanged and out", "projection rows in", "attention output out")
SWAP = np.concatenate([np.arange(32, 64), np.arange(0, 32)])


def f64(t) -> np.ndarray:
    return t.float().numpy().astype(np.float64)


class LayerWeights:
    """One QSA layer for the streamers: per chip the projections in this order of output rows (index query 128, raw index
    key 128, key 256, value 256, six queries 1536, six gates 1536), and the output projection as qcore.OutWeights."""

    def __init__(self, layer: int):
        self.w = ref.weights(layer)
        self.out = self.w.out.float().numpy()

    def ordered(self, chip: int) -> np.ndarray:
        s = self.w.device_shard(chip)
        qg = s.qg.float().reshape(6, 2, 256, 2560)
        return torch.cat([s.index_q.float(), s.index_k.float(), s.k.float(), s.v.float(), qg[:, 0].reshape(1536, 2560), qg[:, 1].reshape(1536, 2560)]).numpy()

    def fixed(self, chip: int) -> dict:
        m = self.out[640 * chip : 640 * (chip + 1)].T
        f = {("out", d): np.concatenate([m[1536 * d : 1536 * (d + 1)], np.zeros((64, 640), np.float32)]) for d in range(fl.RING)}
        f[("prj", 0)] = np.ascontiguousarray(self.ordered(chip).T)  # [2560, 3840]
        return f


def layer_plan():
    """A streamer's units in the order it takes them: three of the 120 projection output tiles (80 weight tiles each, against
    the gathered input), then two of the 80 output-projection units."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layout

    out = qcore.out_plan()
    return [[(-1, layout.Unit("prj", 0, n, 0, 0, kt=80), [n], 0) for n in (j, j + fl.S, j + 2 * fl.S)] + out[j] for j in range(fl.S)]


def row_places(n: int, position: int) -> tuple[int, int]:
    """Where projection output tile n goes in the hub's region, and where a second time (0: nowhere)."""

    slot = lambda i, row: QH["SLOT"] + i * 4096 + row * 128
    swapped = lambda i, t, first: slot(i, first + 1 - t) if t < 2 else 0
    if n < 4:
        return slot(S_IQ, n), swapped(S_IQS, n, 0)
    if n < 8:
        return slot(S_RING + position % 4, n - 4), swapped(S_RINGS + position % 4, n - 4, 0)
    if n < 16:
        return slot(S_K, 8 + n - 8), swapped(S_KS, n - 8, 8)
    if n < 24:
        return slot(S_V, n - 16), 0
    if n < 72:
        h, t = divmod(n - 24, 8)
        return slot(S_Q + h, t), swapped(S_QS + h, t, 0)
    h, t = divmod(n - 72, 8)
    return (QH["GATEF"] + (8 * h + t) * 128 if h < 4 else QH["GATEF"] + 4096 + (8 * (h - 4) + t) * 128), 0


def ab(w1: np.ndarray, cos: np.ndarray, sin: np.ndarray, scale: float, at: int) -> tuple[np.ndarray, np.ndarray]:
    """The hub's slabs for one normed and rotated vector at value ``at`` of its tile: out = (x A + x_swapped B) r."""

    a, b = np.zeros(1024, np.float32), np.zeros(1024, np.float32)
    va, vb = w1 * scale, np.zeros(len(w1))
    va[:64] *= cos
    vb[:64] = w1[SWAP] * np.concatenate([-sin[:32], sin[32:]]) * scale
    a[at : at + len(w1)], b[at : at + len(w1)] = va, vb
    return a, b


def rotate(x: np.ndarray, w1: np.ndarray, cos: np.ndarray, sin: np.ndarray, eps: float) -> np.ndarray:
    return ref.rope(x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w1, cos, sin)


def program(mesh, geo, t, sems, rows_plan, complete, tail_block, tail_rows, zero_run, strip, position, front_args, completing, eps_bits):
    st, ctrl = osh.merged(geo.streamers), bench.crs([geo.ctrl])
    full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(geo.grid[0] - 1, geo.grid[1] - 1))])
    sreg, hub = t["region"].buffer_address(), t["hub"].buffer_address()
    G = qcore.GROUPS
    cbs = [fp.cb_descriptor(K_CB, ttnn.bfloat16, 2048, 8, st), fl.tiny_cb(QI_CB, ttnn.bfloat16, 64, 4, st), fl.tiny_cb(OUT_CB, ttnn.float32, 128, 16, st),
           fp.cb_descriptor(IN_CB, ttnn.bfloat16, 2048, 16 * G, st), fp.cb_descriptor(T_CB, ttnn.bfloat16, 2048, 16 * G, st),
           fl.tiny_cb(Q_CB, ttnn.bfloat16, 64, 4, st), fl.tiny_cb(E_CB, ttnn.float32, 128, 6 * G, st),
           fp.cb_descriptor(ONES_CB, ttnn.bfloat16, 2048, 1, st), fp.cb_descriptor(MASK_CB, ttnn.bfloat16, 2048, 1, st),
           fp.cb_descriptor(F_CB, strip["dtype"], strip["tile"], strip["ring"], st), fl.tiny_cb(ACT_CB, ttnn.bfloat16, 64, 4, st)]
    f, b = (ttnn.float32, 4096), (ttnn.bfloat16, 2048)
    for index, fmt, pages in ((H_VG, f, 1), (H_VH, f, 1), (H_VB, b, 1), (H_TOK, b, 4), (H_OUT, b, 2), (H_VF, f, 1), (H_O2, f, 1), (H_X2, f, 9), (H_SS, f, 9), (H_RC, f, 9),
                              (H_M, f, 2), (H_O1, b, 3), (H_Q, b, 2)):
        cbs.append(fp.cb_descriptor(index, *fmt, pages, ctrl))
    semaphores = [fp.semaphore_descriptor(0, full), fp.semaphore_descriptor(1, full)]
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
    front = [("FRONT", "1")]
    rects = []
    for x0, y0, x1, y1, dests, loop in geo.rects:
        rects += [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]
    lines = gr_fold.line(mesh)
    out = ttnn.MeshProgramDescriptor()
    for rank, (coordinate, node) in enumerate(lines.ranks()):
        w_rt, r_rt, c_rt = [], [], []
        for j, core in enumerate(geo.streamers):
            c, rows = ttnn.CoreCoord(*core), rows_plan[rank][j]
            pad = [0] * (qcore.MAX_ROWS - len(rows))
            units = strip["plan"][j]
            proj, outs = [u for u in units if u[0] == -1], [u for u in units if u[0] != -1]
            off, total = strip["info"][j]
            places = [v for _, _, (n,), _ in proj for v in row_places(n, position)]
            w_rt.append((c, [sreg, *geo.ctrl_noc, hub, j, complete, len(rows), *rows, *pad, len(outs), *[QH["OUTP"] + o for _, _, offs, _ in outs for _, o in offs],
                             len(proj), *places]))
            r_rt.append((c, [j // fl.R, t["keys"].buffer_address(), t["cache"].buffer_address(), sreg, j, zero_run, len(rows),
                             *[(r // fl.RING) // fl.BANKS for r in rows], *pad, t["f"].buffer_address() + off * strip["tile"], total, sum(u.tiles for _, u, _, _ in proj)]))
            c_rt.append((c, [len(rows), sreg, len(outs), *[u.act_start | (u.kt << 16) for _, u, _, _ in outs], len(proj), *[u.act_start | (u.kt << 16) for _, u, _, _ in proj]]))
        core = ttnn.CoreCoord(*geo.ctrl)
        kernels = [fp.reader_kernel(f"{fl.KDIR}/qc_stream_r.cpp", st, [K_CB, IN_CB, F_CB], r_rt, defines=front + [("F_RING", str(strip["ring"]))]),
                   fp.compute_kernel(f"{fl.KDIR}/qc_compute.cpp", st, [K_CB, QI_CB, OUT_CB, IN_CB, T_CB, Q_CB, E_CB, ONES_CB, MASK_CB, F_CB, ACT_CB], c_rt, front,
                                     fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True),
                   fp.writer_kernel(f"{fl.KDIR}/qc_stream_w.cpp", st, [OUT_CB], w_rt, defines=front),
                   fp.compute_kernel(f"{fl.KDIR}/qc_hub_compute.cpp", ctrl,
                                     [H_VG, H_VH, H_VB, H_TOK, H_OUT, QH["PART"], QH["GATE"], H_VF, H_O2, QH["OUTP"], H_X2, H_SS, H_RC, H_M, H_O1, H_Q, QH["SLOT"], QH["AB"],
                                      QH["ONES"], QH["GATEF"], eps_bits],
                                     [(core, [hub, fl.S, completing])], front, fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True,
                                     unpack_to_dest_fp32=[H_VF])]
        rt = [rank, hub, sreg, *[int(ttnn.get_global_semaphore_address(s)) for s in sems], fl.S, qcore.K, tail_block, tail_rows, len(geo.rects), *rects,
              *front_args[rank]]
        defines = front + [("MAX_PAYLOAD", str(payload))]

        def hub_dm(fwd, bwd):
            ct = [H_TOK, H_OUT, H_O2, H_O1, H_Q]
            return [fp.reader_kernel(f"{fl.KDIR}/qc_hub_dm.cpp", ctrl, ct, [(core, rt + list(bwd))], defines=defines),
                    fp.writer_kernel(f"{fl.KDIR}/qc_hub_dm.cpp", ctrl, ct, [(core, rt + list(fwd))], defines=defines)]

        seed = fp.program_descriptor(kernels + hub_dm([], []), cbs=cbs, semaphores=semaphores)
        bwd = ttnn.setup_fabric_connection(node, lines.nodes[rank - 1], 0, seed, core) if rank > 0 else []
        fwd = ttnn.setup_fabric_connection(node, lines.nodes[rank + 1], 0, seed, core) if rank + 1 < fl.RING else []
        out[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
            kernels=kernels + hub_dm(fwd, bwd), semaphores=list(seed.semaphores), cbs=list(cbs))
    return out


def run_case(mesh, geo, z, layer, position, blocks, repeats, timeout, strip, append_key: bool) -> dict:
    r = ref.record(z, layer, position)
    w = strip["weights"].w
    eps = float(w.rms_norm_eps)
    complete = int(r["complete_blocks"])
    kv_bits = z[f"L{layer}_kv_bf16"].copy()
    keys = ref.bf16(z[f"L{layer}_block_keys_bf16"])[:complete].copy()
    tail_rows = (position + 1) - 4 * complete
    completing = int(append_key and (position + 1) % 4 == 0)
    todays_row = kv_bits[:, position].copy()
    kv_bits[:, position] = 0  # the launch appends this token's row itself
    block = position // 4
    if completing:
        keys[block] = 0.0  # ... and this block's key
    keys_today = ref.bf16(z[f"L{layer}_block_keys_bf16"])[:complete]
    captured_position = position
    if blocks:
        # A larger context for the timing: copies of the captured blocks (each rotated by 37 blocks, keys and cache rows) in
        # FRONT of the captured context, which keeps its order at the end, the live token last.  The RoPE rows stay the
        # captured position's, so the arithmetic is checked, not the meaning of the context.
        if blocks < complete:
            raise SystemExit("--blocks must be at least the captured block count")
        extra = blocks - complete
        order = np.concatenate([(np.arange(complete) + 37 * (m + 1)) % complete for m in range(-(-extra // complete))])[:extra] if extra else np.zeros(0, np.int64)
        order = np.concatenate([order, np.arange(complete)]).astype(np.int64)
        rest = kv_bits[:, 4 * complete :]  # the tail tokens
        kv_bits = np.concatenate([kv_bits[:, : 4 * complete].reshape(fl.RING, complete, 4, -1)[:, order].reshape(fl.RING, 4 * blocks, -1), rest], axis=1)
        keys, keys_today = keys[order], keys_today[order]
        position += 4 * extra
        block = position // 4
    n = len(keys)
    tile_rows = -(-n // 32)
    rows_plan = plan_rows(tile_rows)
    ktiles, kruns = key_tiles(keys, tile_rows)
    ctiles, cruns = cache_tiles(kv_bits)
    t = {"keys": fl.per_chip(mesh, torch.from_numpy(ktiles.copy()), ttnn.bfloat16, fl.bank_config(kruns * 4)),
         "cache": fl.per_chip(mesh, torch.from_numpy(ctiles.copy()), ttnn.bfloat16, fl.bank_config(cruns * 2)),
         "region": fl.sharded_l1(mesh, geo.streamers, QC["REGION"]), "hub": fl.sharded_l1(mesh, [geo.ctrl], QH["REGION"]), "f": strip["tensor"]}
    sems = [ttnn.create_global_semaphore(mesh, bench.crs([geo.ctrl]), 0) for _ in range(2)]
    sreg, hub = t["region"].buffer_address(), t["hub"].buffer_address()
    x = r["input"].reshape(fl.RING, 640).astype(np.float64)
    cos, sin = r["cos"].reshape(-1).astype(np.float64), r["sin"].reshape(-1).astype(np.float64)
    # today hands the layer the block-start rows only on a token that completes a block; they are not used otherwise
    bcos = r["block_start_cos"].reshape(-1).astype(np.float64) if "block_start_cos" in r else cos
    bsin = r["block_start_sin"].reshape(-1).astype(np.float64) if "block_start_sin" in r else sin
    w1 = {name: 1.0 + f64(getattr(w, name)) for name in ("index_q_norm", "index_k_norm", "q_norm", "k_norm")}
    slabs = [*ab(w1["index_q_norm"], cos, sin, 1.0 / math.sqrt(128.0), 0), *ab(w1["k_norm"], cos, sin, 1.0, 256), *ab(w1["q_norm"], cos, sin, 1.0 / 16.0, 0),
             *ab(w1["index_k_norm"], bcos, bsin, 1.0, 0)]
    ones = np.zeros((4, 16, 16), np.float32)
    ones[:, 0] = 1.0
    unit = np.zeros(32, np.float32)
    unit[0] = 1.0
    raw_prev = {}
    if completing:  # the block's earlier raw keys: positions p-2 and p-1 from the capture, and p-2's again for p-3, which it does not hold
        for back, source in ((3, 2), (2, 2), (1, 1)):
            raw_prev[position - back] = ref.record(z, layer, captured_position - source)["raw_key"].reshape(fl.RING, 128).astype(np.float32)
    if not bench.MOCK:
        for c, d in enumerate(geo.device_ids):
            for core in geo.streamers:
                write(d, geo.noc[core], sreg + QC["Q"] + 48 * 64, bf16_bytes(unit))
                write(d, geo.noc[core], sreg + QC["ONES"], bf16_bytes(np.ones(1024, np.float32)))
            write(d, geo.ctrl_noc, hub + QH["XIN"] + c * 1280, bf16_bytes(x[c]))
            write(d, geo.ctrl_noc, hub + QH["AB"], b"".join(s.astype(np.float32).tobytes() for s in slabs))
            write(d, geo.ctrl_noc, hub + QH["ONES"], bf16_bytes(ones.reshape(-1)) + bytes(2048))
            write(d, geo.ctrl_noc, hub + QH["SLOT"], bytes(25 * 4096))
            for q, raw in raw_prev.items():
                normal, swapped = np.zeros(1024, np.float32), np.zeros(1024, np.float32)
                normal[:128], swapped[:64] = raw[c], raw[c][SWAP]
                write(d, geo.ctrl_noc, hub + QH["SLOT"] + (S_RING + q % 4) * 4096, normal.tobytes())
                write(d, geo.ctrl_noc, hub + QH["SLOT"] + (S_RINGS + q % 4) * 4096, swapped.tobytes())
    # where this token's row and its block's key go
    key_row, key_i = block // 32, (block // 32) // fl.RING
    front_args = [[completing, t["cache"].buffer_address(), block % fl.BANKS, (block // fl.BANKS) * 4096 + (position % 4) * 1024,
                   int(key_row % fl.RING == rank), t["keys"].buffer_address(), key_i % fl.BANKS, (key_i // fl.BANKS) * 8192, block % 32] for rank in range(fl.RING)]
    eps_bits = struct.unpack("<I", struct.pack("<f", eps))[0]
    prog = lambda: program(mesh, geo, t, sems, rows_plan, n, n if tail_rows else 0, tail_rows, cruns - 1, strip, position, front_args, completing, eps_bits)
    rec = {"layer": layer, "position": captured_position, "position_in_the_larger_context": position, "blocks": n, "tail_rows": tail_rows,
           "append_key": bool(completing), "launches": []}
    views = []
    for rep in range(repeats):
        osh.guarded(mesh, lambda: ttnn.generic_op([t["keys"], t["cache"], t["f"], t["region"], t["hub"]], prog()), timeout, f"layer {layer} position {position}")
        if bench.MOCK:
            print("compiled", flush=True)
            return rec
        views = []
        for c, d in enumerate(geo.device_ids):
            mhz = bench.wall_clock_mhz(d, *geo.ctrl_noc)
            s = struct.unpack("<27I", read(d, geo.ctrl_noc, hub + QH["STAMP"], 108))
            lists = [np.frombuffer(read(d, geo.ctrl_noc, hub + QH["XI"] + k * QH["XI_STRIDE"], QH["XI_STRIDE"]), np.uint16) for k in range(fl.RING)]
            views.append({"us": [((s[i + 1] - s[i]) % (1 << 32)) / mhz for i in range(15)], "lists": [l[1 : 1 + int(l[0])].astype(np.int64) for l in lists],
                          "gated": ref.bf16(np.frombuffer(read(d, geo.ctrl_noc, hub + QH["RES"], 3072), np.uint16)),
                          "out": np.frombuffer(read(d, geo.ctrl_noc, hub + QH["OUT"], 2560), np.float32).astype(np.float64)})
        rec["launches"].append([v["us"] for v in views])
    # ---- what the device made, piece by piece (the last launch)
    slot = lambda d, i: np.frombuffer(read(d, geo.ctrl_noc, hub + QH["SLOT"] + i * 4096, 4096), np.float32).astype(np.float64)
    raw, dev = [], {"iq": [], "q": [], "gate": [], "row": []}
    for c, d in enumerate(geo.device_ids):
        gatef = np.frombuffer(read(d, geo.ctrl_noc, hub + QH["GATEF"], 8192), np.float32).astype(np.float64)
        raw.append({"iq": slot(d, S_IQ)[:128], "k": slot(d, S_K)[256:512], "v": slot(d, S_V)[:256], "q": np.stack([slot(d, S_Q + h)[:256] for h in range(6)]),
                    "gate": np.concatenate([gatef[:1024], gatef[1024 : 1024 + 512]]), "rawk": slot(d, S_RING + position % 4)[:128]})
        dev["iq"].append(ref.bf16(np.frombuffer(read(d, geo.ctrl_noc, hub + QH["XQ"], 1024), np.uint16)).reshape(fl.RING, 128))
        dev["q"].append(ref.bf16(np.frombuffer(read(d, geo.noc[geo.streamers[0]], sreg + QC["Q"], 3072), np.uint16)).reshape(6, 256))
        dev["gate"].append(raw[-1]["gate"])
    cache_dev = [ttnn.to_torch(tt).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16) for tt in ttnn.get_device_tensors(t["cache"])]
    T2 = cruns * 2
    for c in range(fl.RING):  # the appended row: bank block % 8, run block // 8, row position % 4
        tiles = cache_dev[c].reshape(32, fl.BANKS, T2, 32).transpose(1, 2, 0, 3)[block % fl.BANKS, (block // fl.BANKS) * 2 : (block // fl.BANKS) * 2 + 2]  # [2, 32, 32]
        bytes_ = tiles.reshape(2, 2, 16, 2, 16).transpose(0, 1, 3, 2, 4).reshape(-1)  # tile, face row, face column, row, column: the run's bytes in order
        dev["row"].append(ref.bf16(bytes_.reshape(4, 512)[position % 4]))
    # float64 on the device's inputs to each piece
    xf = x.reshape(-1)
    ordered = [strip["weights"].ordered(c).astype(np.float64) @ xf for c in range(fl.RING)]
    proj_ref = [{"iq": o[:128], "rawk": o[128:256], "k": o[256:512], "v": o[512:768], "q": o[768:2304].reshape(6, 256), "gate": o[2304:]} for o in ordered]
    cmp_ = lambda name: ref.compare(np.concatenate([np.ravel(raw[c][name]) for c in range(fl.RING)]), np.concatenate([np.ravel(proj_ref[c][name]) for c in range(fl.RING)]))
    rec["projections"] = {name: cmp_(name) for name in ("iq", "rawk", "k", "v", "q", "gate")}
    iq_want = np.stack([rotate(raw[c]["iq"], w1["index_q_norm"], cos, sin, eps) / math.sqrt(128.0) for c in range(fl.RING)])
    q_want = [rotate(raw[c]["q"], w1["q_norm"], cos, sin, eps) / 16.0 for c in range(fl.RING)]
    row_want = [np.concatenate([raw[c]["v"], rotate(raw[c]["k"], w1["k_norm"], cos, sin, eps)]) for c in range(fl.RING)]
    rec.update(index_query=ref.compare(dev["iq"][0], iq_want), hubs_agree_on_index_queries=all(np.array_equal(v, dev["iq"][0]) for v in dev["iq"]),
               query=ref.compare(np.stack(dev["q"]), np.stack(q_want)), cache_row=ref.compare(np.stack(dev["row"]), np.stack(row_want)),
               index_query_against_today=ref.compare(dev["iq"][0] * math.sqrt(128.0), r["index_query"].reshape(fl.RING, 128)),
               query_against_today=ref.compare(np.stack(dev["q"]) * 16.0, r["query"].reshape(fl.RING, 6, 256)),
               cache_row_against_today=ref.compare(np.stack(dev["row"]), ref.bf16(todays_row)))
    # scores, selection, attention, gate, output: as qcore, on the device's own index queries, query rows, gate and cache row
    scores = np.full(tile_rows * 32, np.nan)
    for chip, d in enumerate(geo.device_ids):
        for j, core in enumerate(geo.streamers):
            rows = rows_plan[chip][j]
            if rows:
                bits = np.frombuffer(read(d, geo.noc[core], sreg + QC["SCORES"], 64 * len(rows)), np.uint16).reshape(len(rows), 32)
                for i, row in enumerate(rows):
                    scores[32 * row : 32 * row + 32] = ref.bf16(bits[i])
    scores = scores[:n]
    keys_dev = keys.copy()
    if completing:  # the key the owning chip appended, read back from its tensor
        owner = key_row % fl.RING
        kd = ttnn.to_torch(ttnn.get_device_tensors(t["keys"])[owner]).float().numpy().reshape(32, fl.BANKS, kruns * 4, 32).transpose(1, 2, 0, 3)
        keys_dev[block] = np.concatenate([kd[key_i % fl.BANKS, (key_i // fl.BANKS) * 4 + tt_][block % 32] for tt_ in range(4)])
        mean = (sum(raw_prev[q][owner].astype(np.float64) for q in raw_prev) + raw[owner]["rawk"]) / 4.0
        keys_today = keys_today.copy()
        keys_today[block] = keys_dev[block]  # the stand-in changes this block's key: float64 all the way takes the device's
        rec["block_key"] = ref.compare(keys_dev[block], rotate(mean, w1["index_k_norm"], bcos, bsin, eps))
    want_scores = ref.block_scores(dev["iq"][0] * math.sqrt(128.0), keys_dev)
    chosen = [np.sort(np.concatenate(v["lists"])) for v in views]
    mine, ties = qcore.device_rule(scores, rows_plan, qcore.K)
    kv = ref.bf16(kv_bits)
    for c in range(fl.RING):
        kv[c][position] = dev["row"][c]
    tail = np.arange(4 * n, 4 * n + tail_rows)
    rows_of = lambda blocks_: np.concatenate([np.concatenate([np.arange(4 * b, 4 * b + 4) for b in blocks_]), tail]).astype(np.int64)
    sig = lambda g: 1.0 / (1.0 + np.exp(-g))
    want_gated = np.stack([ref.attention(dev["q"][c] * 16.0, kv[c], rows_of(chosen[0])).reshape(-1) * sig(dev["gate"][c]) for c in range(fl.RING)])
    got = np.stack([v["gated"] for v in views])
    w_out = strip["weights"].out.astype(np.float64)
    out_dev = np.concatenate([v["out"] for v in views])
    # float64 all the way from the layer input, with the reference's selection on its own scores
    kv64 = ref.bf16(kv_bits)
    iq64 = np.stack([rotate(proj_ref[c]["iq"], w1["index_q_norm"], cos, sin, eps) for c in range(fl.RING)])
    for c in range(fl.RING):
        kv64[c][position] = np.concatenate([proj_ref[c]["v"], rotate(proj_ref[c]["k"], w1["k_norm"], cos, sin, eps)])
    keys64 = keys_today
    sel64 = np.sort(torch.from_numpy(ref.block_scores(iq64, keys64).astype(np.float32)).topk(min(qcore.K, n)).indices.numpy())
    gated64 = np.stack([ref.attention(rotate(proj_ref[c]["q"], w1["q_norm"], cos, sin, eps), kv64[c], rows_of(sel64)).reshape(-1) * sig(proj_ref[c]["gate"].reshape(-1))
                        for c in range(fl.RING)])
    out64 = w_out @ gated64.reshape(-1)
    todays_out = r["output"].reshape(-1).astype(np.float64)
    us = np.array([l for launch in (rec["launches"][1:] or rec["launches"]) for l in launch])
    rec.update(scores_against_float64=ref.compare(scores, want_scores), chips_agree=all(np.array_equal(c, chosen[0]) for c in chosen),
               set_equals_device_rule=bool(np.array_equal(chosen[0], mine)), ties=ties, not_in_float64_selection=int(len(np.setdiff1d(chosen[0], sel64))),
               not_in_todays=-1 if blocks else int(len(np.setdiff1d(chosen[0], np.sort(r["block_ids"][: min(qcore.K, complete)])))),
               gated_against_float64=ref.compare(got, want_gated), out_against_float64_of_device_gated=ref.compare(out_dev, w_out @ got.reshape(-1)),
               out_against_float64=ref.compare(out_dev, out64), out_against_today=ref.compare(out_dev, todays_out), todays_out_against_float64=ref.compare(todays_out, out64),
               total_us=float(np.median(us.sum(1))), total_us_min=float(us.sum(1).min()), total_us_max=float(us.sum(1).max()),
               phase_us=dict(zip(STAMPS, [float(v) for v in np.median(us, 0)])))
    pr = rec["projections"]
    good = (rec["chips_agree"] and rec["set_equals_device_rule"] and max(pr.values()) < 3e-2 and rec["index_query"] < 1e-2 and rec["query"] < 1e-2 and rec["cache_row"] < 1e-2
            and rec["scores_against_float64"] < 2e-2 and rec["gated_against_float64"] < 3e-2 and rec["out_against_float64_of_device_gated"] < 3e-2
            and rec.get("block_key", 0.0) < 1e-2)
    rec["pass"] = bool(good)
    ph = rec["phase_us"]
    print(f"== {'PASS' if good else 'WRONG'} layer {layer} position {position}: {n} blocks (+{tail_rows} tail rows){', block key appended' if completing else ''}; each piece against "
          f"float64 on the device's inputs to it: projections {max(pr.values()):.2e} (largest of six), index query {rec['index_query']:.2e}, query {rec['query']:.2e}, cache row "
          f"{rec['cache_row']:.2e}" + (f", block key {rec['block_key']:.2e}" if completing else "") + f", scores {rec['scores_against_float64']:.2e}, the four chips agree "
          f"{rec['chips_agree']}, set = the device's rule {rec['set_equals_device_rule']}, gated attention {rec['gated_against_float64']:.2e}, output projection "
          f"{rec['out_against_float64_of_device_gated']:.2e}", flush=True)
    print(f"   attention output against float64 all the way from the layer input {rec['out_against_float64']:.2e}; {rec['not_in_float64_selection']} of the device's blocks "
          f"not in float64's selection" + ("" if blocks else f"; against today's output {rec['out_against_today']:.2e} (today's against float64 "
          f"{rec['todays_out_against_float64']:.2e}), {rec['not_in_todays']} blocks not in today's; against today's: index query {rec['index_query_against_today']:.2e}, "
          f"query {rec['query_against_today']:.2e}, cache row {rec['cache_row_against_today']:.2e}"), flush=True)
    print(f"   {rec['total_us']:.1f} us (min {rec['total_us_min']:.1f}, max {rec['total_us_max']:.1f}): " + ", ".join(f"{name} {ph[name]:.1f}" for name in STAMPS), flush=True)
    for name, v in t.items():
        if name != "f":
            ttnn.deallocate(v)
    return rec


def load_strip(mesh, layer: int, fixed: str) -> dict:
    w, plan = LayerWeights(layer), layer_plan()
    dtype, tile = qcore.F_FORMAT[fixed]
    banks, info, T = fl.fixed_banks(w, plan)
    return {"weights": w, "plan": plan, "info": info, "dtype": dtype, "tile": tile, "ring": F_RING[fixed], "layer": layer,
            "tensor": fl.per_chip(mesh, torch.from_numpy(banks), dtype, fl.bank_config(T))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--positions", default="")
    ap.add_argument("--blocks", default="0")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--fixed", default="bf8", choices=("bf8", "bf16"))
    ap.add_argument("--append-key", action="store_true", help="on a token that completes a block, also append the block key (a stand-in for its first raw key)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    bench.require_clone_ttnn()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.capture)
    layers = [int(v) for v in a.layers.split(",")] if a.layers else [int(v) for v in z["layers"]]
    mesh = bench.open_mesh()
    recs = []
    try:
        geo = bench.geometry(mesh, fl.R)
        for layer in layers:
            strip = load_strip(mesh, layer, a.fixed)
            for position in [int(v) for v in a.positions.split(",")] if a.positions else ref.positions(z, layer):
                for blocks in [int(v) for v in a.blocks.split(",")]:
                    recs.append(run_case(mesh, geo, z, layer, position, blocks, a.repeats, a.timeout, strip, a.append_key))
                    if bench.MOCK:
                        break
                if bench.MOCK:
                    break
            if bench.MOCK:
                break
        if not bench.MOCK:
            (out / "qlayer.json").write_text(json.dumps(recs, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            print(f"== {'ALL PASS' if all(r['pass'] for r in recs) else 'A CASE IS WRONG'}: {len(recs)} cases", flush=True)
    finally:
        bench.close_mesh(mesh)
    sys.exit(0)


if __name__ == "__main__":
    main()
