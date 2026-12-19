# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA stage 1, the selected-attention core as ONE program on the four chips (kernels/qc_*.cpp, qa_hub_compute.cpp), on
tensors captured from today's eager body (``full.py --qsa-capture``).  Given today's index query, query and gate:

  index scoring (a quarter of the block-key tile rows a chip) -> selection of the 512 best blocks over the four chips
  (four rounds of a 16-bin histogram, the chips' sums exchanged each round; then the chips' lists exchanged) -> every
  block to a streamer of its DRAM bank -> gather, attention product -> the hub's sums, division and gate.

Checked: the device's scores against float64 and today's; the selected set against the device's own rule on its own
scores (ties at the key go to the chips in rank order, then the cores, then the scan) and against today's top-k; the gated
attention against float64 with the device's blocks and against today's.  ``--blocks 65536`` repeats the captured keys and
cache rows to 262,144 tokens for the timing of production's allocation.

    python -m models.demos.blackhole.qwen38_flash_next.persistent.qcore --capture CAPTURE.npz --out DIR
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
from models.demos.blackhole.qwen38_flash_next.persistent import qsa_ref as ref
from models.demos.blackhole.qwen38_flash_next.persistent.qattn import bf16_bytes, cache_tiles, gate_slabs, read, write
from models.demos.blackhole.qwen38_flash_next.persistent.qscore import key_tiles, plan_rows
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

# qc_common.h
QC = {"STAMP": 256, "QI": 512, "Q": 1536, "ONES": 6144, "MASK": 8192, "SCORES": 10240, "ACT": 20480, "REGION": 32768}
QH = {"STAMP": 256, "XI": 2048, "XI_STRIDE": 1088, "PART": 69632}
QH.update(GATE=QH["PART"] + 40 * 8192, RES=QH["PART"] + 40 * 8192 + 4096)
QH.update(XG=QH["RES"] + 4096, OUTP=QH["RES"] + 4096 + 4 * 3072, OUT=QH["RES"] + 4096 + 4 * 3072 + 4 * 4096)
QH["REGION"] = QH["OUT"] + 4096
K_CB, QI_CB, OUT_CB, IN_CB, T_CB, Q_CB, E_CB, ONES_CB, MASK_CB, F_CB, ACT_CB = range(11)
H_VG, H_VH, H_VB, H_TOK, H_OUT, H_VF, H_O2 = range(7)
MAX_ROWS, GROUPS, K = 16, 4, 512
STAMPS = ("scores in", "round 1", "round 2", "round 3", "round 4", "lists in", "lists exchanged", "lists out", "partial sums in", "gated out",
          "gated exchanged and out", "projection rows in", "attention output out")
F_FORMAT = {"bf8": (ttnn.bfloat8_b, 1088), "bf16": (ttnn.bfloat16, 2048)}


class OutWeights:
    """The output projection as the streamers take it: chip c computes its 640 hidden columns from every chip's gated values.
    A unit is an output tile and a source chip: 48 K-tiles of weights and two of zeros (a whole number of ten-tile reads)."""

    def __init__(self, layer: int):
        self.out = ref.weights(layer).out.float().numpy()  # [2560, 6144]

    def fixed(self, chip: int) -> dict:
        m = self.out[640 * chip : 640 * (chip + 1)].T  # [6144, 640]
        return {("out", d): np.concatenate([m[1536 * d : 1536 * (d + 1)], np.zeros((64, 640), np.float32)]) for d in range(fl.RING)}


def out_plan():
    """Two of the 80 (output tile, source chip) units a streamer: (phase, unit, the row's place in the hub's region)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layout

    plan = []
    for j in range(fl.S):
        units = []
        for i in (2 * j, 2 * j + 1):
            n, d = divmod(i, fl.RING)
            units.append((0, layout.Unit("out", d, n, 0, 48 * d, kt=50), [("OUTP", d * 4096 + n * 128)], 0))
        plan.append(units)
    return plan


def program(mesh, geo, t, sems, rows_plan, complete: int, tail_block: int, tail_rows: int, zero_run: int, strip):
    st, ctrl = osh.merged(geo.streamers), bench.crs([geo.ctrl])
    full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(geo.grid[0] - 1, geo.grid[1] - 1))])
    sreg, hub = t["region"].buffer_address(), t["hub"].buffer_address()
    cbs = [fp.cb_descriptor(K_CB, ttnn.bfloat16, 2048, 8, st), fl.tiny_cb(QI_CB, ttnn.bfloat16, 64, 4, st), fl.tiny_cb(OUT_CB, ttnn.float32, 128, 16, st),
           fp.cb_descriptor(IN_CB, ttnn.bfloat16, 2048, 16 * GROUPS, st), fp.cb_descriptor(T_CB, ttnn.bfloat16, 2048, 16 * GROUPS, st),
           fl.tiny_cb(Q_CB, ttnn.bfloat16, 64, 4, st), fl.tiny_cb(E_CB, ttnn.float32, 128, 6 * GROUPS, st),
           fp.cb_descriptor(ONES_CB, ttnn.bfloat16, 2048, 1, st), fp.cb_descriptor(MASK_CB, ttnn.bfloat16, 2048, 1, st),
           fp.cb_descriptor(F_CB, strip["dtype"], strip["tile"], 100, st), fl.tiny_cb(ACT_CB, ttnn.bfloat16, 64, 4, st),
           fp.cb_descriptor(H_VG, ttnn.float32, 4096, 1, ctrl), fp.cb_descriptor(H_VH, ttnn.float32, 4096, 1, ctrl), fp.cb_descriptor(H_VB, ttnn.bfloat16, 2048, 1, ctrl),
           fp.cb_descriptor(H_TOK, ttnn.bfloat16, 2048, 2, ctrl), fp.cb_descriptor(H_OUT, ttnn.bfloat16, 2048, 2, ctrl),
           fp.cb_descriptor(H_VF, ttnn.float32, 4096, 1, ctrl), fp.cb_descriptor(H_O2, ttnn.float32, 4096, 1, ctrl)]
    semaphores = [fp.semaphore_descriptor(0, full), fp.semaphore_descriptor(1, full)]
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
    rects = []
    for x0, y0, x1, y1, dests, loop in geo.rects:
        rects += [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]
    lines = gr_fold.line(mesh)
    out = ttnn.MeshProgramDescriptor()
    for rank, (coordinate, node) in enumerate(lines.ranks()):
        w_rt, r_rt, c_rt = [], [], []
        for j, core in enumerate(geo.streamers):
            c, rows = ttnn.CoreCoord(*core), rows_plan[rank][j]
            pad = [0] * (MAX_ROWS - len(rows))
            units = strip["plan"][j]
            off, total = strip["info"][j]
            w_rt.append((c, [sreg, *geo.ctrl_noc, hub, j, complete, len(rows), *rows, *pad, len(units), *[QH["OUTP"] + o for _, _, offs, _ in units for _, o in offs]]))
            r_rt.append((c, [j // fl.R, t["keys"].buffer_address(), t["cache"].buffer_address(), sreg, j, zero_run, len(rows),
                             *[(r // fl.RING) // fl.BANKS for r in rows], *pad, t["f"].buffer_address() + off * strip["tile"], total, 0]))
            c_rt.append((c, [len(rows), sreg, len(units), *[u.act_start | (u.kt << 16) for _, u, _, _ in units]]))
        core = ttnn.CoreCoord(*geo.ctrl)
        kernels = [fp.reader_kernel(f"{fl.KDIR}/qc_stream_r.cpp", st, [K_CB, IN_CB, F_CB], r_rt, defines=[("F_RING", "100")]),
                   fp.compute_kernel(f"{fl.KDIR}/qc_compute.cpp", st, [K_CB, QI_CB, OUT_CB, IN_CB, T_CB, Q_CB, E_CB, ONES_CB, MASK_CB, F_CB, ACT_CB], c_rt,
                                     fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True),
                   fp.writer_kernel(f"{fl.KDIR}/qc_stream_w.cpp", st, [OUT_CB], w_rt),
                   fp.compute_kernel(f"{fl.KDIR}/qc_hub_compute.cpp", ctrl, [H_VG, H_VH, H_VB, H_TOK, H_OUT, QH["PART"], QH["GATE"], H_VF, H_O2, QH["OUTP"]],
                                     [(core, [hub, fl.S])], fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True, unpack_to_dest_fp32=[H_VF])]
        rt = [rank, hub, sreg, *[int(ttnn.get_global_semaphore_address(s)) for s in sems], fl.S, K, tail_block, tail_rows, len(geo.rects), *rects]
        defines = [("MAX_PAYLOAD", str(payload))]

        def hub_dm(fwd, bwd):
            return [fp.reader_kernel(f"{fl.KDIR}/qc_hub_dm.cpp", ctrl, [H_TOK, H_OUT, H_O2], [(core, rt + list(bwd))], defines=defines),
                    fp.writer_kernel(f"{fl.KDIR}/qc_hub_dm.cpp", ctrl, [H_TOK, H_OUT, H_O2], [(core, rt + list(fwd))], defines=defines)]

        seed = fp.program_descriptor(kernels + hub_dm([], []), cbs=cbs, semaphores=semaphores)
        bwd = ttnn.setup_fabric_connection(node, lines.nodes[rank - 1], 0, seed, core) if rank > 0 else []
        fwd = ttnn.setup_fabric_connection(node, lines.nodes[rank + 1], 0, seed, core) if rank + 1 < fl.RING else []
        out[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
            kernels=kernels + hub_dm(fwd, bwd), semaphores=list(seed.semaphores), cbs=list(cbs))
    return out


def device_rule(scores: np.ndarray, rows_plan, k: int) -> tuple[np.ndarray, dict]:
    """The kernels' selection on bf16 scores [blocks]: every block above the K-th score; of the blocks equal to it, the
    first in the order chip, core, the core's tile rows, block."""

    k = min(k, len(scores))
    kth = np.sort(scores)[::-1][k - 1]
    above = np.flatnonzero(scores > kth)
    need, ties = k - len(above), []
    for chip in rows_plan:
        for rows in chip:
            for r in rows:
                for b in range(32 * r, min(32 * r + 32, len(scores))):
                    if scores[b] == kth and len(ties) < need:
                        ties.append(b)
    return np.sort(np.concatenate([above, np.array(ties, np.int64)])).astype(np.int64), {"kth": float(kth), "above": int(len(above)),
                                                                                         "equal": int((scores == kth).sum()), "taken": int(need)}


def run_case(mesh, geo, z, layer: int, position: int, blocks: int, repeats: int, timeout: float, strip) -> dict:
    r = ref.record(z, layer, position)
    complete = int(r["complete_blocks"])
    kv_bits = z[f"L{layer}_kv_bf16"]
    keys = ref.bf16(z[f"L{layer}_block_keys_bf16"])[:complete]
    tail_rows = (position + 1) - 4 * complete
    reps = 1
    if blocks:
        # A larger context: the captured blocks again and again (keys and cache rows), no tail.  Each copy is rotated by 37
        # blocks, so that the copies of one block do not all land in the same DRAM bank and tile row.
        reps = -(-blocks // complete)
        order = np.concatenate([(np.arange(complete) + 37 * m) % complete for m in range(reps)])[:blocks]
        keys = keys[order]
        kv_bits = kv_bits[:, : 4 * complete].reshape(fl.RING, complete, 4, -1)[:, order].reshape(fl.RING, 4 * blocks, -1)
        tail_rows = 0
    n = len(keys)
    tile_rows = -(-n // 32)
    rows_plan = plan_rows(tile_rows)
    if max(len(p) for chip in rows_plan for p in chip) > MAX_ROWS:
        raise ValueError("more than 16 tile rows on a core")
    ktiles, kruns = key_tiles(keys, tile_rows)
    ctiles, cruns = cache_tiles(kv_bits)
    t = {"keys": fl.per_chip(mesh, torch.from_numpy(ktiles.copy()), ttnn.bfloat16, fl.bank_config(kruns * 4)),
         "cache": fl.per_chip(mesh, torch.from_numpy(ctiles.copy()), ttnn.bfloat16, fl.bank_config(cruns * 2)),
         "region": fl.sharded_l1(mesh, geo.streamers, QC["REGION"]), "hub": fl.sharded_l1(mesh, [geo.ctrl], QH["REGION"])}
    del ktiles, ctiles
    sems = [ttnn.create_global_semaphore(mesh, bench.crs([geo.ctrl]), 0) for _ in range(2)]
    sreg, hub = t["region"].buffer_address(), t["hub"].buffer_address()
    iq = r["index_query"].reshape(fl.RING, 128).astype(np.float64)
    iq_scaled = torch.from_numpy((iq / math.sqrt(128.0)).astype(np.float32)).to(torch.bfloat16).float().numpy().astype(np.float64)
    query = r["query"].reshape(fl.RING, 6, 256).astype(np.float64)
    q_scaled = torch.from_numpy((query / 16.0).astype(np.float32)).to(torch.bfloat16).float().numpy().astype(np.float64)
    gate = r["gate"].reshape(fl.RING, 6 * 256).astype(np.float64)
    unit = np.zeros(32, np.float32)
    unit[0] = 1.0
    if not bench.MOCK:
        for c, d in enumerate(geo.device_ids):
            for core in geo.streamers:
                write(d, geo.noc[core], sreg + QC["QI"], bf16_bytes(iq_scaled.reshape(-1)))
                write(d, geo.noc[core], sreg + QC["Q"], bf16_bytes(q_scaled[c].reshape(-1)) + bf16_bytes(unit))
                write(d, geo.noc[core], sreg + QC["ONES"], bf16_bytes(np.ones(1024, np.float32)))
            write(d, geo.ctrl_noc, hub + QH["GATE"], gate_slabs(gate[c].reshape(6, 256)))
    t["f"] = strip["tensor"]
    prog = lambda: program(mesh, geo, t, sems, rows_plan, n, n if tail_rows else 0, tail_rows, cruns - 1, strip)
    rec = {"layer": layer, "position": position, "blocks": n, "tail_rows": tail_rows, "launches": []}
    views = []
    for rep in range(repeats):
        osh.guarded(mesh, lambda: ttnn.generic_op([t["keys"], t["cache"], t["f"], t["region"], t["hub"]], prog()), timeout, f"layer {layer} position {position} blocks {n}")
        if bench.MOCK:
            print("compiled", flush=True)
            return rec
        views = []
        for d in geo.device_ids:
            mhz = bench.wall_clock_mhz(d, *geo.ctrl_noc)
            s = struct.unpack("<17I", read(d, geo.ctrl_noc, hub + QH["STAMP"], 68))
            lists = [np.frombuffer(read(d, geo.ctrl_noc, hub + QH["XI"] + c * QH["XI_STRIDE"], QH["XI_STRIDE"]), np.uint16) for c in range(fl.RING)]
            views.append({"us": [((s[i + 1] - s[i]) % (1 << 32)) / mhz for i in range(13)], "key": s[14], "ties_unplaced": s[15], "placed": s[16], "lost": 0,
                          "out": np.frombuffer(read(d, geo.ctrl_noc, hub + QH["OUT"], 2560), np.float32).astype(np.float64),
                          "lists": [l[1 : 1 + int(l[0])].astype(np.int64) for l in lists],
                          "gated": ref.bf16(np.frombuffer(read(d, geo.ctrl_noc, hub + QH["RES"], 3072), np.uint16))})
        rec["launches"].append([v["us"] for v in views])
    # the scores, from the cores' arrays (the last launch)
    scores = np.full(tile_rows * 32, np.nan)
    for chip, d in enumerate(geo.device_ids):
        for j, core in enumerate(geo.streamers):
            rows = rows_plan[chip][j]
            if rows:
                bits = np.frombuffer(read(d, geo.noc[core], sreg + QC["SCORES"], 64 * len(rows)), np.uint16).reshape(len(rows), 32)
                for i, row in enumerate(rows):
                    scores[32 * row : 32 * row + 32] = ref.bf16(bits[i])
    scores = scores[:n]
    want_scores = ref.block_scores(iq_scaled * math.sqrt(128.0), keys)
    chosen = [np.sort(np.concatenate(v["lists"])) for v in views]
    mine, ties = device_rule(scores, rows_plan, K)
    kv = ref.bf16(kv_bits)
    tail = np.arange(4 * n, 4 * n + tail_rows)
    rows_sel = np.concatenate([np.concatenate([np.arange(4 * b, 4 * b + 4) for b in chosen[0]]), tail]).astype(np.int64)
    want = np.stack([ref.attention(query[c], kv[c], rows_sel).reshape(-1) / (1.0 + np.exp(-gate[c])) for c in range(fl.RING)])
    got = np.stack([v["gated"] for v in views])
    # the output projection: from the device's own gated values (float weights), and float64 all the way
    w_out = strip["weights"].out.astype(np.float64)  # [2560, 6144]
    out_dev = np.concatenate([v["out"] for v in views])
    rec.update(out_against_float64_of_device_gated=ref.compare(out_dev, w_out @ got.reshape(-1)), out_against_float64=ref.compare(out_dev, w_out @ want.reshape(-1)))
    us = np.array([l for launch in (rec["launches"][1:] or rec["launches"]) for l in launch])
    rec.update(scores_against_float64=ref.compare(scores, want_scores), chips_agree=all(np.array_equal(c, chosen[0]) for c in chosen),
               set_equals_device_rule=bool(np.array_equal(chosen[0], mine)), selected=int(len(chosen[0])), ties=ties,
               placed=[v["placed"] for v in views], lost=[v["lost"] for v in views], ties_unplaced=[v["ties_unplaced"] for v in views],
               gated_against_float64=ref.compare(got, want), total_us=float(np.median(us.sum(1))), total_us_min=float(us.sum(1).min()),
               total_us_max=float(us.sum(1).max()), phase_us=dict(zip(STAMPS, [float(v) for v in np.median(us, 0)])))
    text = ""
    if not blocks:
        todays_set = np.sort(r["block_ids"][: min(K, complete)])
        todays_gated = r["gated"].reshape(fl.RING, -1).astype(np.float64)
        rec.update(out_against_today=ref.compare(out_dev, r["output"].reshape(-1)), todays_out_against_float64=ref.compare(r["output"].reshape(-1), w_out @ np.stack(
                       [ref.attention(query[c], kv[c], np.concatenate([np.concatenate([np.arange(4 * b, 4 * b + 4) for b in todays_set]), tail])).reshape(-1)
                        / (1.0 + np.exp(-gate[c])) for c in range(fl.RING)]).reshape(-1)))
        rec.update(scores_against_today=ref.compare(scores, r["scores"][:complete]), not_in_todays=int(len(np.setdiff1d(chosen[0], todays_set))),
                   gated_against_today=ref.compare(got, todays_gated), today_against_float64=ref.compare(todays_gated, np.stack(
                       [ref.attention(query[c], kv[c], np.concatenate([np.concatenate([np.arange(4 * b, 4 * b + 4) for b in todays_set]), tail])).reshape(-1)
                        / (1.0 + np.exp(-gate[c])) for c in range(fl.RING)])))
        text = (f"; against today: scores {rec['scores_against_today']:.2e}, {rec['not_in_todays']} blocks not in today's top-k, gated attention {rec['gated_against_today']:.2e} "
                f"(today's against float64 with its own blocks {rec['today_against_float64']:.2e}), attention output {rec['out_against_today']:.2e} "
                f"(today's against float64 {rec['todays_out_against_float64']:.2e})")
    good = (rec["chips_agree"] and rec["set_equals_device_rule"] and rec["gated_against_float64"] < 3e-2 and rec["scores_against_float64"] < 2e-2
            and rec["out_against_float64_of_device_gated"] < 3e-2)
    rec["pass"] = bool(good)
    ph = rec["phase_us"]
    print(f"== {'PASS' if good else 'WRONG'} layer {layer} position {position}: {n} blocks, {rec['selected']} selected (+{tail_rows} tail rows); scores against float64 "
          f"{rec['scores_against_float64']:.2e}; the four chips agree {rec['chips_agree']}, set = the device's rule on its scores {rec['set_equals_device_rule']} "
          f"({ties['above']} above the key, {ties['equal']} equal, {ties['taken']} taken); gated attention against float64 with these blocks {rec['gated_against_float64']:.2e}; "
          f"attention output against float64 on the device's gated values {rec['out_against_float64_of_device_gated']:.2e}, against float64 all the way "
          f"{rec['out_against_float64']:.2e}{text}", flush=True)
    print(f"   {rec['total_us']:.1f} us (min {rec['total_us_min']:.1f}, max {rec['total_us_max']:.1f}): " + ", ".join(f"{name} {ph[name]:.1f}" for name in STAMPS), flush=True)
    for name, v in t.items():
        if name != "f":
            ttnn.deallocate(v)
    return rec


def load_strip(mesh, layer: int, fixed: str) -> dict:
    """A layer's output-projection weights on the mesh, bank-sharded: each streamer's two units in the order it takes them."""

    w, plan = OutWeights(layer), out_plan()
    dtype, tile = F_FORMAT[fixed]
    banks, info, T = fl.fixed_banks(w, plan)
    return {"weights": w, "plan": plan, "info": info, "dtype": dtype, "tile": tile, "layer": layer,
            "tensor": fl.per_chip(mesh, torch.from_numpy(banks), dtype, fl.bank_config(T))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--positions", default="")
    ap.add_argument("--blocks", default="0", help="comma list; 0: the captured blocks; 65536: the captured blocks repeated to 262,144 tokens")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--fixed", default="bf8", choices=("bf8", "bf16"), help="the output projection's weights on the streamers")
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
                    recs.append(run_case(mesh, geo, z, layer, position, blocks, a.repeats, a.timeout, strip))
                    if bench.MOCK:
                        break
                if bench.MOCK:
                    break
            if bench.MOCK:
                break
        if not bench.MOCK:
            (out / "qcore.json").write_text(json.dumps(recs, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            print(f"== {'ALL PASS' if all(r['pass'] for r in recs) else 'A CASE IS WRONG'}: {len(recs)} cases", flush=True)
    finally:
        bench.close_mesh(mesh)
    sys.exit(0)


if __name__ == "__main__":
    main()
