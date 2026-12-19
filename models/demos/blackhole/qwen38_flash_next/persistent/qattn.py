# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA stage 1, piece a: the attention product on the chips, on tensors captured from today's eager body
(``full.py --qsa-capture``): given today's query and today's selected rows, gather the rows from a cache in DRAM and
compute ``sum p V`` for the six heads of each chip.  kernels/qa_*.cpp; the sums over the cores and the division by
``sum e`` are done on the host here.

Checked against float64 on the same inputs (qsa_ref.py) and against today's ``sparse_sdpa`` output for them; every core's
partial sums are also compared with float64 on that core's own rows.

    python -m models.demos.blackhole.qwen38_flash_next.persistent.qattn --capture CAPTURE.npz --out DIR
"""

from __future__ import annotations

import argparse
import json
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
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

REGION = {"Q": 0, "ONES": 4096, "MASK": 8192, "STAMP": 12288, "RES": 16384}
REGION_BYTES = 24576
HUB = {"PART": 0, "GATE": 40 * 8192, "RES": 40 * 8192 + 4096, "STAMP": 40 * 8192 + 8192}  # the hub's region: a slot a core, the gate, the gated result
HUB_BYTES = 40 * 8192 + 8192 + 64
H_VG, H_VH, H_VB, H_TOK, H_OUT = range(5)
IN_CB, T_CB, Q_CB, E_CB, OUT_CB, ONES_CB, MASK_CB = range(7)
HEADS, ROWS_OUT = 6, 60
MAX_RUNS = 32  # blocks a core, at most (four groups)


def cache_tiles(kv_bits: np.ndarray) -> tuple[np.ndarray, int]:
    """One layer's cache rows for the four chips, uint16 [4, tokens, 512] -> the float32 host tensor of a bank-sharded bf16
    TILE tensor whose bytes in DRAM are: block b's four rows as one 4,096-byte run in bank b mod 8, at run b // 8; the last
    run of every bank is zeros.  -> (tensor [4, 1, 32, banks x T x 32], runs a bank)."""

    chips, tokens, width = kv_bits.shape
    blocks = -(-tokens // 4)
    runs = -(-blocks // fl.BANKS) + 1
    raw = np.zeros((chips, fl.BANKS * runs * 4, width), np.uint16)  # block b at rows 4 b .. 4 b + 3
    raw[:, :tokens] = kv_bits
    raw = raw.reshape(chips, runs, fl.BANKS, 2, 2, 2, 16, 16)  # run, bank, tile of the run, face row, face column, 16 x 16
    tiles = raw.transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(chips, fl.BANKS, runs * 2, 32, 32)  # bank, tile; rows, columns
    values = (tiles.astype(np.uint32) << 16).view(np.float32)
    return values.transpose(0, 3, 1, 2, 4).reshape(chips, 1, 32, fl.BANKS * runs * 2 * 32), runs


def assign(block_ids, tail_block: int | None, tail_rows: int, cores_by_bank) -> list[list[tuple[int, int]]]:
    """The selected blocks dealt to the streamers of their bank: per streamer (bank-major) a list of (block, valid rows); the
    tail block, whose rows after its tokens are not selected, last on its core."""

    per = [[] for _ in range(fl.S)]
    count = [0] * fl.BANKS
    for b in sorted(int(v) for v in block_ids):
        bank = b % fl.BANKS
        per[bank * fl.R + count[bank] % fl.R].append((b, 4))
        count[bank] += 1
    if tail_block is not None:
        bank = tail_block % fl.BANKS
        per[bank * fl.R + count[bank] % fl.R].append((tail_block, tail_rows))
    return per


def launch(mesh, geo, t, plan, groups_max: int, zero_run: int, hub: bool = False, dbg: int = 0):
    st = osh.merged(geo.streamers)
    ctrl = bench.crs([geo.ctrl])
    full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(geo.grid[0] - 1, geo.grid[1] - 1))])
    region = t["region"].buffer_address()
    cbs = [fp.cb_descriptor(IN_CB, ttnn.bfloat16, 2048, 16 * groups_max, st), fp.cb_descriptor(T_CB, ttnn.bfloat16, 2048, 16 * groups_max, st),
           fl.tiny_cb(Q_CB, ttnn.bfloat16, 64, 4, st), fl.tiny_cb(E_CB, ttnn.float32, 128, HEADS * groups_max, st), fl.tiny_cb(OUT_CB, ttnn.float32, 128, 16, st),
           fp.cb_descriptor(ONES_CB, ttnn.bfloat16, 2048, 1, st), fp.cb_descriptor(MASK_CB, ttnn.bfloat16, 2048, 1, st)]
    reader_rt, compute_rt, writer_rt = [], [], []
    for j, core in enumerate(geo.streamers):
        c, runs = ttnn.CoreCoord(*core), plan[j]
        groups = -(-len(runs) // 8)
        partial = int(bool(runs) and (len(runs) % 8 != 0 or runs[-1][1] < 4))
        if len(runs) > MAX_RUNS:
            raise ValueError(f"a core has {len(runs)} blocks; the argument list holds {MAX_RUNS}")
        # the same number of arguments on every launch: a cached program keeps the argument count of its first launch
        reader_rt.append((c, [j // fl.R, t["cache"].buffer_address(), region, REGION["MASK"], REGION["STAMP"], zero_run, len(runs),
                              *[(b // fl.BANKS) | (valid << 24) for b, valid in runs], *([0] * (MAX_RUNS - len(runs)))]))
        compute_rt.append((c, [groups, region, partial]))
        rows_out = (6 + (8 if dbg == 3 else 0)) * groups if dbg else ROWS_OUT
        writer_rt.append((c, [region, REGION["RES"], REGION["STAMP"], rows_out if runs else 0,
                              *([*geo.ctrl_noc, t["hub"].buffer_address() + HUB["PART"] + 8192 * j] if hub else [])]))
    out = ttnn.MeshProgramDescriptor()
    for coordinate, _node in gr_fold.line(mesh).ranks():
        kernels = [fp.reader_kernel(f"{fl.KDIR}/qa_reader.cpp", st, [IN_CB], reader_rt),
                   fp.compute_kernel(f"{fl.KDIR}/qa_compute.cpp", st, [IN_CB, T_CB, Q_CB, E_CB, OUT_CB, ONES_CB, MASK_CB, REGION["Q"], REGION["ONES"], REGION["MASK"]],
                                     compute_rt, [("DBG", str(dbg))] if dbg else [], fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True),
                   fp.writer_kernel(f"{fl.KDIR}/qa_writer.cpp", st, [OUT_CB], writer_rt, defines=[("TO_HUB", "1")] if hub else [])]
        every = list(cbs)
        if hub:
            base = t["hub"].buffer_address()
            core = ttnn.CoreCoord(*geo.ctrl)
            every += [fp.cb_descriptor(H_VG, ttnn.float32, 4096, 1, ctrl), fp.cb_descriptor(H_VH, ttnn.float32, 4096, 1, ctrl), fp.cb_descriptor(H_VB, ttnn.bfloat16, 2048, 1, ctrl),
                      fp.cb_descriptor(H_TOK, ttnn.bfloat16, 2048, 2, ctrl), fp.cb_descriptor(H_OUT, ttnn.bfloat16, 2048, 2, ctrl)]
            kernels += [fp.compute_kernel(f"{fl.KDIR}/qa_hub_compute.cpp", ctrl, [H_VG, H_VH, H_VB, H_TOK, H_OUT, HUB["PART"], HUB["GATE"]], [(core, [base, fl.S])],
                                          fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True),
                        fp.writer_kernel(f"{fl.KDIR}/qa_hub_dm.cpp", ctrl, [H_TOK, H_OUT], [(core, [base, fl.S, HUB["RES"], HUB["STAMP"]])])]
        out[ttnn.MeshCoordinateRange(coordinate, coordinate)] = fp.program_descriptor(
            kernels, cbs=every, semaphores=[fp.semaphore_descriptor(0, full)] if hub else [])
    ttnn.generic_op([t["cache"], t["region"], *([t["hub"]] if hub else [])], out)
    ttnn.synchronize_device(mesh)


def read(dev, noc, addr, n):
    return b"".join(ttnn.cluster.read_from_core(dev, *noc, addr + i, min(4096, n - i)) for i in range(0, n, 4096))


def write(dev, noc, addr, data: bytes):
    for i in range(0, len(data), 4096):
        ttnn.cluster.write_to_core(dev, *noc, addr + i, data[i : i + 4096])


def bf16_bytes(values: np.ndarray) -> bytes:
    return torch.from_numpy(np.ascontiguousarray(values, np.float32)).to(torch.bfloat16).view(torch.int16).numpy().tobytes()


def gate_slabs(gate: np.ndarray) -> bytes:
    """One chip's gate [6 x 256] as the hub's two bf16 slabs: heads 0..3, then heads 4 and 5."""

    flat = np.zeros(2048, np.float32)
    flat[:1536] = gate.reshape(-1)
    return bf16_bytes(flat)


def debug_case(mesh, geo, z, layer: int, position: int, dbg: int, out: Path) -> dict:
    """The cores' scores (dbg 1), e (2) or scores and the eight per-tile partial dot products of head 0 (3), a group, against
    float64 on each core's own rows."""

    r = ref.record(z, layer, position)
    kv_bits = z[f"L{layer}_kv_bf16"]
    kv = ref.bf16(kv_bits)
    complete = int(r["complete_blocks"])
    k = min(512, complete)
    tail_rows = (position + 1) - 4 * complete
    plan = assign(r["block_ids"][:k], complete if tail_rows else None, tail_rows, geo.cores_by_bank)
    groups_max = max(-(-len(p) // 8) for p in plan)
    tiles, runs = cache_tiles(kv_bits)
    t = {"cache": fl.per_chip(mesh, torch.from_numpy(tiles.copy()), ttnn.bfloat16, fl.bank_config(runs * 2)), "region": fl.sharded_l1(mesh, geo.streamers, REGION_BYTES)}
    region = t["region"].buffer_address()
    query = r["query"].reshape(fl.RING, HEADS, 256).astype(np.float64)
    scaled = torch.from_numpy((query / 16.0).astype(np.float32)).to(torch.bfloat16).float().numpy().astype(np.float64)
    unit = np.zeros(32, np.float32)
    unit[0] = 1.0
    for c, d in enumerate(geo.device_ids):
        for core in geo.streamers:
            write(d, geo.noc[core], region + REGION["Q"], bf16_bytes(scaled[c].reshape(-1)) + bf16_bytes(unit))
            write(d, geo.noc[core], region + REGION["ONES"], bf16_bytes(np.ones(1024, np.float32)))
            write(d, geo.noc[core], region + REGION["MASK"], bytes(2048))
    launch(mesh, geo, t, plan, groups_max, runs - 1, dbg=dbg)
    per = 6 + (8 if dbg == 3 else 0)
    worst, worst_tile, shown, finite, detail = 0.0, 0.0, 0, True, ""
    for c, d in enumerate(geo.device_ids):
        for j, core in enumerate(geo.streamers):
            if not plan[j]:
                continue
            groups = -(-len(plan[j]) // 8)
            rows = np.frombuffer(read(d, geo.noc[core], region + REGION["RES"], per * groups * 128), np.float32).reshape(groups, per, 32).astype(np.float64)
            finite = finite and bool(np.isfinite(rows).all())
            for g in range(groups):
                tokens = np.concatenate([np.arange(4 * b, 4 * b + 4) for b, _ in plan[j][8 * g : 8 * g + 8]])
                valid = np.concatenate([np.arange(4) < v for _, v in plan[j][8 * g : 8 * g + 8]])
                kk = kv[c][tokens, 256:]
                want = scaled[c] @ kk.T  # [6, rows of the group]
                if dbg == 2:
                    want = np.exp(want)
                n = len(tokens)
                got = rows[g, :6, :n]
                err = ref.compare(got[:, valid], want[:, valid])
                if err > worst:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        diff = np.abs(np.log(np.maximum(got, 1e-300)) - np.log(np.maximum(want, 1e-300))) if dbg == 2 else np.abs(got - want)
                    diff[:, ~valid] = 0.0
                    hh, rr = np.unravel_index(int(np.argmax(diff)), diff.shape)
                    detail = (f"chip {c} core {j} group {g} of {groups} ({len(plan[j])} blocks, last valid rows {plan[j][-1][1]}): largest "
                              f"{'log' if dbg == 2 else 'score'} difference {diff.max():.3f} at head {hh} row {rr} (token {tokens[rr]}); got {got[hh, rr]:.5g} want {want[hh, rr]:.5g}; "
                              f"row {rr} over the heads got {np.array2string(got[:, rr], precision=4)} want {np.array2string(want[:, rr], precision=4)}; "
                              f"differences over 0.05 at rows {sorted(set(np.nonzero(diff > 0.05)[1].tolist()))}")
                worst = max(worst, err)
                if dbg == 3:
                    parts = np.stack([scaled[c][0, 32 * t_ : 32 * t_ + 32] @ kk[:, 32 * t_ : 32 * t_ + 32].T for t_ in range(8)])
                    worst_tile = max(worst_tile, ref.compare(rows[g, 6:, :n][:, valid], parts[:, valid]))
                if shown < 2 and (err > 2e-2 or shown == 0):
                    shown += 1
                    print(f"   chip {c} core {j} group {g}: {n} rows, rms {err:.2e}; got head 0 {np.array2string(got[0, :6], precision=3)}, want {np.array2string(want[0, :6], precision=3)}; "
                          f"masked rows got {np.array2string(rows[g, 0, :n][~valid][:4], precision=3)}", flush=True)
                    if dbg == 3:
                        print(f"      head 0's eight per-tile products at row 0: got {np.array2string(rows[g, 6:, 0], precision=3)}, want {np.array2string(parts[:, 0], precision=3)}", flush=True)
    print("   worst group: " + detail, flush=True)
    what = {1: "scores", 2: "e", 3: "scores"}[dbg]
    print(f"== debug layer {layer} position {position}: the cores' {what} against float64 on their own rows, worst group rms {worst:.2e}"
          + (f"; per-tile products worst {worst_tile:.2e}" if dbg == 3 else "") + f"; all finite: {finite}", flush=True)
    for v in t.values():
        ttnn.deallocate(v)
    return {"layer": layer, "position": position, "dbg": dbg, "worst": worst, "finite": finite, "pass": worst < 2e-2}


def run_case(mesh, geo, z, layer: int, position: int, repeats: int, out: Path, hub: bool = False) -> dict:
    r = ref.record(z, layer, position)
    kv_bits = z[f"L{layer}_kv_bf16"]
    kv = ref.bf16(kv_bits)
    complete = int(r["complete_blocks"])
    k = min(512, complete)
    tail_rows = (position + 1) - 4 * complete
    plan = assign(r["block_ids"][:k], complete if tail_rows else None, tail_rows, geo.cores_by_bank)
    groups_max = max(-(-len(p) // 8) for p in plan)
    tiles, runs = cache_tiles(kv_bits)
    t = {"cache": fl.per_chip(mesh, torch.from_numpy(tiles.copy()), ttnn.bfloat16, fl.bank_config(runs * 2)),
         "region": fl.sharded_l1(mesh, geo.streamers, REGION_BYTES)}
    if hub:
        t["hub"] = fl.sharded_l1(mesh, [geo.ctrl], HUB_BYTES)
    region = t["region"].buffer_address()
    query = r["query"].reshape(fl.RING, HEADS, 256).astype(np.float64)
    scaled = torch.from_numpy((query / 16.0).astype(np.float32)).to(torch.bfloat16).float().numpy().astype(np.float64)  # what the cores are given
    unit = np.zeros(32, np.float32)
    unit[0] = 1.0
    if not bench.MOCK:
        for c, d in enumerate(geo.device_ids):
            q_bytes = bf16_bytes(scaled[c].reshape(-1)) + bf16_bytes(unit)
            for core in geo.streamers:
                write(d, geo.noc[core], region + REGION["Q"], q_bytes)
                write(d, geo.noc[core], region + REGION["ONES"], bf16_bytes(np.ones(1024, np.float32)))
                write(d, geo.noc[core], region + REGION["MASK"], bytes(2048))
            if hub:
                write(d, geo.ctrl_noc, t["hub"].buffer_address() + HUB["GATE"], gate_slabs(r["gate"].reshape(fl.RING, HEADS, 256)[c]))
    rec = {"layer": layer, "position": position, "complete_blocks": complete, "blocks": k, "tail_rows": tail_rows, "groups_max": groups_max,
           "blocks_a_core": [len(p) for p in plan], "launches": []}
    rows_of = [np.concatenate([np.arange(4 * b, 4 * b + valid) for b, valid in p]) if p else np.zeros(0, np.int64) for p in plan]
    total = None
    gated_dev, hub_us = None, []
    for rep in range(repeats):
        launch(mesh, geo, t, plan, groups_max, runs - 1, hub)
        if bench.MOCK:
            print("compiled", flush=True)
            break
        if hub:  # the hubs' gated values, and their stamps: start, every core's rows in, gated values out
            gated_dev = []
            for d in geo.device_ids:
                mhz = bench.wall_clock_mhz(d, *geo.ctrl_noc)
                s = struct.unpack("<3I", read(d, geo.ctrl_noc, t["hub"].buffer_address() + HUB["STAMP"], 12))
                hub_us.append([((s[1] - s[0]) % (1 << 32)) / mhz, ((s[2] - s[1]) % (1 << 32)) / mhz])
                gated_dev.append(ref.bf16(np.frombuffer(read(d, geo.ctrl_noc, t["hub"].buffer_address() + HUB["RES"], 3072), np.uint16)))
            continue
        per_chip, worst_core, spans = [], 0.0, []
        for c, d in enumerate(geo.device_ids):
            mhz = bench.wall_clock_mhz(d, *geo.ctrl_noc)
            u, zsum = np.zeros((HEADS, 256)), np.zeros(HEADS)
            starts, ends = [], []
            for j, core in enumerate(geo.streamers):
                s = struct.unpack("<4I", read(d, geo.noc[core], region + REGION["STAMP"], 16))
                starts.append(s[0])
                if not plan[j]:
                    continue
                ends.append(s[2])
                rows = np.frombuffer(read(d, geo.noc[core], region + REGION["RES"], ROWS_OUT * 128), np.float32).reshape(ROWS_OUT, 32).astype(np.float64)
                cu, cz = rows[:48].reshape(HEADS, 256), rows[48:].reshape(HEADS, 2, 32)
                # this core alone, in float64 on its own rows
                kk, vv = kv[c][rows_of[j], 256:], kv[c][rows_of[j], :256]
                e = np.exp(scaled[c] @ kk.T)
                worst_core = max(worst_core, ref.compare(cu, e @ vv), ref.compare(cz[:, 0, 0], e.sum(1)), float(np.abs(cz - cz[:, :1, :1]).max() / np.abs(cz).max()))
                u += cu
                zsum += cz[:, 0, 0]
            per_chip.append(u / zsum[:, None])
            rel = lambda v: ((np.array(v, np.int64) - starts[0] + (1 << 31)) % (1 << 32)) - (1 << 31)
            spans.append(float(rel(ends).max() - rel(starts).min()) / mhz)
        total = np.stack(per_chip)
        rec["launches"].append({"us": spans, "worst_core_partial_rms": worst_core})
    if bench.MOCK:
        return rec
    rows = np.concatenate(rows_of)
    want = np.stack([ref.attention(query[c], kv[c], np.sort(rows)) for c in range(fl.RING)])
    todays = r["sdpa"].reshape(fl.RING, -1, 256)[:, :HEADS].astype(np.float64)
    if hub:
        gate = r["gate"].reshape(fl.RING, HEADS * 256).astype(np.float64)
        want_gated = want.reshape(fl.RING, -1) / (1.0 + np.exp(-gate))
        todays_gated = r["gated"].reshape(fl.RING, -1).astype(np.float64)
        mine = np.stack(gated_dev)
        t_us = np.array(hub_us[fl.RING :] or hub_us)
        rec.update(rows=int(len(rows)), gated_against_float64=ref.compare(mine, want_gated), gated_against_today=ref.compare(mine, todays_gated),
                   today_against_float64=ref.compare(todays_gated, want_gated), cores_us=float(np.median(t_us[:, 0])), hub_us=float(np.median(t_us[:, 1])),
                   total_us=float(np.median(t_us.sum(1))), total_us_min=float(t_us.sum(1).min()), total_us_max=float(t_us.sum(1).max()))
        good = rec["gated_against_float64"] < 3e-2
        rec["pass"] = bool(good)
        print(f"== {'PASS' if good else 'WRONG'} layer {layer} position {position}, with the hub: {len(rows)} rows; gated attention against float64 {rec['gated_against_float64']:.2e}, "
              f"against today's {rec['gated_against_today']:.2e} (today against float64 {rec['today_against_float64']:.2e}); {rec['total_us']:.1f} us (min {rec['total_us_min']:.1f}, "
              f"max {rec['total_us_max']:.1f}): every core's rows in at {rec['cores_us']:.1f}, then the hub's sums, division and gate {rec['hub_us']:.1f}", flush=True)
        for v in t.values():
            ttnn.deallocate(v)
        return rec
    us = [v for l in rec["launches"][1:] for v in l["us"]] or [v for l in rec["launches"] for v in l["us"]]
    rec.update(rows=int(len(rows)), against_float64=ref.compare(total, want), against_today=ref.compare(total, todays), today_against_float64=ref.compare(todays, want),
               worst_core_partial_rms=max(l["worst_core_partial_rms"] for l in rec["launches"]), us_median=float(np.median(us)), us_min=float(min(us)), us_max=float(max(us)))
    good = rec["against_float64"] < 3e-2 and rec["worst_core_partial_rms"] < 3e-2
    print(f"== {'PASS' if good else 'WRONG'} layer {layer} position {position}: {len(rows)} rows ({k} blocks, {tail_rows} tail) on 40 cores a chip, at most {max(rec['blocks_a_core'])} blocks "
          f"({groups_max} groups) a core; sum p V against float64 {rec['against_float64']:.2e}, against today's sparse_sdpa {rec['against_today']:.2e} (today against float64 "
          f"{rec['today_against_float64']:.2e}); worst core's partial sums {rec['worst_core_partial_rms']:.2e}; {rec['us_median']:.1f} us (min {rec['us_min']:.1f}, max {rec['us_max']:.1f}) "
          f"from the first read to the last core's last row", flush=True)
    rec["pass"] = bool(good)
    if not good:
        np.savez(out / f"dbg-L{layer}-p{position}.npz", total=total, want=want, todays=todays)
    for v in t.values():
        ttnn.deallocate(v)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--positions", default="", help="comma list; default every captured position")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--hub", action="store_true", help="the cores send their partial sums to the hub, which sums, divides and gates")
    ap.add_argument("--dbg", type=int, default=0, help="1: the cores' scores; 2: their e; 3: scores and head 0's per-tile products")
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
            for position in [int(v) for v in a.positions.split(",")] if a.positions else ref.positions(z, layer):
                recs.append(debug_case(mesh, geo, z, layer, position, a.dbg, out) if a.dbg and not bench.MOCK else run_case(mesh, geo, z, layer, position, a.repeats, out, a.hub))
                if bench.MOCK:
                    break
            if bench.MOCK:
                break
        if not bench.MOCK:
            (out / "qattn.json").write_text(json.dumps(recs, indent=1))
            print(f"== {'ALL PASS' if all(r['pass'] for r in recs) else 'A CASE IS WRONG'}: {len(recs)} cases", flush=True)
    finally:
        bench.close_mesh(mesh)
    sys.exit(0)


if __name__ == "__main__":
    main()
