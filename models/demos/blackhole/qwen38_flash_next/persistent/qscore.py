# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA stage 1, piece c: index scoring on the chips, on tensors captured from today's eager body: every chip scores a
quarter of the block-key tile rows (tile row r on chip r mod 4) with all four heads' queries.  kernels/qs_*.cpp.

Checked against float64 on the same inputs and against the scores today's path gave its top-k.  ``--blocks N`` repeats
the captured keys to N blocks for the timing of a larger context (65,536 blocks is 262,144 tokens).

    python -m models.demos.blackhole.qwen38_flash_next.persistent.qscore --capture CAPTURE.npz --out DIR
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
from models.demos.blackhole.qwen38_flash_next.persistent.qattn import bf16_bytes, read, write
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

REGION = {"Q": 0, "STAMP": 2048, "SCORES": 4096}
K_CB, Q_CB, OUT_CB = range(3)
MAX_ROWS = 16  # tile rows a core, at most; every launch passes this many row arguments (a cached program keeps its first count)


def plan_rows(tile_rows: int) -> list[list[list[int]]]:
    """Per chip, per streamer (bank-major): the tile rows it scores.  Tile row r is chip r mod 4's; the chip's i-th row is in
    bank i mod 8 at run i // 8, and goes to that bank's streamers in turn."""

    plan = [[[] for _ in range(fl.S)] for _ in range(fl.RING)]
    for r in range(tile_rows):
        chip, i = r % fl.RING, r // fl.RING
        bank, run = i % fl.BANKS, i // fl.BANKS
        plan[chip][bank * fl.R + run % fl.R].append(r)
    return plan


def key_tiles(keys: np.ndarray, tile_rows: int) -> tuple[np.ndarray, int]:
    """float [blocks, 128] -> the host tensor of a bank-sharded bf16 TILE tensor a chip: chip c's i-th tile row (four tiles)
    in bank i mod 8 at run i // 8.  -> ([4, 1, 32, banks x T x 32], runs a bank)."""

    padded = np.zeros((tile_rows * 32, 128), np.float32)
    padded[: len(keys)] = keys
    rows = padded.reshape(tile_rows, 32, 4, 32).transpose(0, 2, 1, 3)  # tile row, tile, 32 blocks, 32 dims
    per_chip = -(-tile_rows // fl.RING)
    runs = -(-per_chip // fl.BANKS)
    out = np.zeros((fl.RING, fl.BANKS, runs * 4, 32, 32), np.float32)
    for r in range(tile_rows):
        chip, i = r % fl.RING, r // fl.RING
        out[chip, i % fl.BANKS, (i // fl.BANKS) * 4 : (i // fl.BANKS) * 4 + 4] = rows[r]
    return out.transpose(0, 3, 1, 2, 4).reshape(fl.RING, 1, 32, fl.BANKS * runs * 4 * 32), runs


def launch(mesh, geo, t, plan, rows_max: int):
    st = osh.merged(geo.streamers)
    region = t["region"].buffer_address()
    cbs = [fp.cb_descriptor(K_CB, ttnn.bfloat16, 2048, 8, st), fl.tiny_cb(Q_CB, ttnn.bfloat16, 64, 4, st), fl.tiny_cb(OUT_CB, ttnn.float32, 128, 8, st)]
    out = ttnn.MeshProgramDescriptor()
    for chip, (coordinate, _node) in enumerate(gr_fold.line(mesh).ranks()):
        dm_rt, compute_rt = [], []
        for j, core in enumerate(geo.streamers):
            rows = plan[chip][j]
            if len(rows) > MAX_ROWS:
                raise ValueError(f"a core has {len(rows)} tile rows; the argument list holds {MAX_ROWS}")
            dm_rt.append((ttnn.CoreCoord(*core), [j // fl.R, t["keys"].buffer_address(), region, REGION["SCORES"], REGION["STAMP"], len(rows),
                                                  *[(r // fl.RING) // fl.BANKS for r in rows], *([0] * (MAX_ROWS - len(rows)))]))
            compute_rt.append((ttnn.CoreCoord(*core), [len(rows), region]))
        kernels = [fp.reader_kernel(f"{fl.KDIR}/qs_dm.cpp", st, [K_CB, OUT_CB], dm_rt, defines=[("QS_READER", "1")]),
                   fp.compute_kernel(f"{fl.KDIR}/qs_compute.cpp", st, [K_CB, Q_CB, OUT_CB, REGION["Q"]], compute_rt, fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True,
                                     dst_full_sync=True),
                   fp.writer_kernel(f"{fl.KDIR}/qs_dm.cpp", st, [K_CB, OUT_CB], dm_rt)]
        out[ttnn.MeshCoordinateRange(coordinate, coordinate)] = fp.program_descriptor(kernels, cbs=cbs, semaphores=[])
    ttnn.generic_op([t["keys"], t["region"]], out)
    ttnn.synchronize_device(mesh)


def run_case(mesh, geo, z, layer: int, position: int, blocks: int, repeats: int) -> dict:
    r = ref.record(z, layer, position)
    complete = int(r["complete_blocks"])
    keys = ref.bf16(z[f"L{layer}_block_keys_bf16"])[:complete]
    reps = -(-blocks // complete) if blocks else 1
    keys = np.tile(keys, (reps, 1))[: blocks or complete]  # a larger context: the captured keys again and again
    n = len(keys)
    tile_rows = -(-n // 32)
    plan = plan_rows(tile_rows)
    rows_max = max(len(p) for chip in plan for p in chip)
    tiles, runs = key_tiles(keys, tile_rows)
    region_bytes = -(-(REGION["SCORES"] + rows_max * 64) // 4096) * 4096
    t = {"keys": fl.per_chip(mesh, torch.from_numpy(tiles.copy()), ttnn.bfloat16, fl.bank_config(runs * 4)),
         "region": fl.sharded_l1(mesh, geo.streamers, region_bytes)}
    region = t["region"].buffer_address()
    iq = r["index_query"].reshape(fl.RING, 128).astype(np.float64)
    scaled = torch.from_numpy((iq / math.sqrt(128.0)).astype(np.float32)).to(torch.bfloat16).float().numpy().astype(np.float64)
    rec = {"layer": layer, "position": position, "blocks": n, "tile_rows": tile_rows, "rows_a_core_max": rows_max, "launches": []}
    got = np.zeros(tile_rows * 32)
    for rep in range(repeats):
        if not bench.MOCK and rep == 0:
            for d in geo.device_ids:
                for core in geo.streamers:
                    write(d, geo.noc[core], region + REGION["Q"], bf16_bytes(scaled.reshape(-1)))
        launch(mesh, geo, t, plan, rows_max)
        if bench.MOCK:
            print("compiled", flush=True)
            return rec
        spans = []
        for chip, d in enumerate(geo.device_ids):
            mhz = bench.wall_clock_mhz(d, *geo.ctrl_noc)
            starts, ends = [], []
            for j, core in enumerate(geo.streamers):
                s = struct.unpack("<4I", read(d, geo.noc[core], region + REGION["STAMP"], 16))
                starts.append(s[0])
                rows = plan[chip][j]
                if not rows:
                    continue
                ends.append(s[2])
                bits = np.frombuffer(read(d, geo.noc[core], region + REGION["SCORES"], 64 * len(rows)), np.uint16).reshape(len(rows), 32)
                for i, row in enumerate(rows):
                    got[row * 32 : row * 32 + 32] = ref.bf16(bits[i])
            rel = lambda v: ((np.array(v, np.int64) - starts[0] + (1 << 31)) % (1 << 32)) - (1 << 31)
            spans.append(float(rel(ends).max() - rel(starts).min()) / mhz)
        rec["launches"].append(spans)
    want = ref.block_scores(scaled * math.sqrt(128.0), keys)
    us = [v for l in rec["launches"][1:] for v in l] or [v for l in rec["launches"] for v in l]
    rec.update(against_float64=ref.compare(got[:n], want), us_median=float(np.median(us)), us_min=float(min(us)), us_max=float(max(us)))
    text = ""
    if not blocks:
        todays = r["scores"][:complete].astype(np.float64)
        k = min(512, complete)
        mine_set, ties = ref.lowest_index_select(ref.to_bf16(got[:n]), k)
        today_set = np.sort(r["block_ids"][:k])
        rec.update(against_today=ref.compare(got[:n], todays), today_against_float64=ref.compare(todays, want), equal_to_todays_bits=int((ref.to_bf16(got[:n]) == todays).sum()),
                   selected_not_in_todays=int(len(np.setdiff1d(mine_set, today_set))), ties=ties)
        text = (f", against today's scores {rec['against_today']:.2e} (today against float64 {rec['today_against_float64']:.2e}; {rec['equal_to_todays_bits']} of {n} equal bit for bit); "
                f"the 512 best of these scores (lowest block first among equals) differ from today's selection in {rec['selected_not_in_todays']} blocks")
    good = rec["against_float64"] < 2e-2
    rec["pass"] = bool(good)
    print(f"== {'PASS' if good else 'WRONG'} layer {layer} position {position}: {n} blocks, {tile_rows} tile rows, at most {rows_max} a core; scores against float64 "
          f"{rec['against_float64']:.2e}{text}; {rec['us_median']:.1f} us (min {rec['us_min']:.1f}, max {rec['us_max']:.1f}) from the first read to the last score", flush=True)
    for v in t.values():
        ttnn.deallocate(v)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--positions", default="")
    ap.add_argument("--blocks", default="0", help="comma list; 0: the captured blocks")
    ap.add_argument("--repeats", type=int, default=5)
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
                for blocks in [int(v) for v in a.blocks.split(",")]:
                    recs.append(run_case(mesh, geo, z, layer, position, blocks, a.repeats))
                    if bench.MOCK:
                        break
                if bench.MOCK:
                    break
            if bench.MOCK:
                break
        if not bench.MOCK:
            (out / "qscore.json").write_text(json.dumps(recs, indent=1))
            print(f"== {'ALL PASS' if all(r['pass'] for r in recs) else 'A CASE IS WRONG'}: {len(recs)} cases", flush=True)
    finally:
        bench.close_mesh(mesh)
    sys.exit(0)


if __name__ == "__main__":
    main()
