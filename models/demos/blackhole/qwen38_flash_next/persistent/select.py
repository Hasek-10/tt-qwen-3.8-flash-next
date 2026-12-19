# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA measurement B: the block selection alone, as an exact radix select on the cores (kernels/sel_*.cpp).

A case is N block scores (BF16), K to choose and P scan cores; core j holds the j-th ascending slice of the blocks.  Every
chip runs the same case.  The chosen set is read back from the cores and compared with
  * the same rule on the host (every block above the K-th key; of the blocks equal to it, the lowest numbers);
  * ``torch.topk`` of the same scores, the rule of reference.py::qsa_selected_token_mask;
  * today's ``topk_large_indices`` output for those scores, when the capture holds it.
Times are the hub's wall clock stamps: start, after each of the four rounds, after the emit.

    python -m models.demos.blackhole.qwen38_flash_next.persistent.select --out DIR [--scores captured.npz]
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
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

SLOT_BYTES = 24576
OFF = {"STAMP": 256, "RES": 384, "KEYS": 4096}
ROUNDS = 4


def bf16_bits(scores: np.ndarray) -> np.ndarray:
    """The BF16 bit patterns of float scores (rounded to BF16 the way torch does)."""

    t = torch.from_numpy(np.asarray(scores, np.float32)).to(torch.bfloat16).float().numpy()
    return (t.view(np.uint32) >> 16).astype(np.uint16)


def keys_of(bits: np.ndarray) -> np.ndarray:
    b = bits.astype(np.uint32)
    return np.where(b & 0x8000, ~b & 0xFFFF, b | 0x8000).astype(np.uint32)


def host_select(bits: np.ndarray, k: int) -> dict:
    """The kernels' rule on the host, two ways: the radix rounds, and a sort by (key descending, block ascending)."""

    key = keys_of(bits)
    need, prefix = k, 0
    for r in range(ROUNDS):
        shift = 12 - 4 * r
        live = key[(key >> (shift + 4)) == prefix]
        hist = np.bincount((live >> shift) & 15, minlength=16)
        above, chosen = 0, 0
        for b in range(15, -1, -1):
            if above + hist[b] >= need:
                chosen = b
                break
            above += int(hist[b])
        need -= above
        prefix = (prefix << 4) | chosen
    ties = np.flatnonzero(key == prefix)[:need]
    radix = np.sort(np.concatenate([np.flatnonzero(key > prefix), ties]))
    order = np.lexsort((np.arange(len(key)), -key.astype(np.int64)))[:k]
    return {"set": radix, "sorted_agrees": bool(np.array_equal(radix, np.sort(order))), "key": int(prefix), "ties_taken": int(len(ties)),
            "ties_at_key": int((key == prefix).sum()), "above": int((key > prefix).sum())}


def slices(n: int, p: int) -> list[tuple[int, int]]:
    """(first block, blocks) of each of p cores: ascending, as even as they come."""

    q, r = divmod(n, p)
    out, at = [], 0
    for j in range(p):
        c = q + (1 if j < r else 0)
        out.append((at, c))
        at += c
    return out


def launch(mesh, geo, t, cores, parts, k: int):
    full = bench.crs([geo.ctrl, *cores])
    rects = []
    for x0, y0, x1, y1, dests, loop in geo.rects:
        rects += [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]
    slot = t["slot"].buffer_address()
    out = ttnn.MeshProgramDescriptor()
    for coordinate, _node in gr_fold.line(mesh).ranks():
        hub = fp.writer_kernel(f"{fl.KDIR}/sel_hub.cpp", bench.crs([geo.ctrl]), [], [(ttnn.CoreCoord(*geo.ctrl), [slot, len(cores), k, len(geo.rects), *rects])])
        scan = fp.writer_kernel(f"{fl.KDIR}/sel_scan.cpp", bench.crs(cores), [],
                                [(ttnn.CoreCoord(*c), [slot, *geo.ctrl_noc, j, parts[j][1], parts[j][0], len(cores)]) for j, c in enumerate(cores)])
        out[ttnn.MeshCoordinateRange(coordinate, coordinate)] = fp.program_descriptor([hub, scan], cbs=[], semaphores=[fp.semaphore_descriptor(0, full)])
    ttnn.generic_op([t["slot"], t["out"]], out)
    ttnn.synchronize_device(mesh)


def read(dev, noc, addr, n):
    return b"".join(ttnn.cluster.read_from_core(dev, *noc, addr + i, min(4096, n - i)) for i in range(0, n, 4096))


def run_case(mesh, geo, t, name: str, bits: np.ndarray, k: int, p: int, repeats: int, extra: dict) -> dict:
    cores, parts = geo.streamers[:p], slices(len(bits), p)
    slot = t["slot"].buffer_address()
    if max(c for _, c in parts) > 2048 or len(bits) > 65536 or p > 56:
        raise ValueError("a core holds at most 2,048 scores, a chip at most 65,536 (block numbers are 16 bits), on at most 56 cores")
    for d in geo.device_ids:
        for (first, count), c in zip(parts, cores):
            data = bits[first : first + count].tobytes()
            for i in range(0, len(data), 4096):
                ttnn.cluster.write_to_core(d, *geo.noc[c], slot + OFF["KEYS"] + i, data[i : i + 4096])
    want = host_select(bits, k)
    times, sets_ok, hub_words = [], True, None
    for _ in range(repeats):
        launch(mesh, geo, t, cores, parts, k)
        for d in geo.device_ids:
            mhz = bench.wall_clock_mhz(d, *geo.ctrl_noc)
            s = struct.unpack("<8I", read(d, geo.ctrl_noc, slot + OFF["STAMP"], 32))
            times.append([((s[i + 1] - s[i]) % (1 << 32)) / mhz for i in range(ROUNDS + 1)])
            hub_words = (s[ROUNDS + 2], s[ROUNDS + 3])
            got = []
            for c in cores:
                n = struct.unpack("<I", read(d, geo.noc[c], slot + OFF["RES"], 4))[0]
                got.append(np.frombuffer(read(d, geo.noc[c], slot + OFF["RES"] + 64, 2 * n), np.uint16) if n else np.zeros(0, np.uint16))
            got = np.sort(np.concatenate(got).astype(np.int64))
            sets_ok = sets_ok and np.array_equal(got, want["set"]) and hub_words == (want["key"], max(0, k - len(bits)))  # fewer scores than K: all
    tm = np.array(times[len(geo.device_ids) :])  # the first launch compiles
    scores = torch.from_numpy((bits.astype(np.uint32) << 16).view(np.float32).copy())
    topk = np.sort(scores.topk(min(k, len(bits))).indices.numpy())
    rec = {"case": name, "n": int(len(bits)), "k": k, "cores": p, "set_equals_host_rule": bool(sets_ok), "host_sorted_agrees": want["sorted_agrees"],
           "key": want["key"], "above_key": want["above"], "ties_at_key": want["ties_at_key"], "ties_taken": want["ties_taken"],
           "differs_from_torch_topk": int(len(np.setdiff1d(want["set"], topk))),
           "torch_topk_differences_all_at_key": bool(np.all(keys_of(bits)[np.setxor1d(want["set"], topk)] == want["key"])),
           "total_us_median": float(np.median(tm.sum(1))), "total_us_min": float(tm.sum(1).min()), "total_us_max": float(tm.sum(1).max()),
           "phase_us_median": [float(v) for v in np.median(tm, 0)], "launch_times_us": times}
    for label, ids in extra.items():  # today's device top-k for the same scores
        ids = np.sort(np.asarray(ids, np.int64))
        diff = np.setxor1d(want["set"], ids)
        rec[f"differs_from_{label}"] = int(len(np.setdiff1d(want["set"], ids)))
        rec[f"{label}_differences_all_at_key"] = bool(np.all(keys_of(bits)[diff[diff < len(bits)]] == want["key"])) and bool(np.all(diff < len(bits)))
    ph = rec["phase_us_median"]
    print(f"== {name}: top {k} of {len(bits)} on {p} core(s): {'SAME SET as the host rule' if sets_ok else 'WRONG SET'}; key {want['key']:#06x} with {want['above']} above, "
          f"{want['ties_at_key']} equal ({want['ties_taken']} taken); differs from torch.topk in {rec['differs_from_torch_topk']} blocks"
          f"{' (all ties at the key)' if rec['differs_from_torch_topk'] and rec['torch_topk_differences_all_at_key'] else ''}"
          + "".join(f"; from {label} in {rec[f'differs_from_{label}']}" + (" (all ties at the key)" if rec[f"differs_from_{label}"] and rec[f"{label}_differences_all_at_key"] else "")
                    for label in extra)
          + f"; {rec['total_us_median']:.1f} us (min {rec['total_us_min']:.1f}, max {rec['total_us_max']:.1f}): rounds "
          + ", ".join(f"{v:.1f}" for v in ph[:ROUNDS]) + f", emit {ph[ROUNDS]:.1f}", flush=True)
    return rec


def synthetic(n: int, seed: int, step: float) -> np.ndarray:
    """Scores shaped like the indexer's: a sum of four rectified products, quantised to ``step`` so that many tie."""

    g = np.random.default_rng(seed)
    s = np.maximum(g.normal(0.0, 1.0, (n, 4)), 0.0).sum(1) / np.sqrt(128.0) * 8.0
    return bf16_bits(np.round(s / step) * step if step else s)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores", default="", help="an .npz from full.py --capture-scores: scores_L, today_L per QSA layer L")
    ap.add_argument("--repeats", type=int, default=9)
    a = ap.parse_args(argv)
    bench.require_clone_ttnn()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = []  # (name, bits, k, cores, today's ids or None)
    if a.scores:
        z = np.load(a.scores)
        layers = sorted(int(n.split("_")[1]) for n in z.files if n.startswith("scores_"))
        for l in layers:
            bits = bf16_bits(z[f"scores_{l}"][: int(z["complete"])])
            for p in (40,) if l != layers[0] else (40, 8, 1):
                cases.append((f"layer {l} at {int(z['position'])} tokens", bits, 512, p, {"todays_topk": z[f"today_{l}"]} if f"today_{l}" in z.files else {}))
        # what production's top-k is given at this position with 262,144 tokens allocated: 65,536 scores, the incomplete blocks masked
        masked = np.full(65536, -3.3895313892515355e38, np.float32)
        masked[: int(z["complete"])] = z[f"scores_{layers[0]}"][: int(z["complete"])]
        cases.append((f"layer {layers[0]} as production ranks it: 65536 scores, {int(z['complete'])} real and the rest masked", bf16_bits(masked), 512, 40,
                      {"todays_topk": z[f"today_{layers[0]}"]} if f"today_{layers[0]}" in z.files else {}))
        cases.append(("100 real scores, K 512 (fewer scores than K)", bf16_bits(z[f"scores_{layers[0]}"][:100]), 512, 40, {}))
        every = np.concatenate([bf16_bits(z[f"scores_{l}"][: int(z["complete"])]) for l in layers])
        for n in (8192, 16384, 65536):
            tiled = np.tile(every, -(-n // len(every)))[:n]
            what = f"{n} valid scores: the {len(layers)} layers' {len(every)} captured, end to end" + (", repeated" if n > len(every) else "")
            for p in (40, 8) if n < 65536 else (40,):
                if n // p <= 2048:
                    cases.append((what, tiled, 512, p, {}))
    else:
        for n, k, p, step in ((2048, 512, 40, 0.05), (2048, 512, 8, 0.05), (2048, 512, 1, 0.05), (2048, 512, 40, 0.0), (16384, 512, 40, 0.05), (16384, 512, 8, 0.0),
                              (600, 512, 40, 0.05), (512, 512, 40, 0.05), (100, 512, 40, 0.05), (65536, 512, 40, 0.01), (65536, 512, 40, 1000.0), (2048, 1, 40, 0.5), (2048, 2047, 40, 0.5)):
            cases.append((f"synthetic step {step}", synthetic(n, 7 + n + p, step), k, p, {}))
    mesh = bench.open_mesh()
    recs = []
    try:
        geo = bench.geometry(mesh, fl.R)
        t = {"slot": fl.sharded_l1(mesh, [geo.ctrl, *geo.streamers], SLOT_BYTES), "out": fl.sharded_l1(mesh, [geo.ctrl], 64)}
        for name, bits, k, p, extra in cases:
            if bench.MOCK:
                launch(mesh, geo, t, geo.streamers[:p], slices(len(bits), p), k)
                print("compiled", flush=True)
                break
            recs.append(run_case(mesh, geo, t, name, bits, k, p, a.repeats, extra))
        if recs:
            (out / "select.json").write_text(json.dumps(recs, indent=1))
            print(f"== {'ALL SETS RIGHT' if all(r['set_equals_host_rule'] and r['host_sorted_agrees'] for r in recs) else 'A SET IS WRONG'}: {len(recs)} cases", flush=True)
    finally:
        bench.close_mesh(mesh)
    sys.exit(0)


if __name__ == "__main__":
    main()
