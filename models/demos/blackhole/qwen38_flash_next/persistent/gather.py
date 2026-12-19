# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA measurement A: how long a sparse attention's K/V gather takes as scattered reads from a 268 MB DRAM buffer a chip.

Two access patterns, each from 1, 8 and 40 cores a chip (the streamers; a core reads from its own DRAM bank, the single
core from the banks in turn):
  runs   512 reads of 4,096 bytes: a block's four rows as one read (a layout this design could choose)
  rows   2,048 reads of 1,024 bytes: one row a read (today's row-major cache keeps a block's rows in four banks)
The time is from the first core's first read to the last core's last landing, on each chip's own wall clock.

    python -m models.demos.blackhole.qwen38_flash_next.persistent.gather --out DIR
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

TILES_A_BANK = 16384  # 33.5 MB a bank, 268 MB a chip: one QSA layer's K/V cache at a 256K context
LAND_BYTES = 65536


def launch(mesh, geo, t, cores, reads: int, size: int, depth: int, banks: int, seed: int):
    shard_bytes = TILES_A_BANK * 2048
    out = ttnn.MeshProgramDescriptor()
    for rank, (coordinate, _node) in enumerate(gr_fold.line(mesh).ranks()):
        rt = [(ttnn.CoreCoord(*c), [geo.streamers.index(c) // fl.R, t["cache"].buffer_address(), shard_bytes // size, reads, size, depth,
                                    seed + 977 * i + 131 * rank, t["stamp"].buffer_address(), t["land"].buffer_address(), LAND_BYTES, banks])
              for i, c in enumerate(cores)]
        kernel = fp.reader_kernel(f"{fl.KDIR}/gather_probe.cpp", bench.crs(cores), [], rt)
        out[ttnn.MeshCoordinateRange(coordinate, coordinate)] = fp.program_descriptor([kernel], cbs=[], semaphores=[])
    ttnn.generic_op(list(t.values()), out)
    ttnn.synchronize_device(mesh)


def tile_value(tile: int) -> int:
    """The cache's content: every value of tile ``tile`` of a bank is this small integer (exact in BF16)."""

    return tile % 251 + 1


def stamps(geo, t, cores, size: int) -> list[dict]:
    """Per chip: microseconds from the first start to the last end, the slowest single core's own time, and whether every
    core's last read holds the bytes of the run it asked for."""

    res = []
    for d in geo.device_ids:
        mhz = bench.wall_clock_mhz(d, *geo.ctrl_noc)
        s = np.array([struct.unpack("<6I", ttnn.cluster.read_from_core(d, *geo.noc[c], t["stamp"].buffer_address(), 24)) for c in cores], dtype=np.int64)
        start, end = s[:, 0], s[:, 1]
        rel = lambda v: ((v - start[0] + (1 << 31)) % (1 << 32)) - (1 << 31)
        right = True
        for c, row in zip(cores, s):
            got = np.frombuffer(b"".join(ttnn.cluster.read_from_core(d, *geo.noc[c], int(row[5]) + i, min(4096, size - i)) for i in range(0, size, 4096)), np.uint16)
            first = int(row[4]) * size  # the run's byte offset in its bank's shard
            want = np.array([tile_value((first + 2 * i) // 2048) for i in range(size // 2)], np.float32)
            right = right and np.array_equal(got, (want.view(np.uint32) >> 16).astype(np.uint16))
        res.append({"all_us": float(rel(end).max() - rel(start).min()) / mhz, "slowest_core_us": float(((end - start) % (1 << 32)).max()) / mhz,
                    "start_spread_us": float(rel(start).max() - rel(start).min()) / mhz, "reads_landed": int(s[:, 2].sum()), "last_read_right": bool(right)})
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=7)
    a = ap.parse_args(argv)
    bench.require_clone_ttnn()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mesh = bench.open_mesh()
    recs = []
    try:
        geo = bench.geometry(mesh, fl.R)
        tiles = 8 if bench.MOCK else TILES_A_BANK
        row = torch.tensor([tile_value(i) for i in range(tiles)], dtype=torch.bfloat16).repeat_interleave(32).repeat(fl.BANKS)
        cache = row.expand(fl.RING, 1, 32, -1).contiguous()
        t = {"cache": fl.per_chip(mesh, cache, ttnn.bfloat16, fl.bank_config(tiles)),
             "stamp": fl.sharded_l1(mesh, geo.streamers, 64), "land": fl.sharded_l1(mesh, geo.streamers, LAND_BYTES)}
        del cache
        sets = {1: [geo.streamers[0]], 8: [geo.streamers[b * fl.R] for b in range(fl.BANKS)], 40: list(geo.streamers)}
        for pattern, total, size in (("runs", 512, 4096), ("rows", 2048, 1024)):
            for n_cores, cores in sets.items():
                reads = -(-total // n_cores)
                for depth in (1, 4, 7):
                    runs = []
                    for rep in range(a.repeats):
                        launch(mesh, geo, t, cores, reads, size, depth, fl.BANKS if n_cores == 1 else 1, 12345 + 7919 * rep)
                        if bench.MOCK:
                            break
                        runs.append(stamps(geo, t, cores, size))
                    if bench.MOCK:
                        continue
                    every = [c["all_us"] for r in runs[1:] for c in r]  # the first launch compiles
                    rec = {"pattern": pattern, "cores": n_cores, "reads_a_core": reads, "bytes": size, "depth": depth, "reads": reads * n_cores,
                           "median_us": float(np.median(every)), "min_us": float(min(every)), "max_us": float(max(every)),
                           "slowest_core_us_median": float(np.median([c["slowest_core_us"] for r in runs[1:] for c in r])),
                           "start_spread_us_median": float(np.median([c["start_spread_us"] for r in runs[1:] for c in r])),
                           "landed_ok": all(c["reads_landed"] == reads * n_cores and c["last_read_right"] for r in runs for c in r), "launches": runs}
                    recs.append(rec)
                    mb = reads * n_cores * size / 1e6
                    print(f"== {pattern}: {reads * n_cores} reads of {size} B ({mb:.2f} MB) from {n_cores} core(s), {depth} in flight: median {rec['median_us']:.1f} us "
                          f"(min {rec['min_us']:.1f}, max {rec['max_us']:.1f}); {rec['median_us'] / (reads * n_cores) * 1000:.0f} ns a read, {mb / rec['median_us'] * 1000:.1f} GB/s; "
                          f"cores start within {rec['start_spread_us_median']:.1f} us; all landed and every core's last read right: {rec['landed_ok']}", flush=True)
        if bench.MOCK:
            print("compiled", flush=True)
        else:
            (out / "gather.json").write_text(json.dumps(recs, indent=1))
            print(f"== {'EVERY CHECKED READ RIGHT' if all(r['landed_ok'] for r in recs) else 'A READ IS WRONG'}: {len(recs)} cases", flush=True)
    finally:
        bench.close_mesh(mesh)
    sys.exit(0)


if __name__ == "__main__":
    main()
