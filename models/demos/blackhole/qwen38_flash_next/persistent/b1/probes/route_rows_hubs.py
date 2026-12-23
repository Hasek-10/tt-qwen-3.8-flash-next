"""Build the route's cores of a launch at several rows on the mock cluster (NOTES 29b, stage R2; nothing runs): R route hubs, the
RouteHub block at rows = R with today's every-variant masks, and the fabric core (RouteFabric) with the route's two fabric
connections.  Reports each RISC's code size and checks the hub region's row scratch.

Each hub is its row's: its activation base is row r's region (act + r ACT_BYTES), and in place of the fabric connection's
arguments it has its row, the fabric core's NOC x y, hub 0's, and the union's address (after the rows' regions).  The hubs
and the fabric core hold shards of one region tensor, today's size plus RH_ROWS_BYTES.

--reduce MASK: the hubs and the fabric core with stage S2's switch (b1/route_reduce.py: the define ROUTE_REDUCE).

usage: route_rows_hubs.py [--rows 3,5] [--reduce MASK]   (under bin/offchip LANE: the mock cluster)
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp  # noqa: E402

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mock_hubs", HERE / "mock_hubs.py")
mh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mh)
FABRIC_KERNEL = HERE.parent / "fused_ops" / "route_rows" / "kernels" / "route_fabric_kernel.cpp"
RH_ROWS_BYTES = 64 + 64 * 5 + 256  # route_hub.hpp: the descriptor and hub 0's count, five rows' tens, the union


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="3,5")
    ap.add_argument("--reduce", default="", help="stage S2's switch (b1/route_reduce.py): all, a comma list of union, x4, w2, turn, h1, one, group, join and link, or the mask")
    args = ap.parse_args(argv)
    reduce = route_reduce.parse(args.reduce)
    rr = [route_reduce.define(reduce)] if reduce else []
    if not bench.MOCK:
        sys.exit("route_rows_hubs builds on the mock cluster only")
    mesh = osh.open_mesh()
    ok = True
    try:
        geo = bench.geometry(mesh, fl.R)
        lines = gr_fold.line(mesh)
        payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
        rects = []
        for x0, y0, x1, y1, dests, loop in geo.rects:
            rects += [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]
        import torch

        gamma = fl.per_chip(mesh, torch.zeros((fl.RING, 1, 32, 8 * 1024)), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG)
        attn = osh.upload_sharded(mesh, torch.zeros((1, 1, 1, 2560)))
        for R in [int(v) for v in args.rows.split(",")]:
            hubs = [geo.ctrl] + geo.idle[: R - 1]
            fab = geo.idle[R - 1]
            region_bytes = osh.HUB_BYTES + RH_ROWS_BYTES + route_reduce.hub_bytes(reduce)
            region_t = fl.sharded_l1(mesh, hubs + [fab], region_bytes)
            act_t = fl.sharded_l1(mesh, geo.streamers, R * fl.ACT_BYTES + 256)
            base, act = region_t.buffer_address(), act_t.buffer_address()
            union = act + R * fl.ACT_BYTES
            hub_set = bench.crs(hubs)
            sems = [ttnn.create_global_semaphore(mesh, hub_set, 0) for _ in range(2)]
            sem_addrs = [int(ttnn.get_global_semaphore_address(s)) for s in sems]
            fmt = {"f": (ttnn.float32, 4096), "b": (ttnn.bfloat16, 2048)}
            hub_cbs = [fp.cb_descriptor(i, *fmt[f], n, hub_set) for i, f, n in fl.HUB_CBS.values()]
            hub_cbs += route_reduce.hub_cbs(reduce, R, hub_set)  # ONE: hub 0's staging buffer
            hub_sems = [fp.semaphore_descriptor(k, hub_set) for k in (0, 1, 2, 3, 4, 5, 6, mh.HANDOFF, mh.READS, mh.PREFETCH, mh.PROJ)]
            # the stage-3 build's arguments (L1's variant: tail, projection, output projection), every variant a runtime branch
            v = mh.ROUTE["L1 tail+proj+out"]
            names = {**osh.HUB, **fl.ACT, **fl.SIZES, "MAX_PAYLOAD": payload, "PAIRS": 1, "LAYERS": 1, "STAMP_WORDS": fl.STAMP_WORDS,
                     "GAMMA_ADDRS": "0", "ONESHOT": 1, **{k: c[0] for k, c in fl.HUB_CBS.items()}}
            defines = [(k, str(x)) for k, x in names.items()] + [("TAIL_READ", "1"), ("GDN_PROJ", "1"), ("GDN_OUT", "1"),
                                                                  ("INPUT_SEM", str(mh.HANDOFF)), ("INPUT_COUNT", str(v["input"])),
                                                                  ("READS_SEM", str(mh.READS)), ("PREFETCH_SEM", str(mh.PREFETCH))]
            gated = fl.per_chip(mesh, torch.zeros((fl.RING, 1, 1, 1536), dtype=torch.bfloat16), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
            counts = [40, 40, 40, fl.S, fl.S]
            ranks = []
            for rank, (coordinate, node) in enumerate(lines.ranks()):
                one = [gamma.buffer_address(), gated.buffer_address(), 0, 0, attn.buffer_address(), attn.buffer_address(), 1, 40, 40]
                rt = [1, rank, base, act, *sem_addrs, 0, *counts, len(geo.rects), *rects, *one]
                import types

                ranks.append(types.SimpleNamespace(coordinate=coordinate, node=node, hub_rt=rt))
            r = types.SimpleNamespace(ranks=ranks, hub_ct=fp.accessor_args(gamma) + fp.accessor_args(gated), steps=1, stride=0, hub=hub_set,
                                      hub_core=ttnn.CoreCoord(*geo.ctrl), lines=lines)
            h = op.route_hub(r, defines, has=op.F_ALL & ~op.F_SIGNAL, on=0, rows=R)
            fab_noc, hub0_noc = geo.noc[fab], geo.noc[hubs[0]]

            def kernels(rank, fwd, bwd):
                dm_rt, tr_rt = h.ranks[rank].dm_rt, h.ranks[rank].trisc_rt
                rt = {"ncrisc": [], "brisc": [], "trisc": []}
                for row, c in enumerate(hubs):
                    mine = list(dm_rt)
                    mine[3] = act + row * fl.ACT_BYTES
                    extra = [row, *fab_noc, *hub0_noc, union] + route_reduce.turn_args(reduce, row, [geo.noc[h] for h in hubs])
                    core = ttnn.CoreCoord(*c)
                    rt["ncrisc"].append((core, mine + extra))
                    rt["brisc"].append((core, mine + extra))
                    rt["trisc"].append((core, list(tr_rt)))
                ks = builder.unified_kernel(op.ROUTE_KERNEL, hub_set, rt, h.named, h.positional, h.config, list(h.defines) + rr)
                hub_nocs = [v for c in hubs for v in geo.noc[c]]
                fcore = ttnn.CoreCoord(*fab)
                frt = {"ncrisc": [(fcore, [rank, base, *hub_nocs, *bwd])], "brisc": [(fcore, [rank, base, *hub_nocs, *fwd])], "trisc": [(fcore, [])]}
                fnamed = {"ncrisc": {"rf_rows": R, "rf_max_payload": payload}, "brisc": {"rf_rows": R, "rf_max_payload": payload}, "trisc": {}}
                ks += builder.unified_kernel(FABRIC_KERNEL, bench.crs([fab]), frt, fnamed, defines=rr)
                return ks

            before = mh.snapshot()
            t0 = time.time()
            prog = ttnn.MeshProgramDescriptor()
            try:
                for rank, (coordinate, node) in enumerate(lines.ranks()):
                    seed = fp.program_descriptor(kernels(rank, [], []), cbs=hub_cbs, semaphores=hub_sems)
                    fcore = ttnn.CoreCoord(*fab)
                    bwd = ttnn.setup_fabric_connection(node, lines.nodes[rank - 1], 0, seed, fcore) if rank > 0 else []
                    fwd = ttnn.setup_fabric_connection(node, lines.nodes[rank + 1], 0, seed, fcore) if rank + 1 < len(lines.nodes) else []
                    prog[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
                        kernels=kernels(rank, fwd, bwd), semaphores=list(seed.semaphores), cbs=list(hub_cbs))
                ttnn.generic_op([region_t, act_t, gamma, gated, attn], prog)
                ttnn.synchronize_device(mesh)
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"ROWSHUBS rows {R}: FAILED {type(e).__name__}: {str(e)[:3000]}", flush=True)
                continue
            s = mh.sizes_of(mh.snapshot() - before)
            hub_total = sum(v for k, v in s.items() if k.startswith("route_hub_kernel"))
            print(f"ROWSHUBS rows {R}" + (f" (ROUTE_REDUCE {reduce})" if reduce else "") + f": compiled in {time.time() - t0:.0f} s; hubs {hubs}, fabric core {fab}; region {region_bytes} B, "
                  f"act {R * fl.ACT_BYTES + 256} B", flush=True)
            print(f"ROWSHUBS rows {R}: hub code {hub_total} B: " + ", ".join(f"{k.split('/')[1]} {v}" for k, v in s.items() if k.startswith("route_hub")), flush=True)
            print(f"ROWSHUBS rows {R}: fabric core code: " + ", ".join(f"{k.split('/')[1]} {v}" for k, v in s.items() if k.startswith("route_fabric")), flush=True)
            ok &= hub_total <= 69 * 1024
        print(f"ROWSHUBS {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 1
    finally:
        bench.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
