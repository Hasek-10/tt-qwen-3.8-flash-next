"""Build RouteStreamer at 1 and at R rows on the mock cluster (NOTES 29b, stage R1; nothing runs) and report each RISC's code size
and the streamer's L1 buffers.  The probe kernel (kernels/route_rows_kernel.cpp) instantiates the block as layer_route's streamer
kernel does; its runtime arguments are zeros (a build depends only on the compile-time arguments).

--row-tile: the builds at rows > 1 put the rows in one tile (b1/row_tile.py: the define RS_ROW_TILE, its named CT args and its
two buffers).
--reduce MASK: the builds at rows > 1 with stage S2's switch (b1/route_reduce.py: the define ROUTE_REDUCE and the reader's two
named CT args; no buffers).

usage: route_rows_build.py [--rows 1,3,5] [--row-tile] [--reduce MASK]   (under bin/offchip LANE: the mock cluster)
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench, bfp  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp  # noqa: E402

KERNEL = Path(__file__).resolve().parent / "kernels" / os.environ.get("ROWS_KERNEL", "route_rows_kernel.cpp")
RISCS = ("ncrisc", "brisc", "trisc0", "trisc1", "trisc2")
F_CB, W_CB, ACT_CB, OUT_CB, V_CB = 0, 1, 2, 3, 4
RING = 300  # the shared ring's bf8 tiles (layer_route's)
BF8_TILE = 1088
W_SLOTS = 6  # rows > 1: the W01 ring's units


def kernel_dirs() -> set[str]:
    return {d for d in glob.glob(f"{os.environ['TT_METAL_CACHE']}/tt-metal-cache*/kernels/{Path(KERNEL).stem}/*") if os.path.isdir(d)}


def elf_size(path: str) -> int:
    tool = Path(os.environ["TT_METAL_HOME"]) / "runtime" / "sfpi" / "compiler" / "bin" / "riscv-tt-elf-size"
    text, data, *_ = subprocess.run([str(tool), path], check=True, capture_output=True, text=True).stdout.splitlines()[1].split()
    return int(text) + int(data)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,3,5")
    ap.add_argument("--row-tile", action="store_true", help="rows > 1: rows in one tile (b1/row_tile.py)")
    ap.add_argument("--reduce", default="", help="rows > 1: stage S2's switch (b1/route_reduce.py): all, a comma list of union, x4, w2, turn and h1, or the mask")
    args = ap.parse_args(argv)
    reduce = route_reduce.parse(args.reduce)
    if not bench.MOCK:
        sys.exit("route_rows_build builds on the mock cluster only")
    for d in kernel_dirs():
        subprocess.run(["rm", "-rf", d], check=True)
    mesh = bench.open_mesh()
    ok = True
    try:
        geo = bench.geometry(mesh, fl.R)
        st = bench.crs(geo.streamers)
        proj = fp.allocate([1, 1, 32, 4160], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)  # any tile tensor: the projection row's accessor
        for rows in [int(v) for v in args.rows.split(",")]:
            maxu = 10 * rows if rows > 1 else 0
            act_t = fl.sharded_l1(mesh, geo.streamers, rows * fl.ACT_BYTES + (256 if rows > 1 else 0))
            row_tiles = fl.ACT_BYTES // 64
            union_off = rows * fl.ACT_BYTES
            named = {
                "ncrisc": {"f_cb": F_CB, "w_cb": W_CB, "go_from_ids": (fl.ACT["ACT_GO"] - (union_off if rows > 1 else fl.ACT["ACT_IDS"])) % 2**32,
                           "fch": 10, "f_depth": 4, "w_depth": 4, "f_depth_w": 2, "ph": 7, "f_ring": RING, "rows": rows, "v_cb": V_CB if rows > 1 else 0, "maxu": maxu, "w_slots": W_SLOTS if rows > 1 else 0},
                "brisc": {"out_cb": OUT_CB, "done_sem0": 0, "rows": rows},
                "trisc": {"f_cb": F_CB, "w_cb": W_CB, "act_cb": ACT_CB, "out_cb": OUT_CB, "go_off": fl.ACT["ACT_GO"], "hp": fl.ACT["ACT_HP"] // 64,
                          "f_ring": RING, "w_fidelity": 3, "rows": rows, "row_tiles": row_tiles if rows > 1 else 0, "v_cb": V_CB if rows > 1 else 0, "maxu": maxu},
            }
            n_out = 40
            writer_n = 5 + (2 + 2 * (rows - 1) if rows > 1 else 0) + 2 * n_out + 1
            rt = {"ncrisc": [(c, [0] * 16) for c in bench.cores_of(st)] if hasattr(bench, "cores_of") else [(ttnn.CoreCoord(*c), [0] * 16) for c in geo.streamers],
                  "brisc": [(ttnn.CoreCoord(*c), [0] * writer_n) for c in geo.streamers],
                  "trisc": [(ttnn.CoreCoord(*c), [0] * 40) for c in geo.streamers]}
            rt["ncrisc"] = [(ttnn.CoreCoord(*c), [0] * 16) for c in geo.streamers]
            config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True)
            tile8 = args.row_tile and rows > 1
            if tile8:
                named = row_tile.add_named(named, rows)
            rr = reduce if rows > 1 else 0
            if rr:
                named = route_reduce.add_named(named, rows)
            kernels = builder.unified_kernel(KERNEL, st, rt, named, {"brisc": fp.accessor_args(proj)}, config,
                                             ([row_tile.DEFINE] if tile8 else []) + ([route_reduce.define(rr)] if rr else []))
            cbs = [fp.cb_descriptor(F_CB, ttnn.bfloat8_b, BF8_TILE, RING, st), fp.cb_descriptor(W_CB, ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, 20 * W_SLOTS if rows > 1 else 300, st),
                   fl.tiny_cb(ACT_CB, ttnn.bfloat16, 64, 4, st), fl.tiny_cb(OUT_CB, ttnn.float32, 128, 8, st)]
            if rows > 1:
                cbs.append(fp.cb_descriptor(V_CB, ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, maxu * 10, st))
            if tile8:
                cbs += row_tile.cbs(st)
            program = fp.program_descriptor(kernels, cbs, [fp.semaphore_descriptor(i, st) for i in range(8)])
            mpd = ttnn.MeshProgramDescriptor()
            mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, mesh.shape[1] - 1))] = program
            before = kernel_dirs()
            try:
                ttnn.generic_op([act_t, proj], mpd)
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"ROWSBUILD rows {rows}: FAILED {type(e).__name__}: {str(e)[:3000]}", flush=True)
                continue
            built = kernel_dirs() - before
            sizes = {}
            for d in built:
                for risc in RISCS:
                    elf = Path(d) / risc / f"{risc}.elf"
                    if elf.is_file():
                        sizes[risc] = elf_size(str(elf))
            buffers = sum(int(c.total_size) for c in cbs)
            for d in built:
                print(f"ROWSBUILD rows {rows}: binaries {d}", flush=True)
            print(f"ROWSBUILD rows {rows}" + (f" (ROUTE_REDUCE {rr})" if rr else "") + ": compiled; code " + ", ".join(f"{k} {v}" for k, v in sorted(sizes.items()))
                  + f"; buffers {buffers} B (V {maxu * 10 * bfp.BFP4_TILE_BYTES} B" + (f", rows in one tile {row_tile.BYTES} B" if tile8 else "")
                + f"), activation region {rows * fl.ACT_BYTES + (256 if rows > 1 else 0)} B", flush=True)
        print(f"ROWSBUILD {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 1
    finally:
        bench.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
