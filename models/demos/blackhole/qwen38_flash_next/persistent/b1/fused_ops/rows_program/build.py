# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Mock builds of the rows program P_R at R = 2, 3 and 5 (stage S5.0, b1/ROWS_PROGRAM.md 5.1), from the plan (plan.py).

For each R, on the mock cluster (programs compile and allocate; nothing runs):

  1. the union streamer kernel (kernels/rows_union_streamer_kernel.cpp: the QSA rows block, then the route at R rows with the
     rows in one tile and ROUTE_REDUCE = all) compiled on one core with the union's buffers at their renumbered ids, and its
     code a RISC against the kernel-config ring; beside it the two blocks' own kernels (qsa_rows_streamer_kernel.cpp and
     gdn_rows_streamer_kernel.cpp) at the same R, so the union's cost over its parts shows, and the QSA aggregator kernel;
  2. P_R's core map on the grid with every core kind's buffers (plan.buffers) under the L1 tensors P_1 keeps: the hub range
     over all 110 cores (gdn_rows.hub_range, at the hubs' address), V a buffer backed by it on the streamers and helpers
     (gdn_rows.v_in_hub), and a stand-in for P_1's tensors below it down to the lowest; enqueued so the allocator refuses any
     core whose buffers would reach a tensor;
  3. the plan's checks (plan.check) with the geometry of the mock mesh and the code sizes measured in 1.

The other kinds' kernels (route hub at rows, RouteFabric, GdnHeadRows, the QSA rows hub) are the lanes' own builds, whose sizes
the plan carries; the pieces still being built are plan.STUBS, those built in the lanes and merged here plan.LANDED.

    bin/offchip rowsprog py -B $R/models/demos/blackhole/qwen38_flash_next/persistent/b1/fused_ops/rows_program/build.py OUT_DIR [--rows 2,3,5] [--save-geometry]

Exit 0 when every build allocates and no check fails (PENDING checks wait on a stub), 4 otherwise."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]

HERE = Path(__file__).resolve().parent
UNION = HERE / "kernels" / "rows_union_streamer_kernel.cpp"
FUSED = HERE.parent
QSA_STREAMER = FUSED / "qsa_rows" / "kernels" / "qsa_rows_streamer_kernel.cpp"
GDN_STREAMER = FUSED / "gdn_rows" / "kernels" / "gdn_rows_streamer_kernel.cpp"
AGG = FUSED / "qsa_rows" / "kernels" / "qsa_rows_agg_kernel.cpp"

# the union's buffer ids: layer_route's (the attention 0 .. 10 with F at 9, the route's W, ACT, OUT at 11 .. 13), then the rows'
# V and the row tile's two at 14 .. 16 (gdn_rows.UNION_V_CB and row_tile.UNION_IDS, checked in main); formats and pages as the
# served streamer's (jit-cache-next-chip)
IDS = {"K": 0, "QI": 1, "OUT": 2, "IN": 3, "T": 4, "Q": 5, "E": 6, "ONES": 7, "MASK": 8, "F": 9, "ACT": 10}
ROUTE = {"W": 11, "ACT": 12, "OUT": 13}
V_CB, ACT8_CB, OUT8_CB = 14, 15, 16
SERVED_CBS = [  # (index, dtype, tile rows, page bytes): layer_route_streamer_kernel's chlkc_descriptors.h
    (0, "bfloat16", 32, 2048), (1, "bfloat16", 1, 64), (2, "float32", 1, 128), (3, "bfloat16", 32, 2048), (4, "bfloat16", 32, 2048),
    (5, "bfloat16", 1, 64), (6, "float32", 1, 128), (7, "bfloat16", 32, 2048), (8, "bfloat16", 32, 2048), (9, "bfloat8_b", 32, 1088),
    (10, "bfloat16", 1, 64), (11, "bfloat4_b", 32, 576), (12, "bfloat16", 1, 64), (13, "float32", 1, 128)]


def size_of(build_dirs) -> dict:
    """text + data of each RISC's ELF (riscv-tt-elf-size), summed over the build's directories."""

    tool = Path(os.environ["R"]) / "runtime/sfpi/compiler/bin/riscv-tt-elf-size"
    out = {}
    for d in build_dirs:
        for elf in sorted(Path(d).glob("*/*.elf")):
            if elf.name.endswith(".xip.elf"):
                continue
            line = subprocess.run([str(tool), str(elf)], check=True, capture_output=True, text=True).stdout.splitlines()[1].split()
            out[elf.stem] = int(line[0]) + int(line[1])
    return out


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    out = Path(argv[0]) if argv and not argv[0].startswith("--") else Path(os.environ.get("LANE_RUNS", "/tmp")) / "rows-program-build"
    rows_list = [2, 3, 5]
    for a in argv:
        if a.startswith("--rows="):
            rows_list = [int(v) for v in a.split("=", 1)[1].split(",")]
    out.mkdir(parents=True, exist_ok=True)
    os.environ["TT_METAL_CACHE"] = str(out / "jit")  # fresh: each build's binaries are the directories it adds
    (out / "jit").mkdir(exist_ok=True)

    import torch
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder, route_reduce
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import head_rows
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as gdn_rows
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qsa_rows
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import plan
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import union as runion
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    if not bench.MOCK:
        raise SystemExit("the rows program's builds run on the mock cluster (bin/offchip)")
    cache = Path(os.environ["TT_METAL_CACHE"])
    dirs = lambda: {str(d) for d in cache.glob("*/kernels/*/*") if d.is_dir()}
    ok = True
    result = {"rows": {}, "stubs": {k: list(v) for k, v in plan.STUBS.items()}, "landed": {k: list(v) for k, v in plan.LANDED.items()}}
    if (V_CB, (ACT8_CB, OUT8_CB)) != (gdn_rows.UNION_V_CB, tuple(row_tile.UNION_IDS)):
        raise RuntimeError(f"the union's ids {V_CB, ACT8_CB, OUT8_CB} are not gdn_rows' and row_tile's {gdn_rows.UNION_V_CB, row_tile.UNION_IDS}")
    mesh = osh.open_mesh()
    try:
        geo = bench.geometry(mesh, fl.R)
        gdata = plan.geometry_data(geo)
        (out / "geometry_mock.json").write_text(json.dumps(gdata, indent=1))
        if "--save-geometry" in argv:
            plan.GEOMETRY.write_text(json.dumps(gdata, indent=1) + "\n")
        cc = ttnn.CoreCoord(1, 1)
        one = ttnn.CoreRangeSet([ttnn.CoreRange(cc, cc)])
        a = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        b = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        acc = fp.accessor_args(a)
        sems = [fp.semaphore_descriptor(k, one) for k in range(16)]
        line = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 3))

        def cb(index, dtype, rows_, page, pages, cores):
            return ttnn.CBDescriptor(total_size=page * pages, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=getattr(ttnn, dtype), page_size=page,
                                        tile=ttnn.TileDescriptor(ttnn.Tile([rows_, 32])))])

        def compile_one(label, kernels, cbs, semaphores=sems):
            # a kernel already in the JIT cache compiles to no new directory: drop its stem's builds so that it is measured
            for stem in {Path(str(k.kernel_source)).stem for k in kernels}:
                for d in cache.glob(f"*/kernels/{stem}"):
                    shutil.rmtree(d)
            before = dirs()
            desc = ttnn.MeshProgramDescriptor()
            desc[line] = fp.program_descriptor(kernels, cbs=cbs, semaphores=semaphores)
            ttnn.generic_op([a, b], desc)
            ttnn.synchronize_device(mesh)
            sizes = size_of(sorted(dirs() - before))
            print(f"ROWSPROG {label}: compiled; code " + ", ".join(f"{k} {v:,}" for k, v in sizes.items()) + f"; {sum(sizes.values()):,} B", flush=True)
            return sizes

        config = builder.compute_config(**qsa_rows.STREAM_CONFIG)
        for R in rows_list:
            rec = {}
            # the union's named args: gdn_rows' route block (streamer_named's form) with the switches, and qsa_rows' block
            route = {
                "ncrisc": {"f_cb": IDS["F"], "w_cb": ROUTE["W"], "go_from_ids": (fl.ACT["ACT_GO"] - R * fl.ACT_BYTES) % 2**32, "fch": 10,
                           "f_depth": 1, "w_depth": 3, "f_depth_w": 1, "ph": 7, "f_ring": 300, "f_hold_sem": 14, "rows": R, "v_cb": V_CB,
                           "maxu": fl.N_SEL * R, "w_slots": gdn_rows.W_SLOTS},
                "brisc": {"out_cb": ROUTE["OUT"], "done_sem0": 0, "rows": R},
                "trisc": {"f_cb": IDS["F"], "w_cb": ROUTE["W"], "act_cb": ROUTE["ACT"], "out_cb": ROUTE["OUT"], "go_off": 1024, "hp": 40, "pairs": 1,
                          "f_ring": 300, "w_fidelity": 3, "rows": R, "row_tiles": fl.ACT_BYTES // 64, "v_cb": V_CB, "maxu": fl.N_SEL * R}}
            route = route_reduce.add_named(route, R)
            route["brisc"]["out8_cb"] = OUT8_CB
            route["trisc"].update({"act8_cb": ACT8_CB, "out8_cb": OUT8_CB})
            qsa = runion.qsa_named(R)
            union = {risc: {**qsa[risc], **route[risc]} for risc in ("ncrisc", "brisc", "trisc")}
            clash = {risc: sorted(k for k in qsa[risc] if k in route[risc] and qsa[risc][k] != route[risc][k]) for risc in qsa}
            if any(clash.values()):
                raise RuntimeError(f"the union's named args disagree: {clash}")
            cbs = [cb(i, d, r_, p, 4, one) for i, d, r_, p in SERVED_CBS]
            cbs += [cb(V_CB, "bfloat4_b", 32, 576, 10, one), cb(ACT8_CB, "bfloat16", 8, 512, 2, one), cb(OUT8_CB, "float32", 8, 1024, 2, one)]
            defines = [("FRONT", "1"), ("STEP", "1"), ("RS_ROW_TILE", "1"), route_reduce.define(route_reduce.ALL)]
            rt = {risc: [(cc, [0] * 200)] for risc in ("ncrisc", "brisc", "trisc")}
            rec["union"] = compile_one(f"R = {R}: union streamer (QSA rows, then the route at rows, tile + reduce all)",
                                       builder.unified_kernel(str(UNION), one, rt, union, {"brisc": acc}, config, defines), cbs)
            rec["qsa_rows_streamer"] = compile_one(f"R = {R}: qsa_rows streamer alone",
                                                   builder.unified_kernel(str(QSA_STREAMER), one, rt, qsa, None, config, defines[:2]), cbs)
            rec["gdn_rows_streamer"] = compile_one(f"R = {R}: gdn_rows streamer alone (tile + reduce all)",
                                                   builder.unified_kernel(str(GDN_STREAMER), one, rt, route, {"brisc": acc}, config, defines[2:]), cbs)
            if "agg" not in result:  # one binary for every R
                agg = fp.writer_kernel(str(AGG), one, [], [(cc, [0] * 16)], [("FRONT", "1"), ("STEP", "1")])
                result["agg"] = compile_one("the QSA aggregator", [agg], [])
            total = sum(rec["union"].values())
            parts = sum(rec["qsa_rows_streamer"].values()) + sum(rec["gdn_rows_streamer"].values())
            print(f"ROWSPROG R = {R}: union {total:,} B against its parts {parts:,} B; ring {plan.CODE_LIMIT:,} ({plan.CODE_LIMIT - total:,} left)", flush=True)
            ok &= total <= plan.CODE_LIMIT

            # 2. the core map's buffers under stand-ins for P_1's L1 tensors
            cmap = plan.core_map(gdata, R)
            by_kind = {}
            for core, role in cmap["roles"].items():
                kind = {"hub0": "route hub", "fabric": "fabric", "qhub": "qhub"}.get(role, "route hub" if role.startswith("hub") else role)
                by_kind.setdefault(kind, []).append(core)
            all_cores = sorted(cmap["roles"])
            # the hub range over every core (gdn_rows.hub_range), then a stand-in for P_1's tensors below it (ACT .. the lowest).  The
            # mock's L1 ends higher than the chips' (the hub range lands ``lift`` bytes above the chips' address), so the stand-in
            # reaches down to the chips' lowest tensor and the room for buffers is the chips'.
            hub_t = gdn_rows.hub_range(mesh, geo, plan.HUB_BYTES)
            lift = hub_t.buffer_address() - plan.HUB_BASE
            stand = fl.sharded_l1(mesh, all_cores, plan.HUB_BASE + lift - plan.LOWEST)
            rec["hub_range_address"], rec["lowest"] = hub_t.buffer_address(), stand.buffer_address()
            if stand.buffer_address() != plan.LOWEST:
                ok = False
                print(f"ROWSPROG R = {R}: P_1's stand-in at {stand.buffer_address():,}, not {plan.LOWEST:,}", flush=True)
            print(f"ROWSPROG R = {R}: the hub range over every core at {hub_t.buffer_address():,} (the chips' {plan.HUB_BASE:,} + the mock's "
                  f"{lift:,}), P_1's tensors down to {stand.buffer_address():,}", flush=True)
            sizes = plan.buffers(R)
            head = head_rows.l1(R, 4, ring=True)
            if head != sizes["head"]:
                ok = False
                print(f"ROWSPROG R = {R}: GdnHeadRows' buffers are {head:,} B with the ring's history, the plan has {sizes['head']:,}", flush=True)
            streams = [tuple(c) for c in gdata["streamers"]] + by_kind.get("helper", [])
            st = bench.crs(streams)
            ucbs = [cb(i, d, r_, p, 4, st) for i, d, r_, p in SERVED_CBS]
            ucbs += [gdn_rows.v_in_hub(V_CB, R, st, hub_t), cb(ACT8_CB, "bfloat16", 8, 512, 2, st), cb(OUT8_CB, "float32", 8, 1024, 2, st)]
            own = sum(int(c.total_size) for c in ucbs if not c.has_buffer())  # V is backed by the hub-range tensor
            rest = []  # each core kind's buffers beyond the union's own: one CB of the rest (id 20, disjoint core sets)
            for kind, cores in sorted(by_kind.items()):
                n = sizes.get(kind, 0) - (own if kind in ("streamer", "helper") else 0)
                if n > 0:
                    rest.append(cb(20, "bfloat16", 32, 2048, n // 2048, bench.crs(cores)))
            rt_all = {risc: [(ttnn.CoreCoord(*c), [0] * 200) for c in streams] for risc in ("ncrisc", "brisc", "trisc")}
            try:
                desc = ttnn.MeshProgramDescriptor()
                kern = builder.unified_kernel(str(UNION), st, rt_all, union, {"brisc": acc}, config, defines)
                desc[line] = fp.program_descriptor(kern, cbs=ucbs + rest, semaphores=[fp.semaphore_descriptor(k, bench.crs(all_cores)) for k in range(16)])
                ttnn.generic_op([a, b], desc)
                ttnn.synchronize_device(mesh)
                rec["allocated"] = True
                print(f"ROWSPROG R = {R}: the core map's buffers allocate under P_1's tensors (V, {gdn_rows.v_bytes(R):,} B, in the hub range): " +
                      ", ".join(f"{k} {len(v)} cores x {sizes.get(k, 0):,} B" for k, v in sorted(by_kind.items())), flush=True)
            except Exception as e:  # noqa: BLE001 (the allocator's refusal is the result)
                rec["allocated"] = False
                ok = False
                print(f"ROWSPROG R = {R}: the core map's buffers do NOT allocate: {str(e).splitlines()[0][:300]}", flush=True)
            finally:
                ttnn.deallocate(stand)
                ttnn.deallocate(hub_t)

            # 3. the plan's checks with the measured code
            print(f"ROWSPROG R = {R}: the plan's checks", flush=True)
            n_ok, n_fail, n_pending = plan.report(R, gdata, code={"streamer": total})
            rec["checks"] = {"ok": n_ok, "fail": n_fail, "pending": n_pending}
            rec["counts"] = plan.counts(cmap)
            ok &= n_fail == 0
            result["rows"][R] = rec
    finally:
        osh.close_mesh(mesh)
    (out / "rows_program_build.json").write_text(json.dumps(result, indent=1, default=str))
    print("ROWSPROG " + ("PASS" if ok else "FAIL"), flush=True)
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
