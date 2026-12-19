"""Mock builds of the hub blocks against today's hub kernels: code size a RISC, a variant at a time and all variants together.

Each build is a program with only the hub core's kernels (the route hub's, or the QSA hub's) on every chip of the mock mesh, with
today's defines, compile-time and runtime arguments for that variant (OneShot.pieces's and QsaStep.pieces's, rebuilt here
without loading weights: a hub's code depends only on its defines and compile-time arguments).  The block's builds go through
stage3_hubs/op.py, so its argument conversion runs too.  The program is enqueued on the mock cluster, which compiles it; nothing
runs.  The JIT cache must be fresh (TT_METAL_CACHE, set by mock_hubs.fish): a build's binaries are the cache directories that
appear with it.  Sizes are riscv-tt-elf-size's text plus data of each RISC's ELF.

usage: mock_hubs.py OUT.json   (under bin/offchip hubs, MOCK cluster; one build at a time, in order)
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
import types
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import qcore  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import qstep  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp  # noqa: E402

SIZE = Path(os.environ.get("PD", str(Path.home() / "flash-next-persistent"))) / "flash-next/runtime/sfpi/compiler/bin/riscv-tt-elf-size"
HANDOFF, READS, PREFETCH, PROJ, QSA_IN = 9, 12, 13, 14, 15  # gdn_route / attention_route ids (b1/fused_ops/*/op.py ids()); 15: Q_WAIT's
HEADS = 24  # gdn_route's head cores with the split X = 2 (INPUT_COUNT): a constant in the code, any value builds the same size

# the route hub's variants in the best build (full.py --fuse --fuse-gdn --fuse-gdn-hold reads): which layers launch which
ROUTE = {
    "L0 out": dict(layers="0", steps=1, out=1, tail=0, proj=0, input=HEADS, reads=1),
    "L1 tail+proj+out": dict(layers="1,5,9,...,45", steps=1, out=1, tail=1, proj=1, input=HEADS, reads=1),
    "L2 tail+out": dict(layers="2,6,...,46", steps=1, out=1, tail=1, proj=0, input=HEADS, reads=1),
    "L3 tail+proj (QSA)": dict(layers="3,7,...,43", steps=1, out=0, tail=1, proj=1, input=1, reads=0),
    "L47 none (QSA)": dict(layers="47", steps=1, out=0, tail=0, proj=0, input=1, reads=0),
    "pair tail+proj+out x2": dict(layers="(4,5),(8,9),... with RUN_STEPS", steps=2, out=1, tail=1, proj=1, input=HEADS, reads=1),
}


def size(elf: Path) -> int:
    out = subprocess.run([str(SIZE), str(elf)], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1].split()
    return int(out[0]) + int(out[1])


def cache_root() -> Path:
    roots = sorted(Path(os.environ["TT_METAL_CACHE"]).glob("tt-metal-cache*"))
    return roots[-1] / "kernels" if roots else Path(os.environ["TT_METAL_CACHE"]) / "none"


def snapshot() -> set:
    root = cache_root()
    return {p for p in root.glob("*/*") if p.is_dir()} if root.exists() else set()


def sizes_of(dirs) -> dict:
    out = {}
    for d in sorted(dirs):
        for risc in sorted(p for p in d.iterdir() if p.is_dir()):
            elf = risc / f"{risc.name}.elf"
            if elf.exists():
                out[f"{d.parent.name}/{risc.name}"] = size(elf)
    return out


def main(path: str):
    mesh = osh.open_mesh()
    results = {"mock": bench.MOCK, "builds": []}
    try:
        geo = bench.geometry(mesh, fl.R)
        lines = gr_fold.line(mesh)
        hub_t = fl.sharded_l1(mesh, [geo.ctrl], osh.HUB_BYTES)
        act_t = fl.sharded_l1(mesh, geo.streamers, fl.ACT_BYTES)
        hub, act = hub_t.buffer_address(), act_t.buffer_address()
        sems = [ttnn.create_global_semaphore(mesh, bench.crs([geo.ctrl]), 0) for _ in range(2)]
        sem_addrs = [int(ttnn.get_global_semaphore_address(s)) for s in sems]
        gamma = fl.per_chip(mesh, torch.zeros((fl.RING, 1, 32, 8 * 1024)), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG)
        gated = fl.per_chip(mesh, torch.zeros((fl.RING, 1, 1, 1536), dtype=torch.bfloat16), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
        attn = osh.upload_sharded(mesh, torch.zeros((1, 1, 1, 2560)))
        tensors = [hub_t, act_t, gamma, gated, attn]
        payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
        rects = []
        for x0, y0, x1, y1, dests, loop in geo.rects:
            rects += [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]
        hub_set, core = bench.crs([geo.ctrl]), ttnn.CoreCoord(*geo.ctrl)
        fmt = {"f": (ttnn.float32, 4096), "b": (ttnn.bfloat16, 2048)}
        hub_cbs = [fp.cb_descriptor(i, *fmt[f], n, hub_set) for i, f, n in fl.HUB_CBS.values()]
        route_cb_bytes = sum(fmt[f][1] * n for _, f, n in fl.HUB_CBS.values())
        route_sems = [fp.semaphore_descriptor(k, hub_set) for k in (0, 1, 2, 3, 4, 5, 6, HANDOFF, READS, PREFETCH, PROJ)]

        def route_parts(v):
            steps, pre, tail, proj = v["steps"], bool(v["out"]), bool(v["tail"]), bool(v["proj"])
            names = {**osh.HUB, **fl.ACT, **fl.SIZES, "MAX_PAYLOAD": payload, "PAIRS": 1, "LAYERS": steps, "STAMP_WORDS": fl.STAMP_WORDS,
                     "GAMMA_ADDRS": "0", "ONESHOT": 1, **{k: c[0] for k, c in fl.HUB_CBS.items()}, **({"RUN_STEPS": 1} if steps > 1 else {})}
            defines = [(k, str(x)) for k, x in names.items()] + ([("TAIL_READ", "1")] if tail else []) + ([("GDN_PROJ", "1")] if proj else []) \
                + ([("GDN_OUT", "1")] if pre else []) + [("INPUT_SEM", str(HANDOFF)), ("INPUT_COUNT", str(v["input"]))]
            if v["reads"]:
                defines += [("READS_SEM", str(READS)), ("PREFETCH_SEM", str(PREFETCH))]
            if steps > 1:
                defines += [("PROJ_SEM", str(PROJ))]
            counts = [40, 40, 40, fl.S, fl.S]
            ranks = []
            for rank, (coordinate, node) in enumerate(lines.ranks()):
                one = [gamma.buffer_address(), (gated if pre else attn).buffer_address(), 0, 0, attn.buffer_address(),
                       *([attn.buffer_address()] if tail else []), *([1, 40] if proj else []), *([40] if pre else [])]
                rt = [steps, rank, hub, act, *sem_addrs, 0, *counts, len(geo.rects), *rects, *one * steps]
                ranks.append(types.SimpleNamespace(coordinate=coordinate, node=node, hub_rt=rt))
            stride = (2 + 5 + int(pre) + 3) if steps > 1 else 0
            hub_ct = fp.accessor_args(gamma) + (fp.accessor_args(gated) if pre else [])
            r = types.SimpleNamespace(ranks=ranks, hub_ct=hub_ct, steps=steps, stride=stride, hub=hub_set, hub_core=core, lines=lines)
            return r, defines, tail

        def build(label, kind, make_kernels, cbs, sem_list, extra, fab_core=core):
            before = snapshot()
            t0 = time.time()
            prog = ttnn.MeshProgramDescriptor()
            for rank, (coordinate, node) in enumerate(lines.ranks()):
                seed = fp.program_descriptor(make_kernels(rank, [], []), cbs=cbs, semaphores=sem_list)
                bwd = ttnn.setup_fabric_connection(node, lines.nodes[rank - 1], 0, seed, fab_core) if rank > 0 else []
                fwd = ttnn.setup_fabric_connection(node, lines.nodes[rank + 1], 0, seed, fab_core) if rank + 1 < len(lines.nodes) else []
                prog[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(kernels=make_kernels(rank, fwd, bwd), semaphores=list(seed.semaphores),
                                                                                              cbs=list(cbs))
            ttnn.generic_op(tensors, prog)
            ttnn.synchronize_device(mesh)
            new = snapshot() - before
            s = sizes_of(new)
            rec = {"label": label, "kind": kind, "seconds": round(time.time() - t0, 1), "sizes": s, "total": sum(s.values()), **extra}
            results["builds"].append(rec)
            print(f"MOCKHUBS {label}: total {rec['total']} B; " + ", ".join(f"{k} {x}" for k, x in s.items()), flush=True)
            Path(path).write_text(json.dumps(results, indent=1))
            return rec

        # ---- the route hub: today's kernels, then the block with one variant's masks, then the block with every variant
        for label, v in ROUTE.items():
            r, defines, tail = route_parts(v)

            def today(rank, fwd, bwd, r=r, defines=defines, tail=tail):
                rt = r.ranks[rank].hub_rt
                return [fp.reader_kernel(f"{fl.KDIR}/fl_hub_dm.cpp", hub_set, r.hub_ct, [(core, rt + list(bwd))], defines=defines),
                        fp.writer_kernel(f"{fl.KDIR}/fl_hub_dm.cpp", hub_set, r.hub_ct, [(core, rt + list(fwd))], defines=defines),
                        fp.compute_kernel(f"{fl.KDIR}/fl_hub_compute.cpp", hub_set, [], [(core, [r.steps, hub, rank, int(tail)])], defines,
                                          fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True,
                                          unpack_to_dest_fp32=[fl.HUB_CBS[k][0] for k in fl.UNPACK_TO_DEST])]

            build(f"today {label}", "route", today, hub_cbs, route_sems, {"variant": label, "layers": v["layers"]})
            h = op.route_hub(r, defines)

            def block(rank, fwd, bwd, r=r, h=h):
                return op.route_kernels(r, h, rank, fwd, bwd)

            build(f"block {label} (has {h.has:#x}, on {h.on:#x})", "route", block, hub_cbs, route_sems,
                  {"variant": label, "has": h.has, "on": h.on, "dm_rt_words": len(h.ranks[0].dm_rt)})

        # every variant in one binary: the stage-3 build (L1's arguments; the flags only pick branches at run time)
        r, defines, _ = route_parts(ROUTE["L1 tail+proj+out"])
        for has, what in ((op.F_ALL & ~op.F_SIGNAL, "all of today's variants"), (op.F_ALL, "all variants + the QSA signal")):
            h = op.route_hub(r, defines, has=has, on=0, qsa=(QSA_IN, *qstep_noc(geo)))

            def block_all(rank, fwd, bwd, r=r, h=h):
                return op.route_kernels(r, h, rank, fwd, bwd)

            build(f"block {what} (has {has:#x}, on 0)", "route", block_all, hub_cbs, route_sems, {"variant": what, "has": has, "on": 0})

        # ---- the QSA hub (its own core, qstep.second_hub): today's (attention_route: QC_SEM0 7, the handoff to the route hub),
        # then the block with that, then the block with the route hub's input signal too
        q2 = qstep.second_hub(geo)
        qcore_ = ttnn.CoreCoord(*q2)
        q_set = bench.crs([q2])
        H = qstep
        qcbs, qcb_bytes = [], 0
        f, b = (ttnn.float32, 4096), (ttnn.bfloat16, 2048)
        for index, fm, pages in ((H.H_VG, f, 1), (H.H_VH, f, 1), (H.H_VB, b, 1), (H.H_TOK, b, 4), (H.H_OUT, b, 2), (H.H_VF, f, 1), (H.H_O2, f, 1), (H.H_X2, f, 9),
                                 (H.H_SS, f, 9), (H.H_RC, f, 9), (H.H_M, f, 2), (H.H_O1, b, 3), (H.H_Q, b, 2), (H.H_O3, b, 1)):
            qcbs.append(fp.cb_descriptor(index, *fm, pages, q_set))
            qcb_bytes += fm[1] * pages
        qsems = [fp.semaphore_descriptor(k, q_set) for k in (7, 8, QSA_IN)]
        QH = qstep.QH
        eps_bits = struct.unpack("<I", struct.pack("<f", 1e-6))[0]
        compute_ct = [H.H_VG, H.H_VH, H.H_VB, H.H_TOK, H.H_OUT, QH["PART"], QH["GATE"], H.H_VF, H.H_O2, QH["OUTP"], H.H_X2, H.H_SS, H.H_RC, H.H_M, H.H_O1, H.H_Q,
                      QH["SLOT"], QH["W"], QH["ONES"], QH["GATEF"], eps_bits, QH["SS"], QH["CS"], H.H_O3]
        qdefines = [("FRONT", "1"), ("STEP", "1"), ("MAX_PAYLOAD", str(payload)), ("QC_SEM0", "7"), ("HANDOFF_SEM", str(HANDOFF)),
                    ("HANDOFF_X", str(geo.ctrl_noc[0])), ("HANDOFF_Y", str(geo.ctrl_noc[1]))]
        qranks = []
        for rank, (coordinate, node) in enumerate(lines.ranks()):
            front = [3, attn.buffer_address(), attn.buffer_address(), attn.buffer_address(), attn.buffer_address(), attn.buffer_address(), 0, 0,
                     attn.buffer_address(), attn.buffer_address()]
            rt = [rank, hub, hub, *sem_addrs, fl.S, qcore.K, 0, 0, len(geo.rects), *rects, *front]
            hc = fp.compute_kernel(f"{fl.KDIR}/qc_hub_compute.cpp", q_set, compute_ct, [(qcore_, [hub, fl.S, 0, QH["RING"]])], qdefines[:2],
                                   fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True, unpack_to_dest_fp32=[H.H_VF])
            qranks.append(types.SimpleNamespace(coordinate=coordinate, node=node, hub_rt=rt, hub_compute=hc))
        a = types.SimpleNamespace(ranks=qranks, hub=q_set, hub_core=qcore_, hub_defines=qdefines, hub_dm_ct=[H.H_TOK, H.H_OUT, H.H_O2, H.H_O1, H.H_Q, H.H_O3])

        def qtoday(rank, fwd, bwd):
            rk = a.ranks[rank]
            return [fp.reader_kernel(f"{fl.KDIR}/qc_hub_dm.cpp", q_set, a.hub_dm_ct, [(qcore_, rk.hub_rt + list(bwd))], defines=qdefines),
                    fp.writer_kernel(f"{fl.KDIR}/qc_hub_dm.cpp", q_set, a.hub_dm_ct, [(qcore_, rk.hub_rt + list(fwd))], defines=qdefines),
                    rk.hub_compute]

        build("today QSA hub (attention_route)", "qsa", qtoday, qcbs, qsems, {"variant": "qsa"}, qcore_)
        for wait, what in ((0, "handoff"), (QSA_IN, "handoff + input wait")):
            q = op.qsa_hub(a, wait_sem=wait, waits=(0,) if wait else ())

            def qblock(rank, fwd, bwd, q=q):
                return op.qsa_kernels(a, q, rank, fwd, bwd)

            build(f"block QSA hub {what} (has {q.has:#x})", "qsa", qblock, qcbs, qsems, {"variant": what, "has": q.has, "dm_rt_words": len(q.ranks[0].dm_rt)},
                  qcore_)

        results["l1"] = {"route hub CBs": route_cb_bytes, "route hub region (OneShot HUB_BYTES)": osh.HUB_BYTES, "QSA hub CBs": qcb_bytes,
                         "QSA hub region (QH REGION)": QH["REGION"]}
        results["max_runtime_args"] = 341
        Path(path).write_text(json.dumps(results, indent=1))
        print("MOCKHUBS l1 " + json.dumps(results["l1"]), flush=True)
    finally:
        osh.close_mesh(mesh)


def qstep_noc(geo):
    x, y = qstep.second_hub(geo)
    return tuple(geo.noc[(x, y)]) if hasattr(geo, "noc") else (0, 0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mock_hubs.json")
