"""Mock builds of the one-row program's two hubs (layer_route's route hub and QSA hub) with the one-row hub switches, and the
code each build puts in the kernel-config ring.

The hubs are built as ``layer_route``'s ``Union`` builds them (the route hub block with every variant a runtime branch, GO
stride 11, the GDN launch's semaphores; the QSA hub through ``layer_route_qsa_hub_kernel.cpp``), with the defines of the
second session's best build (--qsa-relay --qsa-pack --qsa-tail-proj: ``BASE``) and then each of ``serving.install``'s hub
switches alone, the three speed switches together, and all four.  As in mock_hubs.py, a program holds only one hub core's
kernels on every chip of the mock mesh, with the defines, compile-time and runtime arguments rebuilt here without loading
weights (a hub's code depends only on its defines and compile-time arguments); the mock compiles it and nothing runs.

What it reports, a build: each RISC's loadable bytes (what tt-metal copies into the ring, ``config_ring.packed_bytes``) and their md5, the
core's sum with each binary aligned to 16 (the ring's code part for that core), and the difference from ``BASE``.  The ring's
other parts (runtime arguments, semaphores, buffer configuration) are the whole program's and are not built here: the
route hub's core has the largest code of the program, so a build whose route hub is no larger than BASE's takes no more of
the 70,656-byte ring than the build that runs today.

usage: one_row_hubs.py OUT.json   (under bin/offchip LANE: the mock cluster; a fresh TT_METAL_CACHE is made beside OUT.json)
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
import types
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "one_row_hubs.json").resolve()
os.environ["TT_METAL_CACHE"] = str(OUT.with_suffix(".jit"))  # a build's binaries are the directories that appear with it
OUT.with_suffix(".jit").mkdir(parents=True, exist_ok=True)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import chain_log as chain  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import qcore, qstep  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder, config_ring  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.layer_route import op as lop  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.serving import install  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp  # noqa: E402

HEADS = 24  # gdn_route's head cores at split 2 (INPUT_COUNT: a constant in the code)
SPEED = ("hub_tail_early", "hub_no_keep", "qsa_out_relay")
ACCEPTED = ("hub_tail_early", "qsa_out_relay")
BUILDS = {"BASE": (), **{name: (name,) for name, _, _ in install.HUB_SWITCHES}, "the three speed switches": SPEED,
          "all four": tuple(name for name, _, _ in install.HUB_SWITCHES),
          # the build accepted on the chips (5.889 ms at 51 tokens), and --chain-log's diagnostic (PD_CHAIN_LOG) alone and on it
          "accepted": ACCEPTED, "early_gu": (*ACCEPTED, "early_gu"), "pack_tail": (*ACCEPTED, "early_gu", "pack_tail"),
          "pack_gdn": (*ACCEPTED, "early_gu", "pack_tail", "pack_gdn"),
          "local_list": (*ACCEPTED, "early_gu", "pack_tail", "pack_gdn", "qsa_local_list"), "chain_log": ("chain_log",), "accepted with chain_log": (*ACCEPTED, "chain_log")}


def cache_dirs() -> set:
    return {p for p in Path(os.environ["TT_METAL_CACHE"]).glob("*/kernels/*/*") if p.is_dir()}


def loaded_md5(elf: Path) -> str:
    """md5 of a 32-bit ELF's loadable bytes (every PT_LOAD segment's file contents, in order): the binary tt-metal sends."""

    data = elf.read_bytes()
    (phoff,) = struct.unpack_from("<I", data, 28)
    phentsize, phnum = struct.unpack_from("<HH", data, 42)
    h = hashlib.md5()
    for i in range(phnum):
        p_type, p_offset, _, _, p_filesz = struct.unpack_from("<IIIII", data, phoff + i * phentsize)
        if p_type == 1:  # PT_LOAD
            h.update(data[p_offset : p_offset + p_filesz])
    return h.hexdigest()


def packed(dirs) -> tuple[dict, dict]:
    """(risc -> loadable bytes, risc -> their md5) of the build directories ``dirs``."""

    out, md5 = {}, {}
    for d in sorted(dirs):
        for risc in sorted(p for p in d.iterdir() if p.is_dir()):
            elf = risc / f"{risc.name}.elf"
            if elf.exists():
                out[risc.name] = config_ring.packed_bytes(str(elf))
                md5[risc.name] = loaded_md5(elf)
    return out, md5


def main() -> int:
    if not bench.MOCK:
        raise SystemExit("one_row_hubs.py builds on the mock cluster only (bin/offchip)")
    ids = lop.ids()
    mesh = osh.open_mesh()
    blocks = Path(lop.__file__).resolve().parents[2] / "unified_kernels"
    results = {"ring_bytes": config_ring.RING_BYTES, "builds": {},
               "sources": {name: hashlib.md5((blocks / name).read_bytes()).hexdigest() for name in ("route_hub.hpp", "qsa_hub.hpp")}}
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
        x0, y0, x1, y1, dests, loop = geo.rects[0]
        rects = [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]  # one rectangle (--one-rect): the code is the same
        hub_set, core = bench.crs([geo.ctrl]), ttnn.CoreCoord(*geo.ctrl)
        fmt = {"f": (ttnn.float32, 4096), "b": (ttnn.bfloat16, 2048)}
        hub_cbs = [fp.cb_descriptor(i, *fmt[f], n, hub_set) for i, f, n in fl.HUB_CBS.values()]
        route_sems = [fp.semaphore_descriptor(k, hub_set) for k in (0, 1, 2, 3, 4, 5, 6, ids.handoff, ids.reads, ids.prefetch, ids.proj)]

        # ---- the route hub's parts: a GDN launch with its output projection, a tail and a projection (OneShot.pieces's defines)
        names = {**osh.HUB, **fl.ACT, **fl.SIZES, "MAX_PAYLOAD": payload, "PAIRS": 1, "LAYERS": 1, "STAMP_WORDS": fl.STAMP_WORDS, "GAMMA_ADDRS": "0",
                 "ONESHOT": 1, **{k: c[0] for k, c in fl.HUB_CBS.items()}}
        defines = [(k, str(v)) for k, v in names.items()] + [("TAIL_READ", "1"), ("GDN_PROJ", "1"), ("GDN_OUT", "1"), ("INPUT_SEM", str(ids.handoff)),
                                                             ("INPUT_COUNT", str(HEADS)), ("READS_SEM", str(ids.reads)), ("PREFETCH_SEM", str(ids.prefetch))]
        ranks = []
        for rank, (coordinate, node) in enumerate(lines.ranks()):
            one = [gamma.buffer_address(), gated.buffer_address(), 0, 0, attn.buffer_address(), attn.buffer_address(), 1, 40, 40]
            ranks.append(types.SimpleNamespace(coordinate=coordinate, node=node, hub_rt=[1, rank, hub, act, *sem_addrs, 0, 40, 40, 40, fl.S, fl.S, 1, *rects, *one]))
        r = types.SimpleNamespace(ranks=ranks, hub_ct=fp.accessor_args(gamma) + fp.accessor_args(gated), steps=1, stride=0, hub=hub_set, hub_core=core,
                                  lines=lines)

        # ---- the QSA hub's parts (its own core, qstep.second_hub; QsaStep.pieces's, as mock_hubs.py rebuilds them)
        q2 = qstep.second_hub(geo)
        q_noc = tuple(geo.noc[tuple(q2)]) if hasattr(geo, "noc") else (0, 0)
        qcore_, q_set, H, QH = ttnn.CoreCoord(*q2), bench.crs([q2]), qstep, qstep.QH
        f, b = (ttnn.float32, 4096), (ttnn.bfloat16, 2048)
        qcbs = [fp.cb_descriptor(index, *fm, pages, q_set) for index, fm, pages in (
            (H.H_VG, f, 1), (H.H_VH, f, 1), (H.H_VB, b, 1), (H.H_TOK, b, 4), (H.H_OUT, b, 2), (H.H_VF, f, 1), (H.H_O2, f, 1), (H.H_X2, f, 9),
            (H.H_SS, f, 9), (H.H_RC, f, 9), (H.H_M, f, 2), (H.H_O1, b, 3), (H.H_Q, b, 2), (H.H_O3, b, 1))]
        qsems = [fp.semaphore_descriptor(k, q_set) for k in (ids.attention_sem0, ids.attention_sem0 + 1, ids.handoff)]
        eps_bits = struct.unpack("<I", struct.pack("<f", 1e-6))[0]
        compute_ct = [H.H_VG, H.H_VH, H.H_VB, H.H_TOK, H.H_OUT, QH["PART"], QH["GATE"], H.H_VF, H.H_O2, QH["OUTP"], H.H_X2, H.H_SS, H.H_RC, H.H_M, H.H_O1, H.H_Q,
                      QH["SLOT"], QH["W"], QH["ONES"], QH["GATEF"], eps_bits, QH["SS"], QH["CS"], H.H_O3]
        qdefines = [("FRONT", "1"), ("STEP", "1"), ("MAX_PAYLOAD", str(payload)), ("QC_SEM0", str(ids.attention_sem0)), ("HANDOFF_SEM", str(ids.handoff)),
                    ("HANDOFF_X", str(geo.ctrl_noc[0])), ("HANDOFF_Y", str(geo.ctrl_noc[1]))]
        qranks = []
        for rank, (coordinate, node) in enumerate(lines.ranks()):
            front = [3, *[attn.buffer_address()] * 5, 0, 0, attn.buffer_address(), attn.buffer_address()]
            hc = fp.compute_kernel(f"{fl.KDIR}/qc_hub_compute.cpp", q_set, compute_ct, [(qcore_, [hub, fl.S, 0, QH["RING"]])], qdefines[:2],
                                   fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True, unpack_to_dest_fp32=[H.H_VF])
            qranks.append(types.SimpleNamespace(coordinate=coordinate, node=node, hub_rt=[rank, hub, hub, *sem_addrs, fl.S, qcore.K, 0, 0, 1, *rects, *front],
                                                hub_compute=hc))
        a = types.SimpleNamespace(ranks=qranks, hub=q_set, hub_core=qcore_, hub_defines=qdefines, hub_dm_ct=[H.H_TOK, H.H_OUT, H.H_O2, H.H_O1, H.H_Q, H.H_O3])
        q = hop.qsa_hub(a)

        # the second session's best build's defines on both hubs (serving.install: --qsa-relay --qsa-pack --qsa-tail-proj)
        relay = [("PD_QSA_RELAY", "1"), ("PD_RELAY_X", str(q_noc[0])), ("PD_RELAY_Y", str(q_noc[1])), ("PD_RELAY_XIN", str(QH["XIN"])), ("PD_QSA_PACK", "1"),
                 ("PD_FRONT", "1")]

        def build(make_kernels, cbs, sem_list, fab_core):
            before = cache_dirs()
            prog = ttnn.MeshProgramDescriptor()
            for rank, (coordinate, node) in enumerate(lines.ranks()):
                seed = fp.program_descriptor(make_kernels(rank, [], []), cbs=cbs, semaphores=sem_list)
                bwd = ttnn.setup_fabric_connection(node, lines.nodes[rank - 1], 0, seed, fab_core) if rank > 0 else []
                fwd = ttnn.setup_fabric_connection(node, lines.nodes[rank + 1], 0, seed, fab_core) if rank + 1 < len(lines.nodes) else []
                prog[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(kernels=make_kernels(rank, fwd, bwd), semaphores=list(seed.semaphores),
                                                                                              cbs=list(cbs))
            ttnn.generic_op(tensors, prog)
            ttnn.synchronize_device(mesh)
            return packed(cache_dirs() - before)

        base = {}
        for label, switches in BUILDS.items():
            options = install.Options(**{name: True for name in switches})
            extra = [*relay, *install.hub_defines(options, osh.HUB["ATTN_OFF"], chain.area())]
            if options.qsa_local_list:
                extra.append(("PD_QSA_LOCAL_LIST", "1"))
            if options.pack_gdn:
                extra.append(("PD_PACK_GDN", "1"))
            if options.pack_tail:
                extra.append(("PD_PACK_TAIL", "1"))
            if options.early_gu:
                extra.append(("PD_EARLY_GU", "1"))
            t0 = time.time()
            h = hop.route_hub(r, defines, has=lop.HAS, on=0, stride=lop.GO_STRIDE)
            h.defines = [*h.defines, *extra]

            def route(rank, fwd, bwd, h=h):
                return hop.route_kernels(r, h, rank, fwd, bwd)

            def qsa(rank, fwd, bwd, extra=extra):
                rk = q.ranks[rank]
                rt = {"ncrisc": [(qcore_, [1, *rk.dm_rt, *bwd])], "brisc": [(qcore_, [1, *rk.dm_rt, *fwd])], "trisc": [(qcore_, [1, *rk.trisc_rt])]}
                return builder.unified_kernel(lop.QSA_HUB_KERNEL, q_set, rt, q.named, q.positional, q.config, [*q.defines, *extra])

            rec = {"defines": [d for d, _ in extra]}
            for hub_name, (sizes, md5) in (("route hub", build(route, hub_cbs, route_sems, core)), ("QSA hub", build(qsa, qcbs, qsems, qcore_))):
                sizes, md5 = dict(sorted(sizes.items())), dict(sorted(md5.items()))
                if len(sizes) != 5:
                    raise RuntimeError(f"{label}, {hub_name}: {len(sizes)} new binaries, not a core's five (is the JIT cache fresh?)")
                code = sum(config_ring.align(n) for n in sizes.values())
                rec[hub_name] = {"riscs": sizes, "code": code, "md5": md5}
                base.setdefault(hub_name, code)
                rec[hub_name]["against_base"] = code - base[hub_name]
            results["builds"][label] = rec
            print(f"ONEROWHUBS {label}: " + "; ".join(
                f"{n} code {rec[n]['code']} B ({rec[n]['against_base']:+d} against BASE; " + ", ".join(f"{k} {v}" for k, v in rec[n]["riscs"].items()) + ")"
                for n in ("route hub", "QSA hub")) + f"; {time.time() - t0:.0f} s", flush=True)
            OUT.write_text(json.dumps(results, indent=1))
        left = config_ring.RING_BYTES - max(rec["route hub"]["code"] for rec in results["builds"].values())
        print(f"ONEROWHUBS the largest route hub leaves {left} B of the {config_ring.RING_BYTES}-byte ring for the program's runtime arguments, "
              f"semaphores and buffer configuration", flush=True)
    finally:
        osh.close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
