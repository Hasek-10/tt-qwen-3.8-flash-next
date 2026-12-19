# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""attention_route, a fused op in the DeepSeek B1 format: one QSA layer's attention and its route (attention GR write, MLP
GR read, MoE, MLP GR write, the next layer's read) as one launch instead of two.

Streamer cores (the 40 of both launches): one unified kernel, ``kernels/attention_route_streamer_kernel.cpp``, which runs the
QsaStreamer block and then the RouteStreamer block on each RISC (``unified_kernels/qsa_streamer.hpp``, ``route_streamer.hpp``).
Both stream their weights through one ring (``F``, ``RING`` tiles), so the route's weights start to stream in while the
attention's output projection consumes its own; every other buffer is a block's own.  Both blocks' buffers on their own
would need about 1,049 KB of the 816 KB left beside today's L1 tensors; with the ring shared they take 789 KB.

Hub cores: the QSA hub (a core of its own) and the route hub keep their kernels (``kernels/qc_hub_*.cpp``, ``fl_hub_*.cpp``),
built with the defines this op passes: the QSA hub's DONE counters move after the route's semaphores, and once the attention
output is written the QSA hub raises ``handoff`` on the route hub (``unified_kernels/handoff.hpp``), which waits for it before
reading the output.  The two hubs' fabric connections are on different links (one open sender a link and direction).

The op does not know which layer it runs or why: it takes the two launches' parts (``pieces`` of QsaStep and OneShot, built with
the ids from ``ids()``) and returns the program.  Flash-Next's schedule is ``persistent/attention_route.py``."""

from __future__ import annotations

import types
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KERNEL = Path(__file__).resolve().parent / "kernels" / "attention_route_streamer_kernel.cpp"
RING = 300  # tiles: the shared weight ring (the route's wrapping ring, BF8)
LINKS = {"route": 0, "attention": 1}


def ids() -> types.SimpleNamespace:
    """Buffer indices on the streamers and semaphore ids for the two blocks."""

    cb, sem = builder.Ids(32), builder.Ids(16)
    attention = {k: cb.take(f"attention.{k}") for k in ("K", "QI", "OUT", "IN", "T", "Q", "E", "ONES", "MASK")}
    attention["F"] = shared = cb.take("F")
    attention["ACT"] = cb.take("attention.ACT")
    route = {"F": shared, "W": cb.take("route.W"), "ACT": cb.take("route.ACT"), "OUT": cb.take("route.OUT")}
    route_sems = sem.range("route.done", 7)  # the route launch uses up to 7 (0..6), the most a GDN layer's launch carries
    return types.SimpleNamespace(attention=attention, route=route, route_sem0=route_sems, attention_sem0=sem.range("attention.done", 2),
                                 handoff=sem.take("handoff"), ring=RING)


def named_args(a, r, i, hold: bool = False) -> dict:
    """The fused kernel's named CT args, from the two blocks' parts.  ``hold``: the route's weights start to stream only when the
    attention reaches its output projection, instead of as soon as the attention's reader is done."""

    reader, compute = r.reader_ct, r.compute_ct
    return {
        "ncrisc": {"qsa_k_cb": i.attention["K"], "qsa_in_cb": i.attention["IN"], "f_cb": i.attention["F"], "f_ring": i.ring,
                   "route_w_cb": i.route["W"], "route_go_from_ids": reader[2], "route_fch": reader[3], "route_f_depth": reader[4],
                   "route_w_depth": reader[5], "route_f_depth_w": reader[6], "route_ph": reader[7], "route_ids_phase": reader[8],
                   "route_hold": int(hold)},
        "brisc": {"qsa_out_cb": i.attention["OUT"], "qsa_done_sem0": i.attention_sem0, "qsa_done_sem1": i.attention_sem0 + 1,
                  "route_out_cb": i.route["OUT"], "route_done_sem0": i.route_sem0, "route_tensor_out": r.proj},
        "trisc": {**{f"qsa_{k.lower()}_cb": v for k, v in i.attention.items() if k != "F"}, "f_cb": i.attention["F"], "f_ring": i.ring,
                  "route_w_cb": i.route["W"], "route_act_cb": i.route["ACT"], "route_out_cb": i.route["OUT"], "route_go_off": compute[4],
                  "route_hp": compute[5], "route_pairs": compute[6], "route_tail": (3 if r.proj else 2) if r.tail else 0, "route_pre": r.pre,
                  "route_w_fidelity": getattr(r, "w_fidelity", 0)},
    }


def check(a, r, i):
    if (a.f_dtype, a.f_tile) != (r.f_dtype, r.f_tile):
        raise RuntimeError(f"the two blocks' weights differ in format ({a.f_dtype}, {a.f_tile} against {r.f_dtype}, {r.f_tile}): no shared ring")
    if a.ring != i.ring or r.ring != i.ring:
        raise RuntimeError(f"both blocks must be built with the shared ring of {i.ring} tiles (attention {a.ring}, route {r.ring})")
    if not a.strip_exact:
        raise RuntimeError("an attention strip holds tiles no unit takes: they would stay in the shared ring ahead of the route's")
    if r.pre:
        raise RuntimeError("a launch with its own output projection is a GDN layer's: it has no attention to fuse")
    if a.ids != i.attention:
        raise RuntimeError("the attention's parts were not built with this op's buffer ids")
    cores = lambda p: sorted((c.x, c.y) for c, _ in p.ranks[0].reader)
    if getattr(r, "helpers", 0):  # the route's helper cores follow its streamers and run no attention (layer_route only)
        if cores(a) != sorted((c.x, c.y) for c, _ in r.ranks[0].reader[: len(r.ranks[0].reader) - r.helpers]):
            raise RuntimeError("the two blocks run on different streamer cores")
    elif cores(a) != cores(r):
        raise RuntimeError("the two blocks run on different streamer cores")


def program(a, r, i=None, *, hold: bool = False, hub_blocks: bool = False, has=None, on=None) -> ttnn.MeshProgramDescriptor:
    """``a``: the attention's parts (QsaStep.pieces), ``r``: the route's (OneShot.pieces), both built with ``ids()``; ``hold`` as for
    ``named_args``.  ``hub_blocks``: both hubs run their blocks (``b1/fused_ops/stage3_hubs``: RouteHub with ``has`` and ``on`` as
    in gdn_route's ``program``, QsaHub) instead of ``fl_hub_*.cpp`` and ``qc_hub_*.cpp``."""

    i = i or ids()
    check(a, r, i)
    cbs = a.stream_cbs + [a.f_cb, a.act_cb] + r.stream_cbs + a.hub_cbs + r.hub_cbs
    sems = r.sems + a.sems + [fp.semaphore_descriptor(i.handoff, r.hub)]
    config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
                                          dst_full_sync_en=True)  # full sync: the attention's compute keeps up to eight fp32 tiles in dest
    if r.fidelity != ttnn.MathFidelity.HiFi4:
        raise RuntimeError("the fused kernel has one compute configuration: the route's fidelity must be the attention's (HiFi4)")
    named = named_args(a, r, i, hold)
    positional = {"brisc": r.writer_ct[2:]}  # the route block's tensor accessor (its projection row's tensor)
    if hub_blocks:
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop

        h, q = hop.route_hub(r, r.hub_defines, has=has, on=on), hop.qsa_hub(a)
    out = ttnn.MeshProgramDescriptor()
    for rank, (ak, rk) in enumerate(zip(a.ranks, r.ranks)):
        rt = builder.fuse_runtime_args([{"ncrisc": ak.reader, "brisc": ak.writer, "trisc": ak.compute},
                                        {"ncrisc": rk.reader, "brisc": rk.writer, "trisc": rk.compute}])
        stream = builder.unified_kernel(KERNEL, a.st, rt, named, positional, config)
        def dm(p, hub_rt, source, ct, defines, fwd, bwd):
            return [fp.reader_kernel(source, p.hub, ct, [(p.hub_core, hub_rt + list(bwd))], defines=defines),
                    fp.writer_kernel(source, p.hub, ct, [(p.hub_core, hub_rt + list(fwd))], defines=defines)]

        def hubs(fab):
            if hub_blocks:  # each block's NCRISC, BRISC and TRISC
                return hop.qsa_kernels(a, q, rank, *fab["attention"]) + hop.route_kernels(r, h, rank, *fab["route"])
            return (dm(a, ak.hub_rt, a.hub_source, a.hub_dm_ct, a.hub_defines, *fab["attention"])
                    + dm(r, rk.hub_rt, r.hub_source, r.hub_ct, r.hub_defines, *fab["route"]))

        kernels = stream + ([] if hub_blocks else [ak.hub_compute, rk.hub_compute])
        seed = fp.program_descriptor(kernels + hubs({"attention": ([], []), "route": ([], [])}), cbs=cbs, semaphores=sems)
        fab = {}
        for name, p in (("route", r), ("attention", a)):
            node, nodes = p.ranks[rank].node, p.lines.nodes
            bwd = ttnn.setup_fabric_connection(node, nodes[rank - 1], LINKS[name], seed, p.hub_core) if rank > 0 else []
            fwd = ttnn.setup_fabric_connection(node, nodes[rank + 1], LINKS[name], seed, p.hub_core) if rank + 1 < len(nodes) else []
            fab[name] = (fwd, bwd)
        out[ttnn.MeshCoordinateRange(ak.coordinate, ak.coordinate)] = ttnn.ProgramDescriptor(
            kernels=kernels + hubs(fab), semaphores=list(seed.semaphores), cbs=list(cbs))
    return out
