# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""gdn_route, a fused op in the DeepSeek B1 format: one GDN layer's step (conv, gates, the delta-rule state update, the gated
norm: today's ``gdn_step``) and its route (its output projection, the attention GR write, the MLP GR read, the MoE, the MLP GR
write, the next layer's read) as one launch instead of two.

Head cores (twelve idle cores, one value head each): one unified kernel, ``kernels/gdn_route_head_kernel.cpp``, which runs the
GdnHead block (``unified_kernels/gdn_head.hpp``, generated from gdn_step's kernels) and then raises the route hub's input
semaphore once (``unified_kernels/handoff.hpp``).  Streamer cores: ``kernels/gdn_route_streamer_kernel.cpp``, the RouteStreamer
block alone.  Route hub: its kernels as in the route launch, built with ``INPUT_SEM`` and ``INPUT_COUNT`` (one count a head
core), so it reads the gated output only once every head has written its part.  The head cores share no core with the
streamers or the hub, so each block keeps its own buffers, compute configuration and semaphores.

The op does not know which layer it runs or why: it takes the two launches' parts (``g``: the GDN step's, from
``persistent/gdn_route.py``'s ``gdn_pieces``; ``r``: ``OneShot.pieces`` built with ``input_sem`` and ``input_count``) and returns
the program.  Flash-Next's schedule is ``persistent/gdn_route.py``.

Several steps (``g.steps`` and ``r.steps``, the same): the launch runs that many GDN layers one after another, each a GDN
layer followed by a GDN layer.  The heads run the block once a step on their own arguments; the hubs run in their RUN_STEPS mode (a
step's GO values ``r.stride`` apart, per-step arguments, alternating L1 slots) and set the heads' ``proj`` semaphore once the
next layer's projection is written, with the streamers' writes of it acknowledged (``tensor_ack``)."""

from __future__ import annotations

import types
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = Path(__file__).resolve().parent / "kernels"
HEAD_KERNEL, STREAMER_KERNEL = KDIR / "gdn_route_head_kernel.cpp", KDIR / "gdn_route_streamer_kernel.cpp"
LINKS = {"route": 0}


def ids() -> types.SimpleNamespace:
    """Semaphore ids, numbered as attention_route's so that both ops can later share one program: the route's 0..6, (7 and 8
    are attention_route's), the handoff 9 on the route hub, the GDN heads' two from 10.  Buffers: the head cores hold no other
    block, so the GdnHead block's 29 ids start at 0 there.  ``reads`` (12, the hub) and ``prefetch`` (13, the streamers): the
    ``reads`` hold.  ``proj`` (14, the head cores): with several steps, the hub's count of the projections written.  The MTP
    verify rows' block (GdnRowsHead, ``gdn_route.gdn_rows_pieces``) takes 31 buffer ids from ``gdn_cb0`` (0..31 without 28) and
    one semaphore, ``gdn_sem0`` (the column-block exchange); no new ids."""

    sem = builder.Ids(16)
    route_sems = sem.range("route.done", 7)
    sem.range("attention.done", 2)  # reserved: attention_route's
    return types.SimpleNamespace(route_sem0=route_sems, handoff=sem.take("handoff"), gdn_sem0=sem.range("gdn", 2), gdn_cb0=0,
                                 reads=sem.take("reads"), prefetch=sem.take("prefetch"), proj=sem.take("proj"),
                                 gather=sem.take("gather"))  # gather: the head split's o gather on the head cores (NOTES.md 25)


def check(g, r, i):
    if not r.pre:
        raise RuntimeError("a GDN layer's route launch runs its output projection first (OneShot.pieces with pre): there is no gated input to wait for")
    if r.input_sem != i.handoff or r.input_count != len(g.cores):
        raise RuntimeError(f"the route hub must wait on semaphore {i.handoff} for {len(g.cores)} counts (got {r.input_sem}, {r.input_count})")
    heads = {(c.x, c.y) for c in g.cores}
    streamers = {(c.x, c.y) for c, _ in r.ranks[0].reader}
    if heads & streamers or (r.hub_core.x, r.hub_core.y) in heads:
        raise RuntimeError("a head core is also a streamer or the route hub")
    # The hub's multicasts (the activations, GO, the "reads" hold's prefetch semaphore) cover the whole grid, head cores
    # included.  They land in L1 tensors, which the allocator reserves at the same address on every core, and in semaphore
    # slots the heads do not use, so the heads' buffers stay apart from them.
    if g.sem0 != i.gdn_sem0 or g.cb0 != i.gdn_cb0:
        raise RuntimeError("the GDN step's parts were not built with this op's ids")
    if getattr(g, "steps", 1) != getattr(r, "steps", 1):
        raise RuntimeError(f"the heads run {getattr(g, 'steps', 1)} steps and the route {getattr(r, 'steps', 1)}")


HOLDS = ("", "go", "reads")


def streamer_named(r, hold: str = "", i=None) -> dict:
    """The streamer kernel's named CT args, from the route's parts.  ``hold``: when the route's fixed weights start to stream.
    "" at once, beside the GDN step; "go" at the hub's first GO (the output projection, once every head's gated part is in), so
    the heads have DRAM to themselves; "reads" once every head's reader is done with DRAM (the hub sets ``prefetch``)."""

    reader, compute = r.reader_ct, r.compute_ct
    uniform = getattr(r, "uniform", False)  # OneShot.pieces(uniform=True): one shape for every GDN kind (its third tail phase, the tensor)
    return {
        "ncrisc": {"f_cb": reader[0], "route_w_cb": reader[1], "route_go_from_ids": reader[2], "route_fch": reader[3], "route_f_depth": reader[4],
                   "route_w_depth": reader[5], "route_f_depth_w": reader[6], "route_ph": reader[7], "route_ids_phase": reader[8], "f_ring": r.ring,
                   "route_f_hold": 1 if hold == "go" else 0, "route_f_hold_sem": (i or ids()).prefetch + 1 if hold == "reads" else 0},
        "brisc": {"route_out_cb": r.writer_ct[0], "route_done_sem0": r.writer_ct[1], "route_tensor_out": 1 if uniform else r.proj,
                  "route_tensor_ack": getattr(r, "tensor_ack", 0)},
        "trisc": {"f_cb": compute[0], "route_w_cb": compute[1], "route_act_cb": compute[2], "route_out_cb": compute[3], "route_go_off": compute[4],
                  "route_hp": compute[5], "route_pairs": compute[6], "route_tail": 3 if uniform else (3 if r.proj else 2) if r.tail else 0,
                  "route_pre": r.pre, "f_ring": r.ring, "route_stride": getattr(r, "stride", 0), "route_w_fidelity": getattr(r, "w_fidelity", 0)},
    }


def head_part(g, i, hub_noc, reads: bool = False, writer=None) -> tuple[list, list, list]:
    """The head cores' share of the program: (kernels, buffers, semaphores).  Also what a standalone check of the block runs.
    ``reads``: NCRISC raises the hub's ``reads`` semaphore when its reads are done.  ``writer``: the writer's runtime args, if not
    ``g.writer`` (a chip's own, ``out_hub_writer``)."""

    steps, strides = getattr(g, "steps", 1), getattr(g, "strides", {"ncrisc": 0, "brisc": 0, "trisc": 0})
    if getattr(g, "out_hub", False) and writer is None:
        raise ValueError("with out_hub the writer's args name a chip's hub slot: pass a chip's own (out_hub_writer)")
    head = {"ncrisc": {"gdn_cb0": i.gdn_cb0, "gdn_sem0": i.gdn_sem0, "reads_signal": int(reads), "reads_sem": i.reads, "proj_sem": i.proj,
                       "hub_x": hub_noc[0], "hub_y": hub_noc[1]},
            "brisc": {"gdn_cb0": i.gdn_cb0, "gdn_gsem": i.gather, "handoff_sem": i.handoff, "hub_x": hub_noc[0], "hub_y": hub_noc[1]},
            "trisc": {"gdn_cb0": i.gdn_cb0}}
    for risc in head:
        head[risc].update(steps=steps, head_stride=strides[risc])
    positional = {"ncrisc": g.reader_ct, "brisc": g.writer_ct}
    if getattr(g, "rows", 1) > 1:  # GdnRowsHead (GDN_ROWS): the exchange semaphore, and gdn_rows_scan's compute CT args
        head["brisc"]["gdn_sem0"] = i.gdn_sem0
        positional["trisc"] = g.compute_ct
    kernels = builder.unified_kernel(HEAD_KERNEL, g.core_set, {"ncrisc": g.reader, "brisc": writer or g.writer, "trisc": g.compute}, head,
                                     positional, g.compute_config, g.defines)
    sems = [fp.semaphore_descriptor(i.gdn_sem0 + k, g.core_set) for k in range(2)]
    if getattr(g, "split", 1) > 1:  # the head split: the writer's gather count (GdnHead's CT::gsem)
        sems.append(fp.semaphore_descriptor(i.gather, g.core_set))
    if steps > 1:  # the hub's count of the projections written, set on every core (fl_hub_dm.cpp RUN_STEPS)
        sems.append(fp.semaphore_descriptor(i.proj, g.core_set))
    return kernels, g.cbs, sems


def rk_gated_address(r) -> int:
    """The gated tensor's address in rank 0's hub args (fl_hub_dm.cpp xa + 1); 0 with OneShot.pieces(attn_in_l1=True)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: F401

    rt = r.ranks[0].hub_rt
    return rt[13 + 6 * rt[12] + 1]


def out_hub_writer(g, r, rank: int, *, packed: bool = False) -> list:
    """``g.writer`` with args 2-4 (GDN_OUT_HUB's placeholders) set for chip ``rank``: the route hub's NoC x, y and that chip's X3
    slot (fl_hub_dm.cpp: base + X3_OFF + rank times the gated exchange stride, 3072 when packed)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    slot = r.ranks[rank].hub_rt[2] + fl.HUB["X3_OFF"] + rank * (3072 if packed else fl.SIZES["X3_STRIDE"])
    out = []
    for c, a in g.writer:
        if a[2:5] != [0, 0, 0]:
            raise RuntimeError("the writer's out_hub placeholders are not at args 2-4")
        out.append((c, [*a[:2], *r.hub_noc, slot, *a[5:]]))
    return out


def program(g, r, i=None, *, hold: str = "", hub_blocks: bool = False, has=None, on=None) -> ttnn.MeshProgramDescriptor:
    """``g``: the GDN step's parts (``gdn_pieces``), ``r``: the route's (``OneShot.pieces``), both built with ``ids()``; ``hold`` as
    for ``streamer_named``.  ``hub_blocks``: the route hub runs the RouteHub block (``b1/fused_ops/stage3_hubs``) instead of
    ``fl_hub_*.cpp``, its variants chosen by ``has`` and ``on`` (both None: the launch's own flags, today's code path)."""

    i = i or ids()
    check(g, r, i)
    if hold not in HOLDS:
        raise ValueError(f"hold is one of {HOLDS}, got {hold!r}")
    named = streamer_named(r, hold, i)
    out_hub = getattr(g, "out_hub", False)
    # the buffers and semaphores are the same for every chip; with out_hub the writers args name a chips hub slot, so this first
    # call takes chip 0s, and the loop below builds each chips own kernels
    head_kernels, head_cbs, head_sems = head_part(g, i, r.hub_noc, reads=hold == "reads", writer=out_hub_writer(g, r, 0) if out_hub else None)
    cbs = r.hub_cbs + r.f_cbs + r.stream_cbs + head_cbs
    sems = r.sems + head_sems + [fp.semaphore_descriptor(i.handoff, r.hub)]
    hub_defines = list(r.hub_defines)
    if hold == "reads":  # the hub counts the heads' reads, then sets the streamers' prefetch semaphore (fl_hub_dm.cpp)
        sems += [fp.semaphore_descriptor(i.reads, r.hub), fp.semaphore_descriptor(i.prefetch, r.st), fp.semaphore_descriptor(i.prefetch, r.hub)]
        hub_defines += [("READS_SEM", str(i.reads)), ("PREFETCH_SEM", str(i.prefetch))]
    if getattr(r, "steps", 1) > 1:
        hub_defines += [("PROJ_SEM", str(i.proj))]
    config = builder.compute_config(r.fidelity, fp32_dest=True)  # the route launch's
    positional = {"brisc": r.writer_ct[2:]}  # the route block's tensor accessor (its projection row's tensor)
    if hub_blocks:
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop

        h = hop.route_hub(r, hub_defines, has=has, on=on)
    out = ttnn.MeshProgramDescriptor()
    if out_hub and rk_gated_address(r) != 0:
        raise RuntimeError("the heads write the hub's slot, but the hub's args still name the gated tensor (OneShot.pieces attn_in_l1)")
    for rank, rk in enumerate(r.ranks):
        stream = builder.unified_kernel(STREAMER_KERNEL, r.st, {"ncrisc": rk.reader, "brisc": rk.writer, "trisc": rk.compute}, named, positional, config)
        if out_hub:  # the heads' writer args name this chip's slot
            head_kernels, _, _ = head_part(g, i, r.hub_noc, reads=hold == "reads", writer=out_hub_writer(g, r, rank))

        def hub(fwd, bwd):
            if hub_blocks:  # the block's NCRISC, BRISC and TRISC
                return hop.route_kernels(r, h, rank, fwd, bwd)
            return [fp.reader_kernel(r.hub_source, r.hub, r.hub_ct, [(r.hub_core, rk.hub_rt + list(bwd))], defines=hub_defines),
                    fp.writer_kernel(r.hub_source, r.hub, r.hub_ct, [(r.hub_core, rk.hub_rt + list(fwd))], defines=hub_defines)]

        kernels = stream + head_kernels + ([] if hub_blocks else [rk.hub_compute])
        seed = fp.program_descriptor(kernels + hub([], []), cbs=cbs, semaphores=sems)
        node, nodes = rk.node, r.lines.nodes
        bwd = ttnn.setup_fabric_connection(node, nodes[rank - 1], LINKS["route"], seed, r.hub_core) if rank > 0 else []
        fwd = ttnn.setup_fabric_connection(node, nodes[rank + 1], LINKS["route"], seed, r.hub_core) if rank + 1 < len(nodes) else []
        out[ttnn.MeshCoordinateRange(rk.coordinate, rk.coordinate)] = ttnn.ProgramDescriptor(
            kernels=kernels + hub(fwd, bwd), semaphores=list(seed.semaphores), cbs=list(cbs))
    return out
