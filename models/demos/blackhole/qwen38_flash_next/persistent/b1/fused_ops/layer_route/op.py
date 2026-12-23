# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""layer_route, a fused op in the DeepSeek B1 format: every decoder layer's launch (a GDN layer's step and route, today
gdn_route's; a QSA layer's attention and route, today attention_route's) as one program.

Why: tt-metal keeps a program's kernel binaries in the workers' kernel-config ring (70,656 bytes) only while it is the last
program launched.  A route program's largest core (the route hub) holds about 64 KB of binaries, so a step that changes program
at every layer kind drains the previous launch and resends the binaries each time: 16 to 18 us a boundary against 1.7 us
between two launches of one program (NOTES 27, the launch ring).  Here every layer's launch has the same kernels, compile-time
arguments, buffers and semaphores on the same cores; only runtime arguments differ, so the binaries stay loaded.

The program, on every launch:

  * streamers: ``kernels/layer_route_streamer_kernel.cpp``, QsaStreamer then RouteStreamer (rt_variant) on a QSA layer's
    launch, RouteStreamer alone on a GDN layer's (runtime word 1);
  * GDN head cores: ``kernels/layer_route_head_kernel.cpp``, the GdnHead block, idle on a QSA layer's launch (runtime word 0);
  * the QSA hub's core: ``kernels/layer_route_qsa_hub_kernel.cpp``, the QsaHub block, idle on a GDN layer's launch;
  * the route hub: stage3_hubs' RouteHub block with every variant a runtime branch (``has`` all of today's, ``on`` none).

The buffers and semaphores are the union of the two ops' (they were numbered to share: attention_route's and gdn_route's
``ids``).  Each core's runtime arguments are padded to one count for every launch (tt-metal refuses a different count of
runtime arguments for a cached program); an idle block's arguments are zeros.  ``Union.program`` checks every launch's program
against the first one's shape (kernels, compile-time arguments, runtime-argument counts, buffers, semaphores) and refuses a
launch that would be a second program.

The op does not know which layer it runs: it takes the parts (``OneShot.pieces`` with ``uniform="all"``, the ids of
``ids()``; ``QsaStep.pieces``; ``gdn_route.gdn_pieces``) and returns the program.  The schedule is ``persistent/layer_route.py``.
"""

from __future__ import annotations

import types
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.attention_route import op as aop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_route import op as gop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = Path(__file__).resolve().parent / "kernels"
STREAMER_KERNEL = KDIR / "layer_route_streamer_kernel.cpp"
HEAD_KERNEL = KDIR / "layer_route_head_kernel.cpp"
QSA_HUB_KERNEL = KDIR / "layer_route_qsa_hub_kernel.cpp"
HAS = hop.F_ALL & ~hop.F_SIGNAL  # the route hub's variants, every one a runtime branch
GO_STRIDE = hop.go_stride(True)  # 11; a one-step launch's GO values do not depend on it
LINKS = {"route": 0, "attention": 1}
# With split_links, a hub's backward sender takes the other hub's link (each chip-to-chip connection has two): a fabric router
# then carries one direction of one hub's exchanges (it sends, or it receives and passes on), where with one link a hub it sends
# one direction's packets and receives the other's between them.  The four (link, direction) sender channels still have one
# owner each: the route hub (0, forward) and (1, backward), the attention hub (1, forward) and (0, backward).
BACKWARD_LINKS = {"route": 1, "attention": 0}
RISCS = ("ncrisc", "brisc", "trisc")


def ids() -> types.SimpleNamespace:
    """attention_route's buffer and semaphore ids with gdn_route's head ids: the two were numbered to share one program."""

    a, g = aop.ids(), gop.ids()
    if (a.route_sem0, a.handoff) != (g.route_sem0, g.handoff):
        raise RuntimeError("attention_route's and gdn_route's route semaphores or handoff differ: they cannot share a program")
    return types.SimpleNamespace(attention=a.attention, route=a.route, ring=a.ring, route_sem0=a.route_sem0, attention_sem0=a.attention_sem0,
                                 handoff=a.handoff, gdn_sem0=g.gdn_sem0, gdn_cb0=g.gdn_cb0, reads=g.reads, prefetch=g.prefetch, proj=g.proj,
                                 gather=g.gather)


def _by_core(rows) -> dict:
    return {(c.x, c.y): [int(v) for v in args] for c, args in rows}


def _padded(args: list[int], n: int, what: str) -> list[int]:
    if len(args) > n:
        raise RuntimeError(f"{what}: {len(args)} runtime args, more than the program's {n}")
    return args + [0] * (n - len(args))


def shape(program: ttnn.ProgramDescriptor) -> tuple:
    """What makes two launches one program in tt-metal's cache (generic_op's program hash: each kernel's source, cores,
    compile-time arguments, defines, configuration and count of runtime arguments; the buffers; the semaphores), and the count of
    runtime arguments a core, which tt-metal requires to stay the same for a cached program."""

    def config(c):
        fields = ("math_fidelity", "fp32_dest_acc_en", "dst_full_sync_en", "math_approx_mode", "bfp8_pack_precise", "noc", "processor",
                  "noc_mode", "unpack_to_dest_mode")
        def field(f):
            try:
                v = getattr(c, f)
                return str(list(v)) if f == "unpack_to_dest_mode" else str(v)
            except (TypeError, AttributeError):  # a value nanobind cannot convert
                return "?"

        return (type(c).__name__, *(field(f) for f in fields if hasattr(c, f)))

    def cores(crs):
        for cr in crs.ranges():
            lo, hi = getattr(cr, "start", None) or cr.start_coord, getattr(cr, "end", None) or cr.end_coord
            for x in range(lo.x, hi.x + 1):
                for y in range(lo.y, hi.y + 1):
                    yield x, y

    def kernel(k):
        rt = k.runtime_args  # a view indexed [x][y]
        counts = tuple(len(rt[x][y]) for x, y in cores(k.core_ranges))
        return (str(k.kernel_source), str(k.core_ranges), tuple(k.compile_time_args), tuple(map(tuple, k.named_compile_time_args)),
                tuple(map(tuple, k.defines)), config(k.config), counts)

    def cb(c):
        # (the data format does not convert to Python; a buffer's page size follows it)
        return (int(c.total_size), str(c.core_ranges), tuple((int(f.buffer_index), int(f.page_size)) for f in c.format_descriptors))

    def sem(s):
        return (str(s.core_ranges), int(s.initial_value), getattr(s, "id", None))

    return tuple(kernel(k) for k in program.kernels), tuple(cb(c) for c in program.cbs), tuple(sem(s) for s in program.semaphores)


class Union:
    """The parts every launch shares.  The QSA side comes from ``qsa_templates`` (``QsaStep.pieces`` of every QSA layer, built
    with this op's ids before the first launch: only their buffers, compile-time arguments and argument counts are used); the
    GDN side from the first GDN launch (a step's layer 0, which runs before any QSA layer).  ``hold``: gdn_route's (the route
    streams once every head's reads are done with "reads"); ``attention_hold``: attention_route's (the route streams from the
    attention's output projection on)."""

    def __init__(self, qsa_templates: list, *, hold: str = "", attention_hold: bool = False, out_hub: bool = False, split_links: bool = False,
                 qsa_defines=(), donor=None):
        if hold not in gop.HOLDS:
            raise ValueError(f"hold is one of {gop.HOLDS}, got {hold!r}")
        if not qsa_templates:
            raise ValueError("the union needs a QSA layer's parts")
        self.i = ids()
        self.hold, self.attention_hold, self.out_hub = hold, attention_hold, out_hub
        self.split_links = split_links  # the hubs' backward senders on the other hub's link (BACKWARD_LINKS)
        a0 = qsa_templates[0]
        self.a0 = a0
        self.relay = []
        self.hub_extra = []  # more defines of the two hubs alone (serving.install.hub_defines: the one-row hub switches)
        # ``qsa_defines``: defines of the QSA side's kernels alone (the streamers and the QSA hub), the draft layer's PD_QSA_MAXSUB.  ``donor``: another Union
        # (the backbone's) whose GDN heads and route hub this one takes, so that it can run a QSA launch as the program of its own without having seen a GDN launch
        self.qsa_defines, self.donor = list(qsa_defines), donor
        # the QSA streamers' runtime-argument counts: the most any QSA layer gives each core and RISC
        self.qcaps = {risc: {} for risc in RISCS}
        for a in qsa_templates:
            for rank in a.ranks:
                for risc, rows in (("ncrisc", rank.reader), ("brisc", rank.writer), ("trisc", rank.compute)):
                    for c, args in rows:
                        key = (c.x, c.y)
                        self.qcaps[risc][key] = max(self.qcaps[risc].get(key, 0), len(args))
        self.q = hop.qsa_hub(a0)  # the QSA hub block's compile-time arguments (every QSA layer's are the same)
        self.qhub_counts = (len(self.q.ranks[0].dm_rt), len(self.q.ranks[0].trisc_rt))
        self.launches = 0
        self.heads = self.h = None  # the latest GDN launch's heads and route hub block: a QSA launch takes the same compile-time content
        self.shapes = {}  # program shape (rank 0) -> launches: today's step should give one shape from layer 2 on (layers 0 and 1 may differ)

    # ---- the GDN side: a QSA launch copies the latest GDN launch's, so that it is the same program as the launches around it
    def _see_gdn(self, g, r):
        i = self.i
        writer = gop.out_hub_writer(g, r, 0, packed=getattr(self, "pack_gdn", False)) if getattr(g, "out_hub", False) else None
        _, cbs, sems = gop.head_part(g, i, r.hub_noc, reads=self.hold == "reads", writer=writer)
        steps, strides = getattr(g, "steps", 1), getattr(g, "strides", {"ncrisc": 0, "brisc": 0, "trisc": 0})
        if steps != 1:
            raise RuntimeError("layer_route runs one layer a launch")
        named = {"ncrisc": {"gdn_cb0": i.gdn_cb0, "gdn_sem0": i.gdn_sem0, "reads_signal": int(self.hold == "reads"), "reads_sem": i.reads,
                            "proj_sem": i.proj, "hub_x": r.hub_noc[0], "hub_y": r.hub_noc[1]},
                 "brisc": {"gdn_cb0": i.gdn_cb0, "gdn_gsem": i.gather, "handoff_sem": i.handoff, "hub_x": r.hub_noc[0], "hub_y": r.hub_noc[1]},
                 "trisc": {"gdn_cb0": i.gdn_cb0}}
        for risc in named:
            named[risc].update(steps=steps, head_stride=strides[risc])
        counts = {"ncrisc": {k: len(v) for k, v in _by_core(g.reader).items()},
                  "brisc": {k: len(v) for k, v in _by_core(writer or g.writer).items()},
                  "trisc": {k: len(v) for k, v in _by_core(g.compute).items()}}
        self.heads = types.SimpleNamespace(core_set=g.core_set, cores=list(g.cores), named=named,
                                           positional={"ncrisc": g.reader_ct, "brisc": g.writer_ct}, config=g.compute_config,
                                           defines=list(g.defines), cbs=list(cbs), sems=list(sems), counts=counts)

    def _route_hub(self, r, gdn: bool):
        defines = hop.gdn_hub_defines(r, self.i, self.hold) if gdn else list(r.hub_defines)
        h = hop.route_hub(r, defines, has=HAS, on=0, stride=GO_STRIDE)
        h.defines = [*h.defines, *self.relay, *self.hub_extra]
        if gdn:
            self.h = h
            return h
        if self.h is None:
            raise RuntimeError("layer_route: the first launch must be a GDN layer's (a QSA launch copies the latest GDN launch's heads and hub)")
        # one route hub binary: the GDN launch's semaphores and tensor accessors (a QSA layer's steps lack F_READS and F_OUT, so
        # neither is used there)
        if h.defines != self.h.defines or h.config is None:
            raise RuntimeError("the route hub's kept defines differ between the layer kinds")
        h.named, h.positional, h.config = self.h.named, self.h.positional, self.h.config
        return h

    # ---- the program
    def program(self, r, *, a=None, g=None, lead: bool = False, route_only: bool = False) -> ttnn.MeshProgramDescriptor:
        """One layer's launch: ``a`` (a QSA layer's attention parts) or ``g`` (a GDN layer's step parts), and ``r`` (its route's,
        ``OneShot.pieces`` with ``uniform="all"``, ``ids()``'s route ids and a forced ring).  ``lead``: neither, a lead launch
        (``OneShot.pieces(lead=True)``: the route's tail alone), with the heads and the QSA hub idle as in a QSA launch; it takes
        the route hub's and the heads' shape from the latest GDN launch, so one must have run."""

        donor = getattr(self, "donor", None)
        if donor is not None:
            self.heads, self.h = donor.heads, donor.h
        if lead or route_only:
            # route_only: a layer's route alone, its attention having run as today's programs (a comparison branch, or a prefix
            # the launches do not take): the hub reads the attention's output from its tensor, as a route launch of its own does
            if a is not None or g is not None:
                raise ValueError("a lead launch has no attention parts")
            if self.heads is None or self.h is None:
                raise RuntimeError("layer_route: a lead launch needs a GDN launch first (the heads' and the route hub's shape)")
        elif (a is None) == (g is None):
            raise ValueError("a launch is a QSA layer's (a) or a GDN layer's (g)")
        i = self.i
        if getattr(r, "uniform", False) != "all":
            raise RuntimeError("layer_route needs the route's parts in the uniform layout of every kind (OneShot.pieces uniform='all')")
        if r.steps != 1:
            raise RuntimeError("layer_route runs one layer a launch")
        a0 = self.a0
        if (r.f_dtype, r.f_tile, r.ring) != (a0.f_dtype, a0.f_tile, i.ring):
            raise RuntimeError(f"the route's ring ({r.f_dtype}, {r.f_tile}, {r.ring}) is not the shared one ({a0.f_dtype}, {a0.f_tile}, {i.ring})")
        gdn = g is not None
        if gdn:
            gop.check(g, r, i)
            self._see_gdn(g, r)
        elif a is not None:
            aop.check(a, r, i)
        h = self._route_hub(r, gdn)
        heads = self.heads
        q = hop.qsa_hub(a) if a is not None else self.q
        if (q.named, q.positional, q.defines) != (self.q.named, self.q.positional, self.q.defines):
            raise RuntimeError("the QSA hub block's compile-time arguments differ between QSA layers")
        streamer_named = self._streamer_named(r)
        stream_config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
                                                     dst_full_sync_en=True)  # attention_route's: the attention keeps up to eight fp32 tiles in dest
        if r.fidelity != ttnn.MathFidelity.HiFi4:
            raise RuntimeError("one compute configuration on the streamers: the route's fidelity must be the attention's (HiFi4)")
        cbs = (list(r.hub_cbs) + list(a0.stream_cbs) + [a0.f_cb, a0.act_cb] + list(getattr(r, "helper_f_cbs", [])) + list(r.stream_cbs)
               + list(a0.hub_cbs) + heads.cbs)
        sems = (list(r.sems) + list(a0.sems) + [fp.semaphore_descriptor(i.handoff, r.hub)] + heads.sems
                + [fp.semaphore_descriptor(i.reads, r.hub), fp.semaphore_descriptor(i.prefetch, r.st), fp.semaphore_descriptor(i.prefetch, r.hub)])
        out = ttnn.MeshProgramDescriptor()
        for rank, rk in enumerate(r.ranks):
            # the streamers: [the route's first argument, the layer kind, the QSA block's (padded), the route block's]
            rt = {}
            for risc, rrows in (("ncrisc", rk.reader), ("brisc", rk.writer), ("trisc", rk.compute)):
                qrows = _by_core(getattr(a.ranks[rank], {"ncrisc": "reader", "brisc": "writer", "trisc": "compute"}[risc])) if a is not None else {}
                rows = []
                for c, args in rrows:
                    key = (c.x, c.y)
                    # a helper core (the route's alone: no QSA part in any launch) has no QSA arguments and never runs the attention
                    cap = self.qcaps[risc].get(key, 0)
                    qargs = _padded(qrows.get(key, []), cap, f"QSA {risc} {key}")
                    rows.append((c, [2 + cap, int(a is not None and key in self.qcaps[risc]), *qargs, *[int(v) for v in args]]))
                rt[risc] = rows
            stream = builder.unified_kernel(STREAMER_KERNEL, r.st, rt, streamer_named, {"brisc": r.writer_ct[2:]}, stream_config, [*self.relay, *self.qsa_defines])
            # the GDN heads: [1, their args] on a GDN launch, [0, zeros] on a QSA one
            if gdn:
                writer = gop.out_hub_writer(g, r, rank, packed=getattr(self, "pack_gdn", False)) if getattr(g, "out_hub", False) else g.writer
                hrows = {"ncrisc": _by_core(g.reader), "brisc": _by_core(writer), "trisc": _by_core(g.compute)}
            head_rt = {}
            for risc in RISCS:
                rows = []
                for c in heads.cores:
                    key = (c.x, c.y)
                    n = heads.counts[risc][key]
                    rows.append((c, [1, *_padded(hrows[risc][key], n, f"head {risc} {key}")] if gdn else [0] * (1 + n)))
                head_rt[risc] = rows
            head_defs = list(heads.defines)
            if getattr(self, "release_reads", False):
                head_defs.append(("PD_RELEASE_READS", "1"))
            if getattr(self, "state_trid", False):
                head_defs.append(("PD_STATE_TRID", "1"))
            if getattr(self, "share_conv", False):
                head_defs.append(("PD_SHARE_CONV", "1"))
            if getattr(self, "qk_first", False):
                head_defs.append(("PD_QK_FIRST", "1"))
            if getattr(self, "head_ready", False):
                head_defs.append(("PD_HEAD_READY", "1"))
            head = builder.unified_kernel(HEAD_KERNEL, heads.core_set, head_rt, heads.named, heads.positional, heads.config, head_defs)

            def qsa_hub(fwd, bwd):
                n_dm, n_tr = self.qhub_counts
                dm = [1, *_padded(q.ranks[rank].dm_rt, n_dm, "QSA hub")] if a is not None else [0] * (1 + n_dm)
                tr = [1, *_padded(q.ranks[rank].trisc_rt, n_tr, "QSA hub compute")] if a is not None else [0] * (1 + n_tr)
                core = a0.hub_core
                qrt = {"ncrisc": [(core, dm + list(bwd))], "brisc": [(core, dm + list(fwd))], "trisc": [(core, tr)]}
                return builder.unified_kernel(QSA_HUB_KERNEL, a0.hub, qrt, self.q.named, self.q.positional, self.q.config, [*self.q.defines, *self.relay, *self.hub_extra, *self.qsa_defines])

            kernels = stream + head
            seed = fp.program_descriptor(kernels + qsa_hub([], []) + hop.route_kernels(r, h, rank), cbs=cbs, semaphores=sems)
            fab = {}
            for name, core, p in (("route", r.hub_core, r), ("attention", a0.hub_core, a0)):
                node, nodes = p.ranks[rank].node, p.lines.nodes
                back = BACKWARD_LINKS[name] if self.split_links else LINKS[name]
                bwd = ttnn.setup_fabric_connection(node, nodes[rank - 1], back, seed, core) if rank > 0 else []
                fwd = ttnn.setup_fabric_connection(node, nodes[rank + 1], LINKS[name], seed, core) if rank + 1 < len(nodes) else []
                fab[name] = (fwd, bwd)
            desc = ttnn.ProgramDescriptor(kernels=kernels + qsa_hub(*fab["attention"]) + hop.route_kernels(r, h, rank, *fab["route"]),
                                          semaphores=list(seed.semaphores), cbs=list(cbs))
            if rank == 0:
                s = shape(desc)
                if s not in self.shapes and self.shapes:
                    last = next(reversed(self.shapes))
                    print(f"layer_route: launch {self.launches} ({'GDN' if gdn else 'lead' if lead else 'route only' if route_only else 'QSA'}) is program {len(self.shapes) + 1}: "
                          + _first_difference(last, s), flush=True)
                self.shapes[s] = self.shapes.get(s, 0) + 1
                if len(self.shapes) > 4:
                    raise RuntimeError("layer_route: more than four programs (a step should give one from layer 2 on)")
            out[ttnn.MeshCoordinateRange(rk.coordinate, rk.coordinate)] = desc
        self.launches += 1
        return out

    def _streamer_named(self, r) -> dict:
        i, a0 = self.i, self.a0
        reader, compute = r.reader_ct, r.compute_ct
        return {
            "ncrisc": {"qsa_k_cb": i.attention["K"], "qsa_in_cb": i.attention["IN"], "f_cb": i.attention["F"], "f_ring": i.ring,
                       "route_w_cb": i.route["W"], "route_go_from_ids": reader[2], "route_fch": reader[3], "route_f_depth": reader[4],
                       "route_w_depth": reader[5], "route_f_depth_w": reader[6], "route_ph": reader[7],
                       "route_f_hold_sem": i.prefetch + 1 if self.hold == "reads" else 0, "route_hold": int(self.attention_hold)},
            "brisc": {"qsa_out_cb": i.attention["OUT"], "qsa_done_sem0": i.attention_sem0, "qsa_done_sem1": i.attention_sem0 + 1,
                      "route_out_cb": i.route["OUT"], "route_done_sem0": i.route_sem0},
            "trisc": {**{f"qsa_{k.lower()}_cb": v for k, v in i.attention.items() if k != "F"}, "f_cb": i.attention["F"], "f_ring": i.ring,
                      "route_w_cb": i.route["W"], "route_act_cb": i.route["ACT"], "route_out_cb": i.route["OUT"], "route_go_off": compute[4],
                      "route_hp": compute[5], "route_pairs": compute[6], "route_w_fidelity": getattr(r, "w_fidelity", 0)},
        }


def _first_difference(a: tuple, b: tuple) -> str:
    names = ("kernels", "buffers", "semaphores")
    for name, x, y in zip(names, a, b):
        if len(x) != len(y):
            return f"{name}: {len(x)} against {len(y)}"
        for k, (u, v) in enumerate(zip(x, y)):
            if u != v:
                fields = ("source", "cores", "positional CT args", "named CT args", "defines", "configuration", "runtime-arg counts")
                if name == "kernels":
                    which = [f for f, p, q in zip(fields, u, v) if p != q]
                    return f"kernel {k} ({u[0].rsplit('/', 1)[-1]}): {', '.join(which)}"
                return f"{name} {k}: {u} against {v}"
    return "no difference found"
