# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P_R's QSA launch (stage S5.2, b1/ROWS_PROGRAM.md 5.6): one QSA layer's attention at R rows and its route at R rows in one
program, as the rows program runs a QSA layer.

The launch's cores:

  * the 40 streamers run the union kernel (kernels/rows_union_streamer_kernel.cpp) with the layer-kind word nonzero: the QSA
    rows block (QsaRowsStreamer at R rows, S at the broadcast span's base, its done semaphores 7 and 8), the QSA hold (every
    RISC waits for the last row's GO word, ``last_go``, whose address is the layer-kind word), then the route at R rows
    (gdn_rows' RouteStreamer instantiation: the union's CB ids, the rows in one tile, ROUTE_REDUCE, V in the hub range);
  * hub 2 runs the QSA rows hub in the rows program's layout (PART a buffer of the core, the rings at the one-row hub's offset,
    the raw keys also in the RAW tensor), its fabric connections forward on link 1 and backward on link 0 (plan.LINKS).  Before
    its first handoff it zeroes the GO words of five rows and the union's ready word (``zero_words``: S covers them on the
    streamers); then it writes row r's output into route hub r's ATTN and STAGE slots of the rebased layout and raises hub r's
    handoff semaphore (9);
  * route hubs 0 .. R - 1 (CTRL, then the placement's cores) run RouteHub at R rows in the rebased layout (gdn_rows'
    ``hub_layout(True)``), each a QSA row's step: it waits for its handoff, and its attention-output address is 0, so it reads
    nothing from DRAM and takes the row from ATTN and STAGE (route_hub.hpp, plan.LANDED ROUTE_QSA_INPUT), or with the QSA
    hub's CUT_OUT (``build_qsa(cuts=...)``) the whole row from ATTN, written there in one write, with no copy (address 1);
  * the fabric core runs RouteFabric, forward on link 0 and backward on link 1 (SPLIT_LINKS);
  * with ``aggs``, R aggregators (QsaRowsAgg, the QSA lane's kernel) on the cores given: the head kernel has no aggregator block
    yet (plan.STUBS AGG_IN_HEAD), so P_R's QSA launch puts them on idle cores.

The head cores are not in this launch: S5.3 runs the head kernel in both launch kinds (idle in a QSA launch, its first word 0).

``RowsAttention.program`` builds the QSA side.  ``capture`` takes its pieces while it builds: the streamer block's runtime and
named arguments in place of its kernel, the hub's kernels (as a function of the fabric arguments, built while the capture is
open from each rank's own runtime words, and checked to name that rank and semaphore 7), the aggregators' kernels, the
buffers and the semaphores.  It changes three things P_R needs: the done semaphores are 7 and 8 (the route has 0 to 6), the
aggregators run on the caller's cores, and the QSA side opens no fabric connection of its own (``program`` opens hub 2's on the
links P_R gives it).

The streamers' runtime arguments are [the route's first word, ``last_go``, P_1's restore word, the QSA block's padded to
``caps``, the route's] (QSA_RT_WORDS).  P_1's restore (``program(p1=...)``, union.py's doc) gives the hub range's base on the
streamers and ROUTE_P1_RESTORE to the route hubs, so the launch ends with P_1's words as P_1 expects them.  ``caps`` gives every core's QSA word count a RISC; ``qsa_caps`` takes the most over the parts given.  Every
QSA layer has the same strip plan, so one layer's counts are every QSA layer's; a GDN or lead launch of P_R pads with zeros to
the same counts (``union.union_rt``).
"""

from __future__ import annotations

import contextlib
import types
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder, route_reduce, row_tile
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import plan
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import union as runion
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

RISCS = ("ncrisc", "brisc", "trisc")
QSA_SEM0 = runion.IDS.attention_sem0  # 7: the QSA block's done semaphores in P_R (7 and 8)
HOLD = "reads"  # the route's build in P_R: the GDN launch's reads hold compiled in, off in a QSA launch's runtime words


class QsaSide(types.SimpleNamespace):
    """What ``capture`` took from one RowsAttention.program build: ``p`` (QsaStep.pieces' parts), per rank ``stream`` (the
    streamer block's rt, named args and defines), ``hub`` (the hub's kernels as a function of (fwd, bwd)), ``extra`` (the
    aggregators' kernels), and the launch's ``cbs`` and ``sems``."""


@contextlib.contextmanager
def capture(rows_attn: qr.RowsAttention, *, agg_cores=(), sem0: int = QSA_SEM0):
    """While open, ``rows_attn.program`` builds no program: it records its pieces into the yielded QsaSide (the module's doc)."""

    got = QsaSide(p=None, stream=[], hub=[], extra=[], cbs=None, sems=None, in_place=False, row_tile=False)
    hub_calls = []  # the hub's unified_kernel calls, as frozen_hub makes them
    step = rows_attn.step
    real_pieces = step.pieces
    real_agg = qr.agg_cores

    def pieces(*args, **kw):
        kw.setdefault("sem0", sem0)
        kw.setdefault("ring", runion.IDS.ring)  # the fixed-weight ring the QSA block shares with the route (layer_route's)
        got.p = real_pieces(*args, **kw)
        return got.p

    def unified_kernel(kernel, cores, rt, named, positional=None, config=None, defines=()):
        if Path(kernel) == Path(qr.ROWS_STREAMER):
            fixed = {risc: dict(v) for risc, v in named.items()}
            if (fixed["brisc"].get("qr_done_sem0"), fixed["brisc"].get("qr_done_sem1")) != (0, 1):
                raise RuntimeError("RowsAttention.program's streamer block no longer signals semaphores 0 and 1: revisit capture()")
            fixed["brisc"].update(qr_done_sem0=sem0, qr_done_sem1=sem0 + 1)
            got.stream.append(dict(rt=rt, named=fixed, defines=list(defines), cores=cores))
            return []
        if Path(kernel) == Path(qr.ROWS_HUB):
            named = {risc: dict(v) for risc, v in named.items()}
            for v in named.values():
                if "qr_sem0" in v:
                    if v["qr_sem0"] != 0:
                        raise RuntimeError("RowsAttention.program's hub no longer waits on semaphores 0 and 1: revisit capture()")
                    v["qr_sem0"] = sem0
            hub_calls.append((kernel, cores, {risc: [(c, list(a)) for c, a in v] for risc, v in rt.items()}, named, positional, config,
                              list(defines)))
        return builder.unified_kernel(kernel, cores, rt, named, positional, config, defines)

    def frozen_hub(rank: int, hub_kernels):
        """Rank ``rank``'s hub kernels as a function of its fabric arguments, taken now.  RowsAttention.program's hub_kernels reads
        the rank's runtime words from its loop when called; called after the loop, every rank would get the last rank's, and
        after this capture its semaphores would be 0 and 1 again.  So it is called here, with no fabric arguments, and the
        fabric's are appended later (NCRISC backward, BRISC forward, after the rank's words, as hub_kernels appends them)."""

        hub_calls.clear()
        hub_kernels([], [])
        if len(hub_calls) != 1:
            raise RuntimeError(f"rank {rank}: RowsAttention.program's hub_kernels built {len(hub_calls)} hub kernels, not one")
        kernel, cores, rt, named, positional, config, defines = hub_calls[0]
        for risc in ("ncrisc", "brisc"):
            if len(rt[risc]) != 1 or rt[risc][0][1][0] != rank:
                raise RuntimeError(f"rank {rank}: the hub's {risc} words name rank {rt[risc][0][1][0] if rt[risc] else None}")
            if named[risc].get("qr_sem0") != sem0:
                raise RuntimeError(f"rank {rank}: the hub's {risc} waits on semaphore {named[risc].get('qr_sem0')}, not {sem0}")

        def hub(fwd, bwd):
            words = {"ncrisc": [(c, a + list(bwd)) for c, a in rt["ncrisc"]], "brisc": [(c, a + list(fwd)) for c, a in rt["brisc"]],
                     "trisc": rt["trisc"]}
            return builder.unified_kernel(kernel, cores, words, named, positional, config, defines)

        return hub

    def with_fabric(p, rank, rk, streamer, hub_kernels, cbs, sems=None):
        if rank != len(got.hub):
            raise RuntimeError("RowsAttention.program's ranks out of order")
        got.hub.append(frozen_hub(rank, hub_kernels))
        got.extra.append(list(streamer))
        got.cbs, got.sems = list(cbs), list(p.sems if sems is None else sems)
        return ttnn.ProgramDescriptor()

    saved = (qr.builder, qr.RowsAttention.__dict__["_with_fabric"])
    qr.builder = runion._Module(builder, unified_kernel=unified_kernel)
    qr.RowsAttention._with_fabric = staticmethod(with_fabric)
    qr.agg_cores = (lambda geo: [tuple(c) for c in agg_cores]) if agg_cores else real_agg
    step.pieces = pieces
    try:
        yield got
    finally:
        qr.builder, qr.RowsAttention._with_fabric = saved[0], saved[1]
        qr.agg_cores = real_agg
        del step.pieces
    if got.p is None or len(got.stream) != len(got.hub) or not got.hub:
        raise RuntimeError("RowsAttention.program built no streamer block and hub a rank")


def qsa_caps(stream_rts: list) -> dict:
    """QSA_RT_WORDS: {risc: {(x, y): words}}, the most QSA words each core takes in any of ``stream_rts`` (QsaSide.stream's rt
    dicts, of any ranks and QSA layers)."""

    caps = {risc: {} for risc in RISCS}
    for rt in stream_rts:
        for risc in RISCS:
            for c, args in rt[risc]:
                key = (c.x, c.y)
                caps[risc][key] = max(caps[risc].get(key, 0), len(args))
    return caps


def union_rt(route_rt: dict, qsa_rt: dict | None, caps: dict, hold: int = 0, restore: int = 0) -> dict:
    """The union's runtime args a RISC: [3 + cap, kind, P_1's restore, the QSA block's (``qsa_rt``, or zeros with None) padded to
    the core's cap, the route's]; kind is ``hold`` (``last_go``: the QSA hold's word) and the restore word ``restore`` (the hub
    range's base, or 0) on a core the QSA block runs on, else 0."""

    if qsa_rt is not None and not hold:
        raise ValueError("a QSA launch's layer-kind word is the QSA hold's address")

    out = {}
    for risc in RISCS:
        q = {(c.x, c.y): [int(v) for v in args] for c, args in qsa_rt[risc]} if qsa_rt is not None else {}
        rows = []
        for c, args in route_rt[risc]:
            key = (c.x, c.y)
            cap = caps[risc].get(key, 0)
            mine = q.get(key, [])
            if len(mine) > cap:
                raise RuntimeError(f"QSA {risc} {key}: {len(mine)} words, more than the cap {cap}")
            kind = hold if qsa_rt is not None and key in q else 0
            rows.append((c, [3 + cap, kind, restore if key in q else 0, *mine, *[0] * (cap - len(mine)), *[int(v) for v in args]]))
        if set(q) - {(c.x, c.y) for c, _ in route_rt[risc]}:
            raise RuntimeError(f"QSA {risc}: arguments for cores the route does not run on")
        out[risc] = rows
    return out


def qsa_row_hub_args(dm: list[int], trisc: list[int], row: int, *, act: int, rects, hub_noc, fab_noc, hub0_noc, union: int,
                     in_place: bool = False):
    """Row ``row``'s route hub arguments in a QSA launch (gdn_rows.row_hub_args' for a GDN row): its activation region, the
    multicast's loopback for the rectangle holding it, one handoff to wait for, and in place of the attention output's address
    0 (the QSA rows hub writes the row's halves into ATTN and STAGE) or with ``in_place`` 1 (the whole row at ATTN, CUT_OUT's
    one write); then the row's arguments in place of the fabric connection's."""

    dm, trisc = list(dm), list(trisc)
    n_rects = dm[12]
    if n_rects != len(rects):
        raise RuntimeError("the hub's arguments are not today's rectangles")
    xa = 13 + 6 * n_rects
    if len(dm) != xa + hop.STEP_ARGS:
        raise RuntimeError("one step a launch")
    dm[3] = act + row * fl.ACT_BYTES
    for k, (x0, _y0, x1, _y1, dests, _loop) in enumerate(rects):
        if dm[13 + 6 * k + 4] != dests:
            raise RuntimeError("the hub's arguments are not today's rectangles")
        dm[13 + 6 * k + 5] = int(x0 <= hub_noc[0] <= x1)
    flags = dm[xa + hop.A_FLAGS]
    if flags & (hop.F_OUT | hop.F_READS) or not flags & hop.F_INPUT or dm[xa + hop.A_INPUT] != 1:
        raise RuntimeError(f"a QSA row's step waits for one handoff and has no output projection or reads hold (flags {flags:#x}, "
                           f"handoffs {dm[xa + hop.A_INPUT]})")
    dm[xa + 1] = int(in_place)  # ROUTE_QSA_INPUT
    return dm + [row, *fab_noc, *hub0_noc, union], trisc


def last_go(union: int) -> int:
    """The last row's GO word at any R (the rows' regions end at the union): the QSA hold's word (the module's doc)."""

    return union - fl.ACT_BYTES + fl.ACT["ACT_GO"]


def zero_words(act: int, rows: int) -> list[int]:
    """The words S overwrites that the route reads across launches (ROWS_PROGRAM.md 2.4, rule 2): the GO words of R_MAX rows and
    the union's ready word.  The rows' regions end at the union at every R, so these are the GO words of a launch at any row
    count: a launch at R rows zeroes those of larger R too, which its S covers and a later verify pass at more rows reads."""

    union = act + rows * fl.ACT_BYTES
    out = [union - (qr.R_MAX - r) * fl.ACT_BYTES + fl.ACT["ACT_GO"] for r in range(qr.R_MAX)] + [union + plan.READY]
    if len(out) > qr.ZERO_MAX:
        raise RuntimeError(f"{len(out)} words to zero, more than the hub's {qr.ZERO_MAX}")
    return out


def handoff(geo, hubs, hub_base: int, in_place: bool = False) -> qr.Handoff:
    """Row r's output to route hub r's ATTN and STAGE slots in the rebased layout (with ``in_place`` the whole row at ATTN, STAGE
    0), its semaphore the route's handoff (9)."""

    lay = rop.hub_layout(True)
    return qr.Handoff(hubs=[tuple(geo.noc[tuple(h)]) for h in hubs], attn=hub_base + lay["ATTN_OFF"],
                      stage=0 if in_place else hub_base + lay["STAGE_OFF"], sem=rop.ids().handoff)


def build_qsa(rows_attn, q: int, rows: int, position: int, cache, keys, block, out, *, geo, hubs, hub_base: int, act: int, aggs=(),
              deep: bool = False, xg: bool = False, cuts: int = 0) -> QsaSide:
    """The QSA side of the launch (``capture`` around RowsAttention.program with the rows program's layout and handoff).
    ``xg``: each row's gated values exchanged as soon as the row is gated; ``cuts``: qsa_rows' CUT_* (the hub's, the streamers'
    and the aggregators' parts, as RowsAttention.program splits them); with CUT_OUT the handoff is the one write of the whole row
    at ATTN."""

    in_place = bool(cuts & qr.CUT_OUT)
    with capture(rows_attn, agg_cores=aggs) as qs:
        rows_attn.program(q, rows, position, cache, keys, block, out, deep=deep, agg=bool(aggs), xg=xg, union=True,
                          s_base=hub_base + qr.U["SPAN"], handoff=handoff(geo, hubs, hub_base, in_place), zero_words=zero_words(act, rows),
                          agg_sem=plan.AGG_SEM, cuts=cuts)
    qs.in_place = in_place
    qs.row_tile = bool(cuts & qr.CUT_ROWTILE) and rows > 1
    qs.heads = bool(cuts & qr.CUT_HEADS)
    qs.scuts = cuts & qr.STREAM_CUTS
    return qs


QHUB_LINKS = (plan.LINKS["qhub"]["forward"], plan.LINKS["qhub"]["backward"])
DROPS = ("fabric", "route")


def program(qs: QsaSide, parts, *, geo, hubs, fab, payload: int, tile8: bool = True, reduce: int = 0, links: tuple = rop.SPLIT_LINKS,
            qlinks: tuple = QHUB_LINKS, drop: tuple = (), v_hub=None, caps: dict | None = None, deep: bool = False,
            one_rect: bool = False, p1: tuple | None = None, hub=None, report: dict | None = None) -> ttnn.MeshProgramDescriptor:
    """P_R's QSA launch from the QSA side (``build_qsa``) and the route's parts, one ``OneShot.pieces`` a row (``uniform="all"``,
    the union's route ids ``union.ROUTE_IDS``, a forced ring, the handoff (9) as the input semaphore with one count, ``one.act``
    the rows' activation region in the span).  ``caps``: QSA_RT_WORDS (default this launch's own counts); ``report``: filled
    with the buffers, semaphores and caps, and ``fabric``: every fabric connection (``fabric_rows``).

    ``one_rect``: the route hubs multicast to one rectangle over the same cores (gdn_rows.one_rect_args).  ``p1``: P_1's restore
    at the launch's end, (the hub range's base, hub 2's NoC x y): the streamers' restore word and the route hubs'
    ROUTE_P1_RESTORE (union.p1_hub_defines; it needs RR_ONE).  ``hub``: a GDN launch's route hub block at the same R
    (``stage3_hubs.route_hub``'s result, as gdn_rows builds it): the route hubs take its compile-time arguments (its GO stride
    and the gated tensor's accessor), so both kinds run one hub binary, as layer_route's _route_hub gives a QSA layer the
    latest GDN launch's; a QSA step's flags lack F_READS and F_OUT, so neither is used.  Default: the QSA parts' own.

    ``links`` and ``qlinks`` are the fabric core's and hub 2's (forward, backward) links.  ``drop`` leaves kernels out, for a
    bisection on the chips: "fabric" the fabric core (no route exchange can finish), "route" the route hubs and the fabric core
    (the streamers wait at the QSA hold); either launch does not come back by design, and its post-mortem tells how far hub 2
    got.  Every chip's connections must use distinct routers (a router's worker channel takes one core): checked a rank each."""

    rows = len(parts)
    if rows < 2 or rows != len(hubs):
        raise ValueError("P_R's QSA launch: R >= 2 rows, a route hub a row")
    if set(drop) - set(DROPS):
        raise ValueError(f"drop: {DROPS}, not {drop}")
    no_fab, no_route = bool(set(drop) & {"fabric", "route"}), "route" in drop
    if not no_fab and any(a == b for a, b in zip(links, qlinks)):
        raise ValueError(f"the fabric core's links {links} and hub 2's {qlinks} (forward, backward) share a router")
    i = rop.ids()
    r = parts[0]
    qp = qs.p
    noc = geo.noc
    hub_nocs = [tuple(noc[tuple(h)]) for h in hubs]
    act = r.ranks[0].hub_rt[3]
    union = act + rows * fl.ACT_BYTES
    agg = bool(qs.extra and qs.extra[0])
    # the route at R rows in the rebased layout, its hubs built with the GDN launch's defines (one binary for both kinds)
    moved = rop.rebased_defines()

    def rebased(d):
        if {k for k, _ in d} & set(moved) != set(moved):
            raise RuntimeError(f"the hub defines lack {sorted(set(moved) - {k for k, _ in d})}")
        return [(k, moved.get(k, v)) for k, v in d]

    # the binary: a GDN launch's hub (its reads hold's semaphores among the compile-time arguments); the steps: the QSA layer's
    # own defines, so their flags carry no reads hold (layer_route's _route_hub does the same for a QSA layer)
    gdn = rop.hub_blocks(parts, lambda p: rebased(hop.gdn_hub_defines(p, i, HOLD)), rows)
    if hub is not None:
        if list(hub.defines) != list(gdn[0].defines):
            raise RuntimeError(f"the GDN launch's hub defines are not this launch's: {sorted(set(map(tuple, hub.defines)) ^ set(map(tuple, gdn[0].defines)))}")
        gdn = [hub]
    hs = [hop.route_hub(p, rebased(list(p.hub_defines)), has=rop.HAS, on=0, rows=rows) for p in parts]
    for h in hs:
        if h.defines != gdn[0].defines:
            raise RuntimeError("the route hub's kept defines differ between the GDN and QSA launches at R rows")
    rr = [route_reduce.define(reduce)] if reduce else []
    restore, p1_defines = 0, []
    if p1 is not None:
        restore, hub2_noc = p1
        p1_defines = runion.p1_hub_defines(hub2_noc, reduce)
    named = rop.streamer_named(r, rows, i, HOLD, rop.UNION_V_CB)
    if tile8:
        named = row_tile.add_named(named, rows, row_tile.UNION_IDS)
    if reduce:
        named = route_reduce.add_named(named, rows)
    stream_config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
                                                 dst_full_sync_en=True)
    if r.fidelity != ttnn.MathFidelity.HiFi4:
        raise RuntimeError("the route's fidelity is the streamers' (HiFi4)")
    st = r.st
    if {(c.x, c.y) for c, _ in qs.stream[0]["rt"]["ncrisc"]} != {(c.x, c.y) for c, _ in r.ranks[0].reader}:
        raise RuntimeError("the QSA block and the route run on different streamers")
    # the union's named args: the route's and the QSA block's (as union.qsa_named gives them, which the capture must match)
    if qs.row_tile and not tile8:
        raise ValueError("the QSA block's rows in one tile (CUT_ROWTILE) take the route's row-tile buffers: tile8 on")
    heads, scuts = getattr(qs, "heads", False), getattr(qs, "scuts", 0)
    want = runion.qsa_named(rows, deep=deep, agg=agg, row_tile_=qs.row_tile, heads=heads, scuts=scuts)
    if qs.stream[0]["named"] != want:
        diff = {risc: {k: (qs.stream[0]["named"][risc].get(k), want[risc].get(k)) for k in set(qs.stream[0]["named"][risc]) | set(want[risc])
                       if qs.stream[0]["named"][risc].get(k) != want[risc].get(k)} for risc in RISCS}
        raise RuntimeError(f"the QSA block's named args are not the union's: {diff}")
    qsa_defines = runion.qsa_defines(row_tile_=qs.row_tile, heads=heads, scuts=scuts)
    if qs.stream[0]["defines"] != qsa_defines:
        raise RuntimeError(f"the QSA block's defines {qs.stream[0]['defines']} are not the union's {qsa_defines}")
    named = runion.union_named(named, rows, deep=deep, agg=agg, row_tile_=qs.row_tile, heads=heads, scuts=scuts)
    stream_defines = ([row_tile.DEFINE] if tile8 else []) + rr + qsa_defines + runion.P1_DEFINES
    caps = caps or qsa_caps([s["rt"] for s in qs.stream])
    # buffers: the route hubs', the shared ring (the route's, which the QSA block's must equal), the route's streamer buffers, then
    # the QSA side's (the streamers' attention buffers, hub 2's and PART)
    stream_cbs = rop.stream_buffers(r, rows, st, rop.UNION_V_CB, named["ncrisc"]["maxu"], v_hub)
    if tile8:
        stream_cbs += row_tile.cbs(st, row_tile.UNION_IDS)
    hub_set = rop.bench_crs(hubs)
    fmt = {"f": (ttnn.float32, 4096), "b": (ttnn.bfloat16, 2048)}
    hub_cbs = [fp.cb_descriptor(k, *fmt[f], n, hub_set) for k, f, n in fl.HUB_CBS.values()]
    hub_cbs += route_reduce.hub_cbs(reduce, rows, hub_set)  # ONE: hub 0's staging buffer, on every hub (none without it)
    ring = list(r.f_cbs)
    if len(ring) != 1 or int(ring[0].total_size) != int(qp.f_cb.total_size) or cb_ids(ring) != cb_ids([qp.f_cb]):
        raise RuntimeError(f"the shared ring: the route's {[(cb_ids([c]), int(c.total_size)) for c in ring]}, the QSA block's "
                           f"{cb_ids([qp.f_cb]), int(qp.f_cb.total_size)}")
    qsa_cbs = [c for c in qs.cbs if c is not qp.f_cb]
    if len(qsa_cbs) != len(qs.cbs) - 1:
        raise RuntimeError("the QSA side's buffers do not hold its ring once")
    if qs.row_tile:  # the QSA block's row-tile buffers are the route's (the same ids, formats and pages): keep one of each
        on_st = lambda c: cb_ids([c]) & set(row_tile.UNION_IDS) and _cores(c.core_ranges) == _cores(st)  # not hub 2's PART (15)
        mine = [c for c in qsa_cbs if on_st(c)]
        route8 = [c for c in stream_cbs if on_st(c)]
        key = lambda cs: sorted((tuple(sorted(cb_ids([c]))), int(c.total_size)) for c in cs)
        if key(mine) != key(route8):
            raise RuntimeError(f"the row-tile buffers: the QSA block's {key(mine)}, the route's {key(route8)}")
        qsa_cbs = [c for c in qsa_cbs if not any(c is m for m in mine)]
    cbs = ([] if no_route else hub_cbs) + ring + stream_cbs + qsa_cbs  # no buffers on a core with no kernel
    sems = list(r.sems) + [fp.semaphore_descriptor(i.handoff, hub_set), fp.semaphore_descriptor(i.reads, hub_set),
                           fp.semaphore_descriptor(i.prefetch, st), fp.semaphore_descriptor(i.prefetch, hub_set)] + list(qs.sems)
    check_ids(cbs, sems)
    if report is not None:
        report.update(cbs=cbs, sems=sems, caps=caps, stream_defines=stream_defines, hub_defines=list(gdn[0].defines) + rr + p1_defines)
    out = ttnn.MeshProgramDescriptor()
    for rank, rk in enumerate(r.ranks):
        qk = qp.ranks[rank]
        if str(qk.coordinate) != str(rk.coordinate):
            raise RuntimeError(f"rank {rank}: the QSA side's chip is not the route's")
        rt = union_rt(rop._streamer_rt(r, rank, rows, union, hubs, noc), qs.stream[rank]["rt"], caps, last_go(union), restore)
        stream = builder.unified_kernel(runion.KERNEL, st, rt, named, {"brisc": r.writer_ct[2:]}, stream_config, stream_defines)

        def route(fwd, bwd, rank=rank):
            rtk = {"ncrisc": [], "brisc": [], "trisc": []}
            for k, hub in enumerate(hubs):
                dm, tr = qsa_row_hub_args(hs[k].ranks[rank].dm_rt, hs[k].ranks[rank].trisc_rt, k, act=act, rects=geo.rects, hub_noc=hub_nocs[k],
                                          fab_noc=noc[tuple(fab)], hub0_noc=hub_nocs[0], union=union, in_place=qs.in_place)
                if one_rect:  # one multicast rectangle over the same cores (gdn_rows.one_rect_args)
                    dm = rop.one_rect_args(dm, geo.rects, hub_nocs[k])
                dm += route_reduce.turn_args(reduce, k, hub_nocs)
                core = ttnn.CoreCoord(*hub)
                rtk["ncrisc"].append((core, dm))
                rtk["brisc"].append((core, dm))
                rtk["trisc"].append((core, tr))
            ks = [] if no_route else builder.unified_kernel(hop.ROUTE_KERNEL, hub_set, rtk, gdn[0].named, gdn[0].positional, gdn[0].config,
                                                             list(gdn[0].defines) + rr + p1_defines)
            if no_fab:
                return ks
            fcore = ttnn.CoreCoord(*fab)
            nocs = [int(v) for xy in hub_nocs for v in xy]
            fnamed = {"rf_rows": rows, "rf_max_payload": payload}
            region = r.ranks[rank].hub_rt[2]
            frt = {"ncrisc": [(fcore, [rank, region, *nocs, *bwd])], "brisc": [(fcore, [rank, region, *nocs, *fwd])], "trisc": [(fcore, [])]}
            return ks + builder.unified_kernel(rop.FABRIC_KERNEL, rop.bench_crs([fab]), frt, {"ncrisc": fnamed, "brisc": fnamed, "trisc": {}},
                                               defines=rr)

        kernels = stream + qs.extra[rank]
        seed = fp.program_descriptor(kernels + route([], []) + qs.hub[rank]([], []), cbs=cbs, semaphores=sems)
        nodes, qnodes = r.lines.nodes, qp.lines.nodes
        conn = ttnn.CoreCoord(*fab)
        conns = []  # (who, RISC, direction, link, the connection's arguments)

        def connect(node, to, link, core, who, risc, direction):
            args = ttnn.setup_fabric_connection(node, to, link, seed, core)
            conns.append((who, risc, direction, int(link), [int(v) for v in args]))
            return args

        bwd = fwd = []
        if not no_fab:
            bwd = connect(rk.node, nodes[rank - 1], links[1], conn, "fabric core", "ncrisc", "backward") if rank > 0 else []
            fwd = connect(rk.node, nodes[rank + 1], links[0], conn, "fabric core", "brisc", "forward") if rank + 1 < len(nodes) else []
        qbwd = connect(qk.node, qnodes[rank - 1], qlinks[1], qp.hub_core, "hub 2", "ncrisc", "backward") if rank > 0 else []
        qfwd = connect(qk.node, qnodes[rank + 1], qlinks[0], qp.hub_core, "hub 2", "brisc", "forward") if rank + 1 < len(qnodes) else []
        routers = [c[4][0] for c in conns]  # a connection's first argument: its router's ethernet channel on this chip
        if len(set(routers)) != len(routers):
            raise RuntimeError(f"rank {rank}: two connections on one router: {conns}")
        chip = ttnn.ProgramDescriptor(kernels=kernels + route(fwd, bwd) + qs.hub[rank](qfwd, qbwd), semaphores=list(seed.semaphores),
                                      cbs=list(cbs))
        out[ttnn.MeshCoordinateRange(rk.coordinate, rk.coordinate)] = chip
        if report is not None:  # with the fabric connections' semaphores, a rank each, and each chip's program (config_ring)
            report.setdefault("programs", []).append(chip)
            report.setdefault("final_sems", []).append(list(seed.semaphores))
            report.setdefault("fabric", []).extend((rank, *c) for c in conns)
    return out


def fabric_rows(fabric: list) -> list[str]:
    """``report["fabric"]`` as lines: a connection's rank, core, RISC, direction, link, router (ethernet channel) and its
    semaphore ids on the core (setup_fabric_connection's arguments: the channel, then the core's semaphore ids)."""

    return [f"rank {rank}: {who} {risc} {direction} link {link}, router channel {args[0]}, semaphores {args[1:]}"
            for rank, who, risc, direction, link, args in fabric]


def cb_ids(cbs) -> set:
    return {int(f.buffer_index) for c in cbs for f in c.format_descriptors}


def _cores(crs) -> set:
    out = set()
    for rg in crs.ranges():
        for x in range(rg.start.x, rg.end.x + 1):
            for y in range(rg.start.y, rg.end.y + 1):
                out.add((x, y))
    return out


def sem_ids_on(sems, core) -> list[int]:
    """The semaphore ids a program declares on ``core`` (x, y)."""

    return sorted(int(s.id) for s in sems if tuple(core) in _cores(s.core_ranges))


def check_ids(cbs, sems):
    """No core holds two buffers or two semaphores with one id."""

    for what, items in (("buffer", [(int(f.buffer_index), c.core_ranges) for c in cbs for f in c.format_descriptors]),
                        ("semaphore", [(int(s.id), s.core_ranges) for s in sems])):
        seen = {}
        for k, crs in items:
            for core in _cores(crs):
                if (core, k) in seen:
                    raise RuntimeError(f"core {core} holds {what} {k} twice")
                seen[(core, k)] = True
