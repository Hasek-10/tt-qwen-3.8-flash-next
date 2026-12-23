# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""gdn_rows: a GDN layer's launch at R rows, the MTP verify pass's (NOTES 29b, stage R4), built from the blocks.

A row is a token: row 0 the last accepted token, rows 1..R-1 the drafts, so the rows are R consecutive positions.  The launch:

  * head cores: layer_route's head kernel built with GDN_ROWS = R, the GdnRowsHead block (``gdn_route.gdn_rows_pieces``): rows
    0..R-1 of the layer's projection tile as R sequential tokens on 48 cores (each value head's four state column blocks on four
    cores), every prefix state written, the gated rows written to the block's output tensor (an L1 tile, rows R and up zeros).
    Each head core then raises every row's hub's input semaphore once, so each hub counts the one-row launch's handoffs (one a
    head core), and raises hub 0's reads semaphore once its reads are done;
  * route hubs: one a row (CTRL, then idle cores), each the RouteHub block in its rows mode with every variant a runtime branch.
    Hub r reads row r of the gated tile (the tensor's address plus 32 r: the row in the tile's top faces) and runs its row's
    output projection, gated-residual write and read, router, MLP gated-residual write and the tail, as the one-row hub does.
    Hub 0 also holds the reads hold (it counts the heads' reads, then lets the streamers' weights stream) and merges the rows'
    top-10s into the experts' union;
  * the fabric core: RouteFabric, owning the route's two fabric channels and sending each hub's exchanges to that row's hub on
    the other chips;
  * streamers: RouteStreamer in its rows mode (each weight tile applied to every row, the experts of the rows' union), the
    GDN heads' reads hold on, no helper cores.

The head block is a switch (``head`` of the heads' parts): GdnRowsHead (``gdn_route.gdn_rows_pieces``, define GDN_ROWS, four cores
a head), or GdnHeadRows (``head_rows.pieces``, define GDN_HEAD_ROWS: the served one-row head's operations over the rows, two or four
cores a head; ``placement(..., split=)``), with the same hub signals and the same route.

The route has two switches at R rows, both off by default (``program``'s ``tile8`` and ``reduce``): the rows in one tile on the
streamers (b1/row_tile.py, b1/ROWTILE.md: the define RS_ROW_TILE, its named CT args and two more buffers) and stage S2's
ROUTE_REDUCE mask (b1/route_reduce.py, b1/REDUCE.md: the define on the streamers', the hubs' and the fabric core's kernels, the
reader's two named CT args, with TURN each hub's three turn args, and with H1 a longer hub region, ``regions``).  Neither changes
a sum's operands or their order, and with both off every kernel and argument is the launch's without them.

Three more options at R rows prepare the launch for the rows program (b1/ROWS_PROGRAM.md), all off by default and none changing
a value: ``union_ids`` puts the streamers' W2 units (V) on CB 14 and the rows in one tile's buffers on 15 and 16, above the QSA
attention's ids (0 to 10) that the rows program runs on the same cores; ``links`` gives the fabric core's forward and backward
links (``SPLIT_LINKS``: forward on link 0, backward on link 1, as layer_route's split links give the route hub); ``v_hub`` puts V
in the hub range on the streamers, a buffer backed by the hub-range tensor at an offset, which needs that tensor sharded over
every core (``hub_range``) so that it has the same address on every core and the streamers' own buffers shrink by ``v_bytes``.
A fourth, ``rebase`` (ROUTE_HUB_REBASE), gives the route hubs the rows program's region layout (``hub_layout``): the high part
(XOUT_OFF .. TAIL with one layer's slots, the injection and staging words, then the row scratch and h1's buffer) above the
broadcast span at 503,808, the low part where it is, so the hub region is the one-row launch's 565,376 bytes.  It changes the
hubs' offset defines and nothing else.  A fifth, ``one_rect``, gives the route hubs one multicast rectangle in place of
``geo.rects``' column runs: their bounding rectangle (``one_rect``), whose Tensix cores are the same cores.  It changes the hubs'
runtime arguments and nothing else (b1/REDUCE.md 21 and 22).

At R = 1 the same builder makes the one-row launch as layer_route runs a GDN layer (the GdnHead block with the variant defines
the caller's ``gdn_pieces`` chose, on CTRL's hub with its own fabric channels, the streamers' RouteStreamer instantiation), with
no attention block and no helper cores.  Its hub takes the rectangles of its parts (``OneShot.pieces``): one with
``OneShot.one_rect``, the served launches' switch (b1/REDUCE.md 23).  That is the reference a probe compares the rows with
(b1/probes/gdn_rows_launch_probe.py).

The op takes the launch's parts and returns the program: ``g`` the heads' (``gdn_pieces`` at one row, ``gdn_rows_pieces`` at R),
``parts`` the route's, one ``OneShot.pieces`` a row (``uniform="all"``, a forced ring, the handoff as the input semaphore with one
count a head core), all built with ``ids()``.  ``placement`` picks the cores; ``buffers`` gives each core kind's L1 for buffers.
"""

from __future__ import annotations

import re
import types
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench, bfp
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder, route_reduce, row_tile
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_route import op as gop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

HERE = Path(__file__).resolve().parent
STREAMER_KERNEL = HERE / "kernels" / "gdn_rows_streamer_kernel.cpp"
HEAD_KERNEL = HERE.parent / "layer_route" / "kernels" / "layer_route_head_kernel.cpp"
FABRIC_KERNEL = HERE.parent / "route_rows" / "kernels" / "route_fabric_kernel.cpp"
LINK = 0  # the route's fabric link (gdn_route's LINKS["route"]), both directions
SPLIT_LINKS = (0, 1)  # layer_route's split links for the route's sender: forward on link 0, backward on link 1 (BACKWARD_LINKS)
RH_ROWS_BYTES = 64 + 64 * 5 + 256  # route_hub.hpp's row scratch after the hub region: the descriptor and count, five rows' tens, the union
UNION_BYTES = 256  # the experts' union after the rows' activation regions (a count, then a word a union expert)
V_CB = 4  # the streamers' W2 units at R rows (F, W, ACT and OUT are 0 to 3)
UNION_V_CB = 14  # V with the QSA attention's ids (0 to 10) on the same cores (row_tile.UNION_IDS: 15 and 16)
V_HUB_OFFSET = 0  # V's place in the hub range on a streamer (b1/ROWS_PROGRAM.md 2.4: the range's first 374,336 bytes)
REBASE_HIGH = 503_808  # the route hubs' high part in the rows program's hub range: above the broadcast span (ROWS_PROGRAM.md 2.4)
FINE_DEFINE = ("ROUTE_HUB_FINE", "1")  # the route hubs' finer stamps (b1/REDUCE.md 19): ``program(..., fine=True)``, a probe's build only


def fine_refused(reduce: int) -> str:
    """Why the route hubs' finer stamps cannot go with ROUTE_REDUCE ``reduce`` ('' if they can).  With two they add about 2.3 KB
    to the route hub's BRISC, which puts the program over the 70,656-byte kernel-config buffer at 2 to 5 rows (b1/REDUCE.md 26)."""

    if reduce & route_reduce.TWO:
        return "the finer stamps (fine) and two together are over the route hub's kernel-config buffer (b1/REDUCE.md 26)"
    return ""


def fabric_words() -> dict:
    """route_rows.hpp's fabric core words in bytes from the hub region's base (RF_BASE, RF_COUNT, RF_DONE, RF_DESC, RF_SLOTS,
    RF_SLOT_BYTES, RF_MAX_ROWS), and RF_END, where the last row's two payload slots end.  The counts and RF_DONE are read before a
    launch writes them, and another program's L1 may be there (the one-row QSA launch's S below RF_BASE, b1/REDUCE.md 20), so a
    probe zeroes RF_BASE .. RF_SLOTS on the fabric core once when it builds its rig."""

    text = (Path(__file__).resolve().parents[2] / "unified_kernels" / "route_rows.hpp").read_text()
    out = {}
    for name, expr in re.findall(r"constexpr uint32_t (RF_\w+) = ([^;]+);", text):
        out[name] = int(eval(re.sub(r"\bRF_\w+\b", lambda m: str(out[m.group(0)]), expr), {"__builtins__": {}}))
    out["RF_END"] = out["RF_SLOTS"] + 2 * out["RF_MAX_ROWS"] * out["RF_SLOT_BYTES"]
    return out
HIGH_FROM = "XOUT_OFF"  # the high part's first entry in layer.HUB (MAILBOX .. IDS_OFF, the low part, stay where they are)
ONE_LAYER = ("XOUT_OFF", "KEPT_OFF", "ATTN_OFF")  # layer.HUB's entries with MAX_LAYERS slots: one layer's in the rebased layout
W_SLOTS = 6  # W01 units in the streamers' w_cb ring at R rows
HAS = hop.F_ALL & ~hop.F_SIGNAL  # layer_route's hub build: every variant a runtime branch
ONE_ROW_SPLIT, ROWS_SPLIT = 2, 4  # head cores a value head: the served one-row launch's, and GdnRowsHead's (its only form that fits)
RISCS = ("ncrisc", "brisc", "trisc")


def ids() -> types.SimpleNamespace:
    """gdn_route's ids: the route's semaphores 0 to 6, the handoff 9, the heads' 10 and 11, reads 12, prefetch 13, proj 14,
    gather 15.  The rows form takes no new id: GdnRowsHead exchanges on gdn_sem0, and every hub's handoff is semaphore 9 on its
    own core."""

    return gop.ids()


def placement(geo, rows: int, avoid=(), split: int | None = None) -> types.SimpleNamespace:
    """The launch's cores at ``rows``.  One row: the head split's 24 cores (``head_groups`` at two a head) and CTRL's hub.  R rows:
    GdnRowsHead's 48 cores (four a head; ``split`` another head split, GdnHeadRows' two or four), the R hubs (CTRL, then the first
    idle cores left), and the fabric core (the next one).  ``avoid``: cores another block uses (the QSA hub's).  -> groups, heads
    (in the groups' order), hubs, fab (None at one row), split, and the idle cores left."""

    from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route

    avoid = {tuple(c) for c in avoid}
    split = split or (ONE_ROW_SPLIT if rows == 1 else ROWS_SPLIT)
    groups = gdn_route.head_groups(geo, split, sorted(avoid))
    heads = [tuple(c) for grp in groups for c in grp]
    left = [tuple(c) for c in geo.idle if tuple(c) not in avoid and tuple(c) not in set(heads)]
    if rows == 1:
        return types.SimpleNamespace(groups=groups, heads=heads, hubs=[tuple(geo.ctrl)], fab=None, split=split, idle=left)
    if len(left) < rows:
        raise RuntimeError(f"{rows} rows need {rows} idle cores beside the {len(heads)} head cores (hubs 1 .. R - 1 and the fabric core); "
                           f"{len(left)} are left")
    return types.SimpleNamespace(groups=groups, heads=heads, hubs=[tuple(geo.ctrl)] + left[: rows - 1], fab=left[rows - 1], split=split,
                                 idle=left[rows:])


def regions(rows: int, reduce: int = 0, rebase: bool = False) -> tuple[int, int]:
    """(hub region, activation region) bytes a core at ``rows``: today's, and at R rows the hubs' row scratch after the region
    (and what ROUTE_REDUCE's ``reduce`` mask adds after that, route_reduce.hub_bytes) and R activation regions with the union
    after them.  One set of both serves a one-row launch too (CTRL's, row 0's), and a hub region for a mask serves a launch
    with any mask whose bytes are no more.  ``rebase`` (R rows): the hubs' layout of ``hub_layout(True)``, whose row scratch and
    mask bytes end inside the one-row region, so the region is the one-row launch's (the rows program's hub range)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    if rows == 1:
        if reduce or rebase:
            raise ValueError("ROUTE_REDUCE and the rebased hub layout are rows > 1 modes")
        return osh.HUB_BYTES, fl.ACT_BYTES
    if rebase:
        end = rebased_end(reduce)
        if end > osh.HUB_BYTES:
            raise ValueError(f"the rebased hub layout ends at {end}, past the hub range's {osh.HUB_BYTES} bytes")
        return osh.HUB_BYTES, rows * fl.ACT_BYTES + UNION_BYTES
    return osh.HUB_BYTES + RH_ROWS_BYTES + route_reduce.hub_bytes(reduce), rows * fl.ACT_BYTES + UNION_BYTES


def hub_layout(rebase: bool = False) -> dict:
    """The route hub's region offsets (its defines): oneshot.HUB, or with ``rebase`` the rows program's layout
    (b1/ROWS_PROGRAM.md 2.4, ROUTE_HUB_REBASE): the low part (MAILBOX .. IDS_OFF) where it is, and the high part (XOUT_OFF ..
    TAIL with one layer's slots, then the injection and staging words) from REBASE_HIGH, in the same order and alignment.
    route_hub.hpp puts the row scratch and h1's buffer after STAGE_OFF, so they move with it."""

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    if not rebase:
        return dict(osh.HUB)
    names = list(fl.HUB)
    high = names[names.index(HIGH_FROM):]
    ends = [fl.HUB[n] for n in high[1:]] + [fl.HUB_BYTES]
    out, at = dict(osh.HUB), REBASE_HIGH
    for name, end in zip(high, ends):
        size = end - fl.HUB[name]
        out[name] = at
        at += size // fl.MAX_LAYERS if name in ONE_LAYER else size
    # oneshot.HUB's words after layer.HUB's region: the injection (two 64-byte words), then the staging rows
    for name in ("INJA_OFF", "INJB_OFF", "STAGE_OFF"):
        out[name] = at + osh.HUB[name] - fl.HUB_BYTES
    return out


def rebased_defines() -> dict:
    """{define: value} for the hub offsets ``hub_layout(True)`` moves (the high part's)."""

    today, moved = hub_layout(), hub_layout(True)
    return {k: str(v) for k, v in moved.items() if v != today[k]}


def rebased_end(reduce: int = 0) -> int:
    """Where the rebased layout's last byte ends: the staging rows (oneshot.HUB_BYTES' last 100 x 64), the row scratch and what
    the ``reduce`` mask adds."""

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    return hub_layout(True)["STAGE_OFF"] + (osh.HUB_BYTES - osh.HUB["STAGE_OFF"]) + RH_ROWS_BYTES + route_reduce.hub_bytes(reduce)


def v_bytes(rows: int) -> int:
    """The streamers' W2 units at R rows (V): ten tiles a unit, ten units a row."""

    return 10 * fl.N_SEL * rows * bfp.BFP4_TILE_BYTES


def hub_range(mesh, geo, n_bytes: int):
    """The hub range as one L1 tensor sharded over every core of the grid, ``n_bytes`` a core: the same size a core as the hubs'
    region tensor, so the same lockstep address, and a buffer on any core may be backed by it (``program``'s ``v_hub``)."""

    cores = [(x, y) for y in range(geo.grid[1]) for x in range(geo.grid[0])]
    return fl.sharded_l1(mesh, cores, n_bytes)


def buffers(rows: int, f_tile: int = 1088, f_ring: int = 300, head: str = "scan", split: int = 2, tile8: bool = False,
            v_hub: bool = False, ring: bool = False, reduce: int = 0) -> dict:
    """Each core kind's L1 for buffers (bytes a core) in the launch at ``rows``, from the blocks' tables: the streamers (the F
    ring of ``f_ring`` tiles of ``f_tile`` bytes, the W buffer, ACT, OUT, and at R rows V unless ``v_hub`` puts it in the hub
    range, and with ``tile8`` the rows in one tile's two buffers), the head cores (GdnHead at the served variants' two cores a
    head; at R rows GdnRowsHead at four, or with ``head="rows"`` GdnHeadRows at ``split``, with ``ring`` its conv history from
    the ring's slots), a hub (HUB_CBS, and with ROUTE_REDUCE's ONE in ``reduce`` hub 0's staging buffer, route_reduce.one_bytes),
    the fabric core (none)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan as grs
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs

    tile = lambda d: fp.TILE_BYTES[d]
    act, out = 4 * 64, 8 * 128  # the tiny ACT and OUT buffers (fl.tiny_cb)
    if rows == 1:
        if tile8 or v_hub or ring:
            raise ValueError("the rows in one tile, V in the hub range and the ring's history are rows > 1 modes")
        streamer = f_tile * f_ring + fl.N_SEL * fl.SHARE * bfp.BFP4_TILE_BYTES + act + out
        cbs = gs.split_cbs(ONE_ROW_SPLIT, packed=True, norms_paired=True)
        head = sum(n * tile(d) for _, d, n in cbs) + gs.STATE_TILES // ONE_ROW_SPLIT * tile(gs.FP32)
    else:
        maxu = fl.N_SEL * rows
        streamer = f_tile * f_ring + 20 * W_SLOTS * bfp.BFP4_TILE_BYTES + act + out + (0 if v_hub else 10 * maxu * bfp.BFP4_TILE_BYTES)
        streamer += row_tile.BYTES if tile8 else 0
        vbt = grs.HT // ROWS_SPLIT
        if head == "rows":
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import head_rows

            head = head_rows.l1(rows, split, ring=ring)
        else:
            if ring:
                raise ValueError("the ring's history is GdnHeadRows' (head='rows')")
            head = sum(n * tile(d) for _, d, n in grs.cb_table(rows, vbt)) + 2 * grs.HT * vbt * tile(gs.FP32)
    hub = sum(n * (4096 if f == "f" else 2048) for _, f, n in fl.HUB_CBS.values()) + route_reduce.one_bytes(reduce, rows)
    return {"streamer": streamer, "head": head, "hub": hub, "fabric": 0}


def check(g, parts, i, hubs, fab):
    """What the builder relies on: one row's or R rows' parts, built with this op's ids, on cores that do not overlap."""

    rows = getattr(g, "rows", 1)
    if len(parts) != rows or len(hubs) != rows:
        raise ValueError(f"{rows} rows: one route part and one hub a row (got {len(parts)} parts, {len(hubs)} hubs)")
    if (rows > 1) != (fab is not None):
        raise ValueError("a fabric core at R rows, none at one row")
    for r in parts:
        gop.check(g, r, i)
        if getattr(r, "uniform", False) != "all" or not r.ring:
            raise RuntimeError("the rows' route parts are OneShot.pieces(uniform='all', force_ring=True): RouteStreamer's rt_variant form")
        if r.steps != 1 or r.compute_ct[6] != 1:
            raise RuntimeError("one GDN layer a launch, one gated-residual pair a step")
    if (parts[0].hub_core.x, parts[0].hub_core.y) != tuple(hubs[0]):
        raise RuntimeError("row 0's hub is the route's own hub (CTRL)")
    heads = {(c.x, c.y) for c in g.cores}
    taken = heads | {tuple(h) for h in hubs} | ({tuple(fab)} if fab is not None else set())
    streamers = {(c.x, c.y) for c, _ in parts[0].ranks[0].reader}
    if len(taken) != len(heads) + rows + int(fab is not None) or taken & streamers:
        raise RuntimeError("the head cores, the hubs, the fabric core and the streamers must be distinct cores")
    if rows > 1 and getattr(g, "head", "scan") == "rows":
        if g.split not in (2, 4):
            raise RuntimeError(f"GdnHeadRows at two or four cores a head (got {g.split})")
    elif rows > 1 and getattr(g, "rows_split", 1) != ROWS_SPLIT:
        raise RuntimeError(f"GdnRowsHead at {ROWS_SPLIT} cores a head (the whole-head form needs 834 KiB of buffers, more than fits)")


def head_kernels(g, i, hub_nocs, writer=None, reads: bool = True) -> tuple[list, list, list]:
    """The head cores' kernels (layer_route's head kernel, its first word 1), buffers and semaphores.  One row: the GdnHead block
    with the caller's variant defines (``writer``: a chip's out_hub writer args), signalling hub_nocs[0].  R rows: GdnRowsHead
    (define GDN_ROWS) or GdnHeadRows (``g.head`` "rows", define GDN_HEAD_ROWS, its writer's gather on ``i.gather``), BRISC
    signalling every hub in ``hub_nocs`` (its RT args after the first word), NCRISC's reads signal to hub 0."""

    rows = getattr(g, "rows", 1)
    hub0 = hub_nocs[0]
    named = {"ncrisc": {"gdn_cb0": i.gdn_cb0, "gdn_sem0": i.gdn_sem0, "reads_signal": int(reads), "reads_sem": i.reads, "proj_sem": i.proj,
                        "hub_x": hub0[0], "hub_y": hub0[1]},
             "brisc": {"gdn_cb0": i.gdn_cb0, "handoff_sem": i.handoff},
             "trisc": {"gdn_cb0": i.gdn_cb0}}
    positional = {"ncrisc": g.reader_ct, "brisc": g.writer_ct}
    for risc in RISCS:
        named[risc].update(steps=1, head_stride=0)
    writer = writer or g.writer
    if rows == 1:
        named["brisc"].update(gdn_gsem=i.gather, hub_x=hub0[0], hub_y=hub0[1])
        rt = {"ncrisc": [(c, [1, *a]) for c, a in g.reader], "brisc": [(c, [1, *a]) for c, a in writer],
              "trisc": [(c, [1, *a]) for c, a in g.compute]}
    else:
        if len(hub_nocs) != rows:
            raise ValueError(f"GDN_ROWS = {rows}: one hub a row")
        if getattr(g, "head", "scan") == "rows":
            named["brisc"]["gdn_gsem"] = i.gather  # GdnHeadRows' o gather
        else:
            named["brisc"]["gdn_sem0"] = i.gdn_sem0  # GdnRowsHead's column-block exchange
            positional["trisc"] = g.compute_ct
        nocs = [int(v) for xy in hub_nocs for v in xy]
        rt = {"ncrisc": [(c, [1, *a]) for c, a in g.reader], "brisc": [(c, [1, *nocs, *a]) for c, a in writer],
              "trisc": [(c, [1, *a]) for c, a in g.compute]}
    kernels = builder.unified_kernel(HEAD_KERNEL, g.core_set, rt, named, positional, g.compute_config, g.defines)
    sems = [fp.semaphore_descriptor(i.gdn_sem0 + k, g.core_set) for k in range(2)]
    if getattr(g, "split", 1) > 1:  # GdnHead's head split: the writer's gather count
        sems.append(fp.semaphore_descriptor(i.gather, g.core_set))
    return kernels, list(g.cbs), sems


def streamer_named(r, rows: int, i, hold: str = "reads", v_cb: int = V_CB) -> dict:
    """The streamer kernel's named CT args (kernels/gdn_rows_streamer_kernel.cpp) from the route's parts at ``rows`` (``v_cb``:
    the W2 units' CB at R rows, V_CB or UNION_V_CB)."""

    rd, cp = r.reader_ct, r.compute_ct
    many = rows > 1
    maxu = fl.N_SEL * rows if many else 0
    return {
        "ncrisc": {"f_cb": rd[0], "w_cb": rd[1], "go_from_ids": (fl.ACT["ACT_GO"] - rows * fl.ACT_BYTES) % 2**32 if many else rd[2],
                   "fch": rd[3], "f_depth": rd[4], "w_depth": rd[5], "f_depth_w": rd[6], "ph": rd[7], "f_ring": r.ring,
                   "f_hold_sem": i.prefetch + 1 if hold == "reads" else 0, "rows": rows, "v_cb": v_cb if many else 0, "maxu": maxu,
                   "w_slots": W_SLOTS if many else 0},
        "brisc": {"out_cb": r.writer_ct[0], "done_sem0": r.writer_ct[1], "rows": rows},
        "trisc": {"f_cb": cp[0], "w_cb": cp[1], "act_cb": cp[2], "out_cb": cp[3], "go_off": cp[4], "hp": cp[5], "pairs": cp[6], "f_ring": r.ring,
                  "w_fidelity": r.w_fidelity, "rows": rows, "row_tiles": fl.ACT_BYTES // 64 if many else 0, "v_cb": v_cb if many else 0,
                  "maxu": maxu},
    }


def _streamer_rt(r, rank: int, rows: int, union: int, hubs, noc) -> dict:
    """A chip's streamer runtime args at ``rows``: the route's own at one row; at R rows the reader's ids address is the union's,
    and the writer's args take the union, the place of the ten experts' outputs in its list and hubs 1 .. R - 1's NoC x y."""

    rk = r.ranks[rank]
    reader, writer = [], []
    for c, args in rk.reader:
        a = [int(v) for v in args]
        if rows > 1:
            a[4] = union
        reader.append((c, a))
    for j, (c, args) in enumerate(rk.writer):
        a = [int(v) for v in args]
        if rows > 1:
            n_out = a[4]
            offs = a[5 : 5 + 2 * n_out : 2]
            n, kc = divmod(j, 4)
            # the shared gate's output, then the ten experts' (oneshot.core_lists); the output projection's outputs (OUTP) share
            # the GU region's offsets, so the run is found after the shared gate's entry, not by its first offset alone
            gu = [fl.HUB["GU_OFF"] + fl.gu_offset(kc, n, e) for e in range(fl.N_SEL + 1)]
            at = [k + 1 for k in range(n_out - fl.N_SEL) if offs[k] == gu[fl.N_SEL] and offs[k + 1 : k + 1 + fl.N_SEL] == gu[: fl.N_SEL]]
            if len(at) != 1:
                raise RuntimeError(f"streamer {j}: not one run of the shared gate's and the ten experts' outputs in its list")
            first = at[0]
            a = a[:5] + [union, first] + [v for hub in hubs[1:] for v in noc[tuple(hub)]] + a[5:]
        writer.append((c, a))
    return {"ncrisc": reader, "brisc": writer, "trisc": [(c, [int(v) for v in a]) for c, a in rk.compute]}


def hub_blocks(parts, defines, rows: int):
    """The rows' RouteHub arguments (``hop.route_hub`` a row, every variant a runtime branch), which must share their compile-time
    arguments: one kernel runs on every hub."""

    hs = [hop.route_hub(p, defines(p), has=HAS, on=0, rows=rows) for p in parts]
    for h in hs[1:]:
        if (h.named, h.positional, h.defines) != (hs[0].named, hs[0].positional, hs[0].defines):
            raise RuntimeError("the rows' hub blocks differ in their compile-time arguments")
    return hs


GAP_COLUMNS = bench.GAP_COLUMNS
one_rect = bench.one_rect  # the route hubs' one multicast rectangle over the cores of geo.rects (bench.one_rect)


def hub_rects(rects, one: bool = False) -> list:
    """The route hubs' multicast rectangles: ``rects`` (``geo.rects``), or with ``one`` the one rectangle over them."""

    return [one_rect(rects)] if one else list(rects)


def one_rect_args(dm: list[int], rects, hub_noc) -> list[int]:
    """A row hub's data movement args (``row_hub_args``') with ``rects`` (the args' rectangles) replaced by ``one_rect(rects)``:
    the count 1, the corners in the writer NoC's order, the cores, and the loopback flag (whether the hub is inside).  The hub's
    args after the rectangles follow them, as the kernel reads them (13 + 6 n_rects on)."""

    n = dm[12]
    if n != len(rects) or [dm[13 + 6 * k + 4] for k in range(n)] != [r[4] for r in rects]:
        raise RuntimeError("the hub's arguments are not these rectangles")
    x0, y0, x1, y1, dests, _ = one_rect(rects)
    loop = int(x0 <= hub_noc[0] <= x1 and y0 <= hub_noc[1] <= y1)
    return [*dm[:12], 1, *fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop, *dm[13 + 6 * n:]]


def row_hub_args(dm: list[int], trisc: list[int], row: int, *, act: int, gated: int, rects, hub_noc, fab_noc, hub0_noc, union: int):
    """Row ``row``'s hub arguments from its one-row block's (``dm``: data movement, before the fabric's; ``trisc``): its activation
    region, the multicast's loopback for the rectangle holding it, row ``row`` of the gated tile (the tensor's address ``gated``
    plus 32 row), the reads hold on hub 0 alone, and the row's arguments (row, the fabric core's NoC x y, hub 0's, the union) in
    place of the fabric connection's."""

    dm, trisc = list(dm), list(trisc)
    n_rects = dm[12]
    if n_rects != len(rects):
        raise RuntimeError("the hub's arguments are not today's rectangles (OneShot.one_rect is the one-row launch's switch; "
                           "at R rows the program's one_rect gives the rows' hubs one rectangle)")
    xa = 13 + 6 * n_rects
    if len(dm) != xa + hop.STEP_ARGS:
        raise RuntimeError("one step a launch")
    if not 0 <= row < 16:
        raise ValueError("the gated tile's top faces hold rows 0 to 15")
    dm[3] = act + row * fl.ACT_BYTES  # row r's activation region (its GO word too)
    for k, (x0, _y0, x1, _y1, dests, _loop) in enumerate(rects):
        if dm[13 + 6 * k + 4] != dests:
            raise RuntimeError("the hub's arguments are not today's rectangles")
        dm[13 + 6 * k + 5] = int(x0 <= hub_noc[0] <= x1)
    flags = dm[xa + hop.A_FLAGS]
    if not flags & hop.F_OUT or dm[xa + 1] != gated:
        raise RuntimeError("a GDN row's hub reads the gated tile (OneShot.pieces with the gated tensor as its attention output)")
    dm[xa + 1] = gated + 32 * row  # row r of face 0 (the read's offset 0) and of face 1 (its offset 512)
    if row > 0:  # hub 0 holds the reads hold for every row: it alone counts the heads' reads and sets the streamers' semaphore
        dm[xa + hop.A_FLAGS] = flags & ~hop.F_READS
        dm[xa + hop.A_READS] = 0
        trisc[3] &= ~hop.F_READS
    return dm + [row, *fab_noc, *hub0_noc, union], trisc


def program(g, parts, *, geo, hubs, fab=None, i=None, hold: str = "reads", payload: int = 0, tile8: bool = False, reduce: int = 0,
            union_ids: bool = False, links: tuple = (LINK, LINK), v_hub=None, rebase: bool = False, fine: bool = False,
            one_rect: bool = False, report: dict | None = None) -> ttnn.MeshProgramDescriptor:
    """The launch at ``len(parts)`` rows (see the module's doc).  ``hubs``: one a row, CTRL first; ``fab``: the fabric core at R
    rows.  ``payload``: the fabric's max payload (a multiple of 64), for the fabric core.  The rows' activation regions and the
    union are in the route's act tensor (``regions(R)``); the hub region is the route's, on every hub and the fabric core
    (``regions(R, reduce, rebase)`` bytes or more).  ``tile8``, ``reduce``: the route's switches at R rows (the module's doc; off by
    default).  ``union_ids``, ``links`` (the fabric core's (forward, backward) links), ``v_hub`` ((the hub-range tensor over every
    core, V's offset in it), or None), ``rebase`` (the hubs' rebased layout, ``hub_layout``): the rows program's options at R rows
    (the module's doc).  ``fine``: the route hubs' finer stamps (FINE_DEFINE, a probe's diagnostic build; no value changes).
    ``one_rect``: the route hubs multicast to one rectangle over the same cores (``one_rect_args``).  ``report``: a dict that receives
    the program's buffers ("cbs", where a buffer backed by a tensor takes no L1 for buffers, ``cb_bytes``) and semaphores
    ("sems"), for a caller's L1 count, and each chip's program descriptor ("programs", in the ranks' order), for its kernel-config
    check (b1/config_ring.py)."""

    i = i or ids()
    rows = getattr(g, "rows", 1)
    check(g, parts, i, hubs, fab)
    if hold not in ("", "reads"):
        raise ValueError("the hold is '' or 'reads' (the heads' reads, counted by hub 0)")
    if rows == 1 and (tile8 or reduce or union_ids or v_hub is not None or tuple(links) != (LINK, LINK) or rebase or one_rect):
        raise ValueError("the rows in one tile, ROUTE_REDUCE, the union's CB ids, V in the hub range, the links, the rebased hub "
                         "layout and one rectangle are rows > 1 modes")
    if tuple(links) not in ((LINK, LINK), SPLIT_LINKS):
        raise ValueError(f"the fabric core's links are {(LINK, LINK)} or {SPLIT_LINKS} (forward, backward), not {links}")
    if fine and fine_refused(reduce):
        raise ValueError(fine_refused(reduce))
    v_cb = UNION_V_CB if union_ids else V_CB
    tile_ids = row_tile.UNION_IDS if union_ids else row_tile.IDS
    rr = [route_reduce.define(reduce)] if reduce else []  # all three kernels of the route
    r = parts[0]
    noc = geo.noc
    hub_nocs = [tuple(noc[tuple(h)]) for h in hubs]
    act = r.ranks[0].hub_rt[3]
    union = act + rows * fl.ACT_BYTES

    moved = rebased_defines() if rebase else {}

    def defines(p):
        d = hop.gdn_hub_defines(p, i, hold)
        if moved:  # the high part's offsets in the rebased layout, every other define as it is
            if {k for k, _ in d} & set(moved) != set(moved):
                raise RuntimeError(f"the hub defines lack {sorted(set(moved) - {k for k, _ in d})}")
            d = [(k, moved.get(k, v)) for k, v in d]
        return d + [FINE_DEFINE] if fine else d

    hs = hub_blocks(parts, defines, rows)
    named = streamer_named(r, rows, i, hold, v_cb)
    if tile8:
        named = row_tile.add_named(named, rows, tile_ids)
    if reduce:
        named = route_reduce.add_named(named, rows)
    stream_config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
                                                 dst_full_sync_en=True)  # layer_route's streamer configuration
    if r.fidelity != ttnn.MathFidelity.HiFi4:
        raise RuntimeError("the route's fidelity is the streamers' (HiFi4)")
    st = r.st
    stream_cbs = stream_buffers(r, rows, st, v_cb, named["ncrisc"]["maxu"], v_hub)
    if tile8:
        stream_cbs += row_tile.cbs(st, tile_ids)
    hub_set = bench_crs(hubs)
    fmt = {"f": (ttnn.float32, 4096), "b": (ttnn.bfloat16, 2048)}
    hub_cbs = [fp.cb_descriptor(k, *fmt[f], n, hub_set) for k, f, n in fl.HUB_CBS.values()] if rows > 1 else list(r.hub_cbs)
    hub_cbs += route_reduce.hub_cbs(reduce, rows, hub_set)  # ONE: hub 0's staging buffer, on every hub (none without it)
    out_hub = getattr(g, "out_hub", False)
    if out_hub and rows > 1:
        raise RuntimeError("the gated rows go to one hub's slot at one row only (GdnHead's out_hub)")
    if out_hub and gop.rk_gated_address(r) != 0:
        raise RuntimeError("the heads write the hub's slot, but the hub's args still name the gated tensor (OneShot.pieces attn_in_l1)")
    _, head_cbs, head_sems = head_kernels(g, i, hub_nocs, writer=gop.out_hub_writer(g, r, 0) if out_hub else None, reads=hold == "reads")
    cbs = hub_cbs + list(r.f_cbs) + stream_cbs + head_cbs
    sems = list(r.sems) + head_sems + [fp.semaphore_descriptor(i.handoff, hub_set)]
    if hold == "reads":
        sems += [fp.semaphore_descriptor(i.reads, hub_set), fp.semaphore_descriptor(i.prefetch, st), fp.semaphore_descriptor(i.prefetch, hub_set)]
    if report is not None:
        report.update(cbs=cbs, sems=sems, programs=[])
    gated = gop.rk_gated_address(r)
    out = ttnn.MeshProgramDescriptor()
    for rank, rk in enumerate(r.ranks):
        stream = builder.unified_kernel(STREAMER_KERNEL, st, _streamer_rt(r, rank, rows, union, hubs, noc), named, {"brisc": r.writer_ct[2:]},
                                        stream_config, ([row_tile.DEFINE] if tile8 else []) + rr)
        heads, _, _ = head_kernels(g, i, hub_nocs, writer=gop.out_hub_writer(g, r, rank) if out_hub else None, reads=hold == "reads")

        def route(fwd, bwd):
            if rows == 1:
                return hop.route_kernels(r, hs[0], rank, fwd, bwd)
            rt = {"ncrisc": [], "brisc": [], "trisc": []}
            for k, hub in enumerate(hubs):
                dm, tr = row_hub_args(hs[k].ranks[rank].dm_rt, hs[k].ranks[rank].trisc_rt, k, act=act, gated=gated, rects=geo.rects,
                                      hub_noc=hub_nocs[k], fab_noc=noc[tuple(fab)], hub0_noc=hub_nocs[0], union=union)
                if one_rect:  # one multicast rectangle over the same cores
                    dm = one_rect_args(dm, geo.rects, hub_nocs[k])
                dm += route_reduce.turn_args(reduce, k, hub_nocs)  # after the row's args: TURN's next hub and rows, or ONE's hubs
                core = ttnn.CoreCoord(*hub)
                rt["ncrisc"].append((core, dm))
                rt["brisc"].append((core, dm))
                rt["trisc"].append((core, tr))
            ks = builder.unified_kernel(hop.ROUTE_KERNEL, hub_set, rt, hs[0].named, hs[0].positional, hs[0].config, list(hs[0].defines) + rr)
            fcore = ttnn.CoreCoord(*fab)
            nocs = [int(v) for xy in hub_nocs for v in xy]
            fnamed = {"rf_rows": rows, "rf_max_payload": payload}
            region = r.ranks[rank].hub_rt[2]
            frt = {"ncrisc": [(fcore, [rank, region, *nocs, *bwd])], "brisc": [(fcore, [rank, region, *nocs, *fwd])], "trisc": [(fcore, [])]}
            return ks + builder.unified_kernel(FABRIC_KERNEL, bench_crs([fab]), frt, {"ncrisc": fnamed, "brisc": fnamed, "trisc": {}},
                                               defines=rr)

        kernels = stream + heads
        seed = fp.program_descriptor(kernels + route([], []), cbs=cbs, semaphores=sems)
        conn = ttnn.CoreCoord(*(fab if rows > 1 else hubs[0]))
        nodes = r.lines.nodes
        bwd = ttnn.setup_fabric_connection(rk.node, nodes[rank - 1], links[1], seed, conn) if rank > 0 else []
        fwd = ttnn.setup_fabric_connection(rk.node, nodes[rank + 1], links[0], seed, conn) if rank + 1 < len(nodes) else []
        chip = ttnn.ProgramDescriptor(kernels=kernels + route(fwd, bwd), semaphores=list(seed.semaphores), cbs=list(cbs))
        if report is not None:
            report["programs"].append(chip)
        out[ttnn.MeshCoordinateRange(rk.coordinate, rk.coordinate)] = chip
    return out


def stream_buffers(r, rows: int, st, v_cb: int, maxu: int, v_hub=None) -> list:
    """The streamers' route buffers: the route's own at one row; at R rows the W01 ring at the route's W id (its reader's and
    compute's w_cb, ``OneShot.pieces``' ids["W"], so that a launch built at other ids, as the rows program's, keeps it there), the
    route's ACT and OUT, and V on ``v_cb`` (``maxu`` W2 units; with ``v_hub`` (the hub-range tensor, the offset) in the hub range)."""

    if rows == 1:
        return list(r.stream_cbs)
    w_id = r.reader_ct[1]
    if r.compute_ct[1] != w_id:
        raise RuntimeError(f"the route's reader and compute name two W buffers ({w_id} and {r.compute_ct[1]})")
    return [fp.cb_descriptor(w_id, ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, 20 * W_SLOTS, st), r.stream_cbs[1], r.stream_cbs[2],
            fp.cb_descriptor(v_cb, ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, maxu * 10, st) if v_hub is None else v_in_hub(v_cb, rows, st, *v_hub)]


def v_in_hub(v_cb: int, rows: int, cores: ttnn.CoreRangeSet, hub_t, offset: int = V_HUB_OFFSET) -> ttnn.CBDescriptor:
    """V (``v_bytes(rows)``) as a buffer backed by the hub-range tensor ``hub_t`` at ``offset`` on ``cores`` (the streamers):
    the same address on every core, inside a tensor that every one of them holds a shard of (``hub_range``)."""

    size = v_bytes(rows)
    spec = hub_t.memory_config().shard_spec
    if spec is None or hub_t.dtype != ttnn.uint32 or not _xy(cores) <= _xy(spec.grid):
        raise ValueError("V in the hub range: the hub-range tensor (uint32) must hold a shard on every streamer (hub_range)")
    per_core = int(spec.shape[0]) * int(spec.shape[1]) * 4
    if offset % 16 or offset < 0 or offset + size > per_core:
        raise ValueError(f"V in the hub range: {size} B at {offset} must fit in the {per_core} B a core, 16-byte aligned")
    cb = ttnn.cb_descriptor_from_sharded_tensor(v_cb, hub_t, address_offset=offset, total_size=size, core_ranges=cores)
    cb.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=v_cb, data_format=ttnn.bfloat4_b, page_size=bfp.BFP4_TILE_BYTES)]
    return cb


def _xy(crs: ttnn.CoreRangeSet) -> set:
    return {(x, y) for rg in crs.ranges() for y in range(rg.start.y, rg.end.y + 1) for x in range(rg.start.x, rg.end.x + 1)}


def cb_bytes(cbs, core) -> int:
    """The L1 for buffers that ``cbs`` take on ``core`` (x, y); a buffer backed by a tensor (V in the hub range) takes none."""

    x, y = core
    return sum(int(c.total_size) for c in cbs if not c.has_buffer()
               and any(r.start.x <= x <= r.end.x and r.start.y <= y <= r.end.y for r in c.core_ranges.ranges()))


def bench_crs(cores) -> ttnn.CoreRangeSet:
    from models.demos.blackhole.qwen38_flash_next.persistent import bench

    return bench.crs([tuple(c) for c in cores])
