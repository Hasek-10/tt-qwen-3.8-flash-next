"""Stage R3's chip probe (NOTES 29b): a route-only launch at R rows against the same launch at one row, row by row, bit for bit.

The launch is a layer's route alone (the MLP half: the attention pair's GR write, the MLP pair's GR read, the router, the experts
and the shared expert, the MLP pair's GR write), built from the blocks as layer_route builds its route: RouteStreamer on the
streamers (kernels/route_rows_kernel.cpp, layer_route's instantiation with the rows and the reader's depths as named arguments)
and RouteHub with every variant a runtime branch.  At one row the hub is CTRL's, with the route's two fabric channels, as today.
At R rows hub r is row r's (CTRL, then idle cores), and RouteFabric on one more idle core owns the channels.  Each row's inputs
are a captured token's (captures-attn/layer<L>.npz: the attention output, its injection and the residual before it).

  1. the reference: each row alone, a launch at one row;
  2. the launch at R rows, all rows at once, --repeats times;
  3. each row's residual out against its reference, bit for bit (float32 bit patterns); the reference against float64
     (fl.reference) as a sanity check; then row 0 at one row again, which must still be its reference (the R-row launch left
     the hubs' counters and the fabric core clean).

usage: route_rows_probe.py --rows-of 50,17,3,30,44 [--layer 2] [--repeats 2] [--time N] [--row-tile] [--reduce MASK]
       [--alternate N [--builds LIST]] [--stamps] [--all-hubs] [--out DIR]
--time N: then N launches of row 0 alone and N of the R rows, each timed by hub 0's stamps (its step and its segments).
--stamps (with --time): the R-row build with route_streamer.hpp's RS_STAMPS, and the stamps of its last launch on chip 0.
--all-hubs (with --time): also every row's hub at R rows, on every chip: each hub stamp's time from hub 0's start on that chip
  (one clock a chip), the median over the timed launches; printed for chip 0, all chips in the JSON.
--row-tile: the R-row build puts the rows in one tile (b1/row_tile.py, b1/ROWTILE.md); the one-row reference is today's build.
--reduce MASK: the R-row build with stage S2's switch (b1/route_reduce.py, b1/REDUCE.md): all, or a comma list of union, x4,
  w2, turn and h1, or the number; the one-row reference is today's build.
Exit 0 all equal, 4 a difference, 3 a launch that did not come back (reset the board).  On the mock cluster it builds both
programs and allocates their buffers (a CB that would overlap an L1 tensor is refused there too), and runs nothing.

--alternate N (with --builds, or with --row-tile alone; b1/ROWTILE.md): instead of --time, N rounds in this one process, each a
launch of row 0 alone, the same after 0.2 s idle, then each R-row build once (the order turns by one each round), every launch's
rows checked bit for bit against their references.  Each launch is timed on every chip by its own clock: hub 0's step and
segments, each chip's start and end on the host's clock (a clock pair a chip just before the launch), and with --stamps every
hub's stamps and the streamers' fixed-phase stamps (route_streamer.hpp's words 16-63).  It prints each build's medians, each
build's paired difference from the first build (a round's two launches), and the launches whose slowest chip ran long.
--builds LIST (with --alternate): the R-row builds to compare, a comma list; a build is its switches joined by "+": off (none),
  tile (rows in one tile, --row-tile's), and stage S2's bits (union, x4, w2, turn, h1, one, group, join, link, all, or a mask), e.g.
  off,tile,tile+w2,tile+x4+w2+turn+h1.  Without it the two builds are --reduce's without and with --row-tile ("off", "on").
--one-row-rect (with --alternate): every round also launches row 0 alone with the route hub's one multicast rectangle
  (OneShot.one_rect, b1/REDUCE.md 23: its runtime arguments alone), next to row 0 alone (the two in turns first), checked against
  row 0's reference and paired against row 0 alone ("1 row rect minus 1 row").  With it the R-row builds may be left out (neither
  --builds nor --row-tile): the rounds are then the one-row launches.  On the mock it builds that launch too.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench, bfp  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp  # noqa: E402

HERE = Path(__file__).resolve().parent
STREAMER_KERNEL = HERE / "kernels" / "route_rows_kernel.cpp"
FABRIC_KERNEL = HERE.parent / "fused_ops" / "route_rows" / "kernels" / "route_fabric_kernel.cpp"
RH_ROWS_BYTES = 64 + 64 * 5 + 256  # route_hub.hpp: hub 0's descriptor and count, five rows' tens, the union
UNION_BYTES = 256  # the union after the rows' activation regions (count, then a word a union expert)
V_CB = 4  # the streamers' W2 units at R rows (F, W, ACT and OUT are 0-3)
W_SLOTS = 6  # W01 units in w_cb's ring at R rows
HAS = hop.F_ALL & ~hop.F_SIGNAL  # layer_route's hub build: every variant a runtime branch
STAMP_BYTES = 64  # --stamps: route_streamer.hpp's RS_STAMP words, after the union
PHASE_BYTES = 192  # --stamps: its words 16-63 (the fixed phases'), after those
STAMP_NAMES = {0: "NC union read", 1: "NC first W2 issued", 2: "NC last W01 landed", 3: "NC last W2 landed", 4: "T experts start",
               5: "T W01 done", 6: "T W2 all in", 7: "T first pass unpacked", 9: "P first pass packed", 8: "T experts end",
               10: "P experts end", 11: "BR union seen", 12: "BR all written", 13: "NC tens in"}


class Probe:
    def __init__(self, mesh, layer: int, rows: int, fixed: str, stamps: bool = False, tile8: bool = False, reduce: int = 0,
                 hub_extra: int = 0):
        """``hub_extra``: bytes after the hubs' rows scratch (route_reduce.hub_bytes of every build this probe launches)."""

        self.mesh, self.layer, self.R, self.tile8, self.reduce = mesh, layer, rows, tile8, reduce
        one = self.one = osh.OneShot(mesh, [layer], {"fixed": fixed}, defer=True)
        one.load()
        # pieces(uniform="all") takes the projection row's tensor (the writer's accessor in every build)
        one.proj = ttnn.from_torch(torch.zeros((1, 1, 1, osh.PROJ_WIDTH), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        geo = self.geo = one.geo
        if len(geo.idle) < rows:
            raise RuntimeError(f"{rows} rows need {rows} idle cores (hubs 1 .. R - 1 and the fabric core), there are {len(geo.idle)}")
        self.hubs = [geo.ctrl] + geo.idle[: rows - 1]
        self.fab = geo.idle[rows - 1]
        # the hub region on every hub and the fabric core (a row launch's scratch after it), the activation region of R rows and
        # the union, the arrival counters on every hub: one set for both builds (a one-row launch uses CTRL and row 0's region)
        ttnn.deallocate(one.hub_t)
        ttnn.deallocate(one.act_t)
        self.hub_bytes = osh.HUB_BYTES + RH_ROWS_BYTES + hub_extra
        one.hub_t = fl.sharded_l1(mesh, self.hubs + [self.fab], self.hub_bytes)
        one.act_t = fl.sharded_l1(mesh, geo.streamers, rows * fl.ACT_BYTES + UNION_BYTES + (STAMP_BYTES + PHASE_BYTES if stamps else 0))
        one.hub, one.act = one.hub_t.buffer_address(), one.act_t.buffer_address()
        one.sems = [ttnn.create_global_semaphore(mesh, bench.crs(self.hubs), 0) for _ in range(2)]
        self.union = one.act + rows * fl.ACT_BYTES
        self.stamps = self.union + UNION_BYTES if stamps else 0  # route_streamer.hpp's RS_STAMPS (a diagnostic build only)
        if not bench.MOCK:  # every hub's constants (OneShot writes them into CTRL's region when it starts)
            ones = np.zeros((4, 16, 16), np.float32)
            ones[:, 0] = 1.0
            mask = np.zeros(1024, np.float32)
            mask[:640] = 1.0
            bf = lambda v: torch.from_numpy(np.ascontiguousarray(v)).bfloat16().view(torch.int16).numpy().tobytes()
            for d in geo.device_ids:
                for hub in self.hubs:
                    for off, data in ((osh.HUB["ONES_OFF"], bf(ones)), (osh.HUB["MASK_OFF"], mask.tobytes())):
                        for i in range(0, len(data), 4096):
                            ttnn.cluster.write_to_core(d, *geo.noc[hub], one.hub + off + i, data[i : i + 4096])
            rf = rop.fabric_words()  # the fabric core's counts, done word and descriptors from zero, once: they cross a launch
            for d in geo.device_ids:
                ttnn.cluster.write_to_core(d, *geo.noc[self.fab], one.hub + rf["RF_BASE"], bytes(rf["RF_SLOTS"] - rf["RF_BASE"]))
        self.payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64

    def program(self, rows_in: list) -> ttnn.MeshProgramDescriptor:
        """The launch for ``rows_in`` (per row: attention output, injection, residual in, residual out); its row count is the
        build's (1: today's layout on CTRL; R: the row build)."""

        one, geo, layer = self.one, self.geo, self.layer
        R = len(rows_in)
        rows_mode = R > 1
        parts = [one.pieces(layer, *x, uniform="all", force_ring=True) for x in rows_in]
        r = parts[0]
        hs = [hop.route_hub(p, p.hub_defines, has=HAS, on=0, rows=R) for p in parts]
        for h in hs[1:]:
            if (h.named, h.positional, h.defines) != (hs[0].named, hs[0].positional, hs[0].defines):
                raise RuntimeError("the rows' hub blocks differ in their compile-time arguments")
        rd, cp = r.reader_ct, r.compute_ct
        maxu = 10 * R if rows_mode else 0
        named = {
            "ncrisc": {"f_cb": rd[0], "w_cb": rd[1], "go_from_ids": (fl.ACT["ACT_GO"] - R * fl.ACT_BYTES) % 2**32 if rows_mode else rd[2],
                       "fch": rd[3], "f_depth": rd[4], "w_depth": rd[5], "f_depth_w": rd[6], "ph": rd[7], "f_ring": r.ring, "rows": R,
                       "v_cb": V_CB if rows_mode else 0, "maxu": maxu, "w_slots": W_SLOTS if rows_mode else 0},
            "brisc": {"out_cb": r.writer_ct[0], "done_sem0": 0, "rows": R},
            "trisc": {"f_cb": cp[0], "w_cb": cp[1], "act_cb": cp[2], "out_cb": cp[3], "go_off": cp[4], "hp": cp[5], "f_ring": r.ring,
                      "w_fidelity": r.w_fidelity, "rows": R, "row_tiles": fl.ACT_BYTES // 64 if rows_mode else 0,
                      "v_cb": V_CB if rows_mode else 0, "maxu": maxu},
        }
        if cp[6] != 1 or not r.ring:
            raise RuntimeError("the probe kernel is built for one pair a step and the shared ring")
        tile8 = self.tile8 and rows_mode
        if tile8:
            named = row_tile.add_named(named, R)
        reduce = self.reduce if rows_mode else 0  # stage S2's switch: the R-row build's three kernels
        if reduce:
            named = route_reduce.add_named(named, R)
        rr = [route_reduce.define(reduce)] if reduce else []
        config = ttnn.ComputeConfigDescriptor(math_fidelity=r.fidelity, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True)
        st = r.st
        if rows_mode:
            stream_cbs = [fp.cb_descriptor(fl.W_CB, ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, 20 * W_SLOTS, st), r.stream_cbs[1], r.stream_cbs[2],
                          fp.cb_descriptor(V_CB, ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, maxu * 10, st)]
        else:
            stream_cbs = list(r.stream_cbs)
        if tile8:
            stream_cbs += row_tile.cbs(st)
        hub_set = bench.crs(self.hubs[:R])
        fmt = {"f": (ttnn.float32, 4096), "b": (ttnn.bfloat16, 2048)}
        hub_cbs = [fp.cb_descriptor(i, *fmt[f], n, hub_set) for i, f, n in fl.HUB_CBS.values()]
        hub_cbs += route_reduce.hub_cbs(reduce, R, hub_set)  # ONE: hub 0's staging buffer (reduce is 0 at one row)
        cbs = hub_cbs + list(r.f_cbs) + stream_cbs
        sems = list(r.sems)
        out = ttnn.MeshProgramDescriptor()
        for rank, rk in enumerate(r.ranks):
            reader, writer = [], []
            for c, args in rk.reader:
                a = [int(v) for v in args]
                if rows_mode:
                    a[4] = self.union  # the ids' address is the union's
                reader.append((c, a))
            for j, (c, args) in enumerate(rk.writer):
                a = [int(v) for v in args]
                if rows_mode:
                    n_out = a[4]
                    offs = a[5 : 5 + 2 * n_out : 2]
                    n, kc = divmod(j, 4)
                    gu = [osh.HUB["GU_OFF"] + fl.gu_offset(kc, n, e) for e in range(fl.N_SEL)]
                    first = offs.index(gu[0])
                    if offs[first : first + fl.N_SEL] != gu:
                        raise RuntimeError(f"streamer {j}: the ten experts' outputs are not consecutive")
                    a = a[:5] + [self.union, first] + [v for hub in self.hubs[1:R] for v in geo.noc[hub]] + a[5:]
                writer.append((c, a))
            stream = builder.unified_kernel(STREAMER_KERNEL, st, {"ncrisc": reader, "brisc": writer, "trisc": [(c, list(a)) for c, a in rk.compute]},
                                            named, {"brisc": r.writer_ct[2:]}, config,
                                            ([("RS_STAMPS", str(self.stamps))] if self.stamps and rows_mode else [])
                                            + ([row_tile.DEFINE] if tile8 else []) + rr)

            def hub_kernels(fwd, bwd):
                if not rows_mode:
                    return hop.route_kernels(r, hs[0], rank, fwd, bwd)
                rt = {"ncrisc": [], "brisc": [], "trisc": []}
                for i, hub in enumerate(self.hubs[:R]):
                    dm = list(hs[i].ranks[rank].dm_rt)
                    dm[3] = one.act + i * fl.ACT_BYTES  # row i's activation region (its GO word too)
                    for k, (x0, _y0, x1, _y1, dests, _loop) in enumerate(geo.rects):
                        if dm[13 + 6 * k + 4] != dests:
                            raise RuntimeError("the hub's arguments are not today's rectangles")
                        dm[13 + 6 * k + 5] = int(x0 <= geo.noc[hub][0] <= x1)  # loopback for the rectangle holding this hub
                    extra = [i, *geo.noc[self.fab], *geo.noc[self.hubs[0]], self.union]
                    extra += route_reduce.turn_args(reduce, i, [geo.noc[h] for h in self.hubs[:R]])
                    core = ttnn.CoreCoord(*hub)
                    rt["ncrisc"].append((core, dm + extra))
                    rt["brisc"].append((core, dm + extra))
                    rt["trisc"].append((core, list(hs[i].ranks[rank].trisc_rt)))
                ks = builder.unified_kernel(hop.ROUTE_KERNEL, hub_set, rt, hs[0].named, hs[0].positional, hs[0].config, list(hs[0].defines) + rr)
                fcore = ttnn.CoreCoord(*self.fab)
                hub_nocs = [v for hub in self.hubs[:R] for v in geo.noc[hub]]
                fnamed = {"rf_rows": R, "rf_max_payload": self.payload}
                frt = {"ncrisc": [(fcore, [rank, one.hub, *hub_nocs, *bwd])], "brisc": [(fcore, [rank, one.hub, *hub_nocs, *fwd])], "trisc": [(fcore, [])]}
                return ks + builder.unified_kernel(FABRIC_KERNEL, bench.crs([self.fab]), frt, {"ncrisc": fnamed, "brisc": fnamed, "trisc": {}},
                                                   defines=rr)

            seed = fp.program_descriptor(stream + hub_kernels([], []), cbs=cbs, semaphores=sems)
            conn = ttnn.CoreCoord(*(self.fab if rows_mode else geo.ctrl))
            nodes = r.lines.nodes
            bwd = ttnn.setup_fabric_connection(rk.node, nodes[rank - 1], 0, seed, conn) if rank > 0 else []
            fwd = ttnn.setup_fabric_connection(rk.node, nodes[rank + 1], 0, seed, conn) if rank + 1 < len(nodes) else []
            out[ttnn.MeshCoordinateRange(rk.coordinate, rk.coordinate)] = ttnn.ProgramDescriptor(
                kernels=stream + hub_kernels(fwd, bwd), semaphores=list(seed.semaphores), cbs=list(cbs))
        return out

    def launch(self, rows_in: list, timeout: float, what: str):
        t = self.one.t[self.layer]
        prog = self.program(rows_in)
        tensors = [t["f"], t["gamma"], t["w"], self.one.hub_t, self.one.act_t, self.one.proj] + [x for row in rows_in for x in row]
        osh.guarded(self.mesh, lambda: ttnn.generic_op(tensors, prog), timeout, what)

    def hub_times(self) -> list:
        """After a launch at R rows: every row's hub stamps on every chip ([chip][row][stamp], layer.stamp_names(1)'s order), in
        µs from hub 0's first stamp on the same chip (signed: a chip has one wall clock)."""

        ttnn.synchronize_device(self.mesh)
        n = len(fl.stamp_names(1))
        out = []
        for d in self.geo.device_ids:
            mhz = bench.wall_clock_mhz(d, *self.geo.ctrl_noc)
            words = [np.frombuffer(bytes(ttnn.cluster.read_from_core(d, *self.geo.noc[h], self.one.hub + osh.HUB["STAMP_OFF"], 4 * n)), np.uint32)
                     .astype(np.int64) for h in self.hubs[: self.R]]
            t0 = words[0][0]
            out.append([[float(((w[k] - t0 + (1 << 31)) % (1 << 32)) - (1 << 31)) / mhz for k in range(n)] for w in words])
        return out


def bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


# ---- --alternate: the switch on and off in one process, every launch timed on every chip by that chip's own clock ----

# A fixed phase of the route at R rows (PAIRS 1): its name, hub 0's stamps (layer.stamp_names(1)) after which a hub has sent
# its GO and at which hub 0 has every streamer's outputs, and the streamers' phase p (route_streamer.hpp's words 16 + 8 p + r,
# 48 + p, 52 + p, and the writer's DONE p at 56 + p; DONE 3 is the experts' W01 too).
PHASES = (("GRD", 1, 2, 0), ("GRU (z)", 4, 5, 1), ("router", 6, 7, 2), ("shared gate|up", 9, 11, 3))
SLOW_US = 18.0  # a launch whose slowest chip's step is this much over chip 0's


def signed(v) -> int:
    return ((int(v) + (1 << 31)) % (1 << 32)) - (1 << 31)


def words_at(dev: int, noc, addr: int, n: int) -> np.ndarray:
    return np.frombuffer(bytes(ttnn.cluster.read_from_core(dev, *noc, addr, 4 * n)), np.uint32).astype(np.int64)


def timed_launch(pr: Probe, rows_in: list, timeout: float, what: str) -> dict:
    """pr.launch, with each chip's clock pair (the host's ns at the read's midpoint, CTRL's wall clock word) taken just before
    and the host's clock around the enqueue."""

    t = pr.one.t[pr.layer]
    prog = pr.program(rows_in)
    tensors = [t["f"], t["gamma"], t["w"], pr.one.hub_t, pr.one.act_t, pr.one.proj] + [x for row in rows_in for x in row]
    pairs, marks = [], []
    for d in pr.geo.device_ids:
        h0 = time.perf_counter_ns()
        c = int(ttnn.cluster.read_reg(d, *pr.geo.ctrl_noc, bench.WALL_CLOCK_L))
        pairs.append(((h0 + time.perf_counter_ns()) // 2, c))

    def run():
        marks.append(time.perf_counter_ns())
        ttnn.generic_op(tensors, prog)
        marks.append(time.perf_counter_ns())

    osh.guarded(pr.mesh, run, timeout, what)
    return {"pairs": pairs, "call": marks[0], "enqueue_us": (marks[1] - marks[0]) / 1e3}


def launch_view(pr: Probe, rows: int, mhz: list, tl: dict) -> dict:
    """After a timed launch, on every chip by its own clock: hub 0's step and segments; hub 0's start and end in µs after the
    enqueue call on the host's clock; every row's hub stamps and (RS_STAMPS) each stamp word's median and maximum over the
    streamers, in µs from hub 0's start (one clock a chip; a word the launch did not write is NaN)."""

    import warnings

    n = len(fl.stamp_names(1))
    out = {"step": [], "segments": [], "start": [], "end": [], "hubs": [], "st_med": [], "st_max": []}
    for c, d in enumerate(pr.geo.device_ids):
        f = mhz[c]
        hubs = [words_at(d, pr.geo.noc[h], pr.one.hub + osh.HUB["STAMP_OFF"], n) for h in pr.hubs[:rows]]
        w, t0 = hubs[0], hubs[0][0]
        step = signed(w[-1] - t0) / f
        h, cw = tl["pairs"][c]
        start = (h + signed(t0 - cw) / f * 1e3 - tl["call"]) / 1e3
        out["step"].append(step)
        out["segments"].append([signed(w[k + 1] - w[k]) / f for k in range(n - 1)])
        out["start"].append(start)
        out["end"].append(start + step)
        out["hubs"].append([[signed(x[k] - t0) / f for k in range(n)] for x in hubs])
        if pr.stamps and rows > 1:
            raw = np.array([words_at(d, pr.geo.noc[core], pr.stamps, 64) for core in pr.geo.streamers])
            rel = np.where(raw == 0, np.nan, ((raw - t0 + (1 << 31)) % (1 << 32) - (1 << 31)) / f)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out["st_med"].append(np.nanmedian(rel, axis=0).tolist())
                out["st_max"].append(np.nanmax(rel, axis=0).tolist())
    return out


def parse_builds(text: str, tile8: bool, reduce: int) -> list:
    """--builds: [(name, rows in one tile, stage S2's mask)], in the order given; without it --reduce's build without and with
    the rows in one tile ("off", "on")."""

    if not text:
        return [("off", False, reduce), ("on", True, reduce)]
    out = []
    for name in (b.strip() for b in text.split(",")):
        tile, mask = False, 0
        for tok in name.split("+"):
            tok = tok.strip().lower()
            if tok == "off":
                continue
            if tok in ("tile", "row-tile"):
                tile = True
            else:  # a name alone (group needs one, so the build's whole mask is checked below), or a mask
                mask |= route_reduce.NAMES[tok] if tok in route_reduce.NAMES else route_reduce.parse(tok)
        route_reduce.parse(str(mask))
        if name in [b[0] for b in out]:
            raise ValueError(f"--builds: {name} twice")
        out.append((name, tile, mask))
    if len(out) < 2:
        raise ValueError("--builds: two builds or more")
    return out


def alternate(pr: Probe, a, rows_in: list, refs: list, recs: dict, builds: list) -> bool:
    """--alternate: rounds of row 0 alone (then again after 0.2 s idle; with --one-row-rect also with the hub's one rectangle)
    and each R-row build of ``builds`` (parse_builds), in this process; every launch's rows bit for bit against their
    references.  Prints each build's medians, each build's paired difference from the first (and "1 row rect" against "1 row")
    and where a long launch's time went."""

    import warnings

    R, mesh, devs = len(rows_in), pr.mesh, pr.geo.device_ids
    names = fl.stamp_names(1)
    mhz = [bench.wall_clock_mhz(d, *pr.geo.ctrl_noc) for d in devs]
    ok, launches = True, []

    def one(build: str, k: int, idx: list, tile8: bool, reduce: int, rect: bool = False) -> bool:
        pr.tile8, pr.reduce = tile8, reduce  # the R-row build's switches (row 0 alone is today's build either way)
        for i in idx:  # fresh outputs of zeros, so a row the launch did not write cannot pass
            ttnn.deallocate(rows_in[i][3])
            rows_in[i] = (*rows_in[i][:3], osh.upload_sharded(mesh, torch.zeros((1, 4, 1, 2560))))
        if pr.stamps and len(idx) > 1:  # unwritten stamp words read as zero
            for d in devs:
                for core in pr.geo.streamers:
                    ttnn.cluster.write_to_core(d, *pr.geo.noc[core], pr.stamps, bytes(STAMP_BYTES + PHASE_BYTES))
        pr.one.one_rect = rect  # row 0 alone with the hub's one multicast rectangle (OneShot.one_rect), for this launch alone
        try:
            tl = timed_launch(pr, [rows_in[i] for i in idx], a.timeout, f"{build}, round {k}")
        finally:
            pr.one.one_rect = False
        v = launch_view(pr, len(idx), mhz, tl)
        eq = [bool(np.array_equal(bits(osh.download_sharded(rows_in[i][3])), bits(refs[i]))) for i in idx]
        v.update(build=build, round=k, equal=all(eq), enqueue_us=tl["enqueue_us"])
        launches.append(v)
        if not all(eq):
            print(f"PROBE alt {build}, round {k}: rows " + ", ".join(f"{i} {'equal' if e else 'DIFFERS'}" for i, e in zip(idx, eq)), flush=True)
        return all(eq)

    tile0, reduce0 = pr.tile8, pr.reduce
    n = len(builds)
    ones = ["1 row"] + (["1 row rect"] if a.one_row_rect else [])
    for k in range(a.alternate):
        for name in ones if k % 2 == 0 else ones[::-1]:  # with --one-row-rect the two one-row launches in turns first
            ok &= one(name, k, [0], False, 0, rect=name == "1 row rect")
        time.sleep(0.2)
        ok &= one("1 row after idle", k, [0], False, 0)
        for name, tile8, reduce in (builds[k % n :] + builds[: k % n]) if n else []:  # each build in a different place each round
            ok &= one(name, k, list(range(R)), tile8, reduce)
    pr.tile8, pr.reduce = tile0, reduce0
    mhz_end = [bench.wall_clock_mhz(d, *pr.geo.ctrl_noc) for d in devs]
    print(f"PROBE alt: {a.alternate} rounds, every launch's rows {'equal to' if ok else 'NOT all equal to'} their references; each chip's "
          "clock " + ", ".join(f"chip {c} {x:.1f} / {y:.1f}" for c, (x, y) in enumerate(zip(mhz, mhz_end))) + " MHz (before / after); builds "
          + ", ".join(f"{name} (rows in one tile {'on' if t else 'off'}, ROUTE_REDUCE {m} {route_reduce.describe(m)})" for name, t, m in builds),
          flush=True)

    def med(xs):
        return float(np.median(xs)) if len(xs) else float("nan")

    f1 = lambda xs: " ".join(f"{x:.1f}" for x in xs)  # noqa: E731
    by = {b: [v for v in launches if v["build"] == b] for b in [*ones, "1 row after idle"] + [b[0] for b in builds]}
    for b, L in by.items():
        c0 = [v["step"][0] for v in L]
        over = [max(v["step"]) - v["step"][0] for v in L]
        slow = [v for v, x in zip(L, over) if x > SLOW_US]
        fast = [v for v, x in zip(L, over) if x <= SLOW_US]
        print(f"PROBE alt {b}: chip 0's step median {med(c0):.1f} us (min {min(c0):.1f}, max {max(c0):.1f}); the slowest chip's "
              f"{med([max(v['step']) for v in L]):.1f}; the last chip's start to the last end {med([max(v['end']) - max(v['start']) for v in L]):.1f}; "
              f"each chip's step {f1(np.median([v['step'] for v in L], axis=0))}; enqueue {med([v['enqueue_us'] for v in L]):.1f} us; "
              f"slowest chip over chip 0, launch by launch: {f1(over)} ({len(slow)} over {SLOW_US:.0f})", flush=True)
        print(f"PROBE alt {b} segments (chip 0): " + ", ".join(f"{n} {x:.1f}" for n, x in zip(names[1:], np.median([v["segments"][0] for v in L], axis=0))),
              flush=True)
        for label, G in (("short", fast), ("long", slow)):  # where a launch's chips started and ended on the host's clock
            if G:
                st = np.median([v["start"] for v in G], axis=0)
                en = np.median([v["end"] for v in G], axis=0)
                lc = [int(np.argmax(v["step"])) for v in G]
                c = max(set(lc), key=lc.count)
                d = np.median([np.array(v["segments"][c]) - np.array(v["segments"][0]) for v in G], axis=0)
                print(f"PROBE alt {b} {label} launches ({len(G)}): hub 0's start on each chip, us after the enqueue call {f1(st)}, its end "
                      f"{f1(en)}; the slowest chip is chip {c} in {lc.count(c)} of {len(G)}, its segments minus chip 0's: "
                      + ", ".join(f"{n} {x:+.1f}" for n, x in zip(names[1:], d) if abs(x) >= 0.5), flush=True)
    rounds = sorted({v["round"] for v in launches})
    pick = {(v["build"], v["round"]): v for v in launches}
    pairs = [(x[0], builds[0][0]) for x in builds[1:]] + ([("1 row rect", "1 row")] if a.one_row_rect else [])
    for b, first in pairs:  # each build against the first, and row 0 alone with one rectangle against it without: a round's two launches
        dc0 = [pick[(b, k)]["step"][0] - pick[(first, k)]["step"][0] for k in rounds]
        dsync = [(max(pick[(b, k)]["end"]) - max(pick[(b, k)]["start"])) - (max(pick[(first, k)]["end"]) - max(pick[(first, k)]["start"]))
                 for k in rounds]
        dmax = [max(pick[(b, k)]["step"]) - max(pick[(first, k)]["step"]) for k in rounds]
        dseg = np.median([np.array(pick[(b, k)]["segments"][0]) - np.array(pick[(first, k)]["segments"][0]) for k in rounds], axis=0)
        print(f"PROBE alt {b} minus {first}, paired by round ({len(rounds)}): chip 0's step {med(dc0):+.1f} us (rounds {' '.join(f'{x:+.1f}' for x in dc0)}); "
              f"last start to last end {med(dsync):+.1f}; the slowest chip's step {med(dmax):+.1f}; chip 0's segments "
              + ", ".join(f"{n} {x:+.1f}" for n, x in zip(names[1:], dseg)), flush=True)
    for b in [b[0] for b in builds]:  # chip 0, µs from hub 0's start: each row's hub, and with --stamps the streamers' phases
        L = by[b]
        H = np.median([v["hubs"][0] for v in L], axis=0)  # [row][stamp]
        print(f"PROBE alt {b} hubs (chip 0, us from hub 0's start; rows 0..{R - 1}): "
              + "; ".join(f"{n} {f1(H[:, k])}" for k, n in enumerate(names) if k), flush=True)
        if not pr.stamps:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            SM = np.nanmedian(np.array([v["st_med"][0] for v in L], dtype=float), axis=0)
            SX = np.nanmedian(np.array([v["st_max"][0] for v in L], dtype=float), axis=0)
        for name, go_k, in_k, p in PHASES:
            w = 16 + 8 * p
            print(f"PROBE alt {b} {name} (chip 0, us from hub 0's start): hubs' GO sent by {f1(H[:, go_k])}; the streamers saw each row's GO "
                  f"(median / last) {' '.join(f'{SM[w + r]:.1f}/{SX[w + r]:.1f}' for r in range(R))}; last unit unpacked {SM[48 + p]:.1f}/{SX[48 + p]:.1f}, "
                  f"packed {SM[52 + p]:.1f}/{SX[52 + p]:.1f}; DONE {p} raised {SM[56 + p]:.1f}/{SX[56 + p]:.1f}; hub 0 had them at {H[0, in_k]:.1f}",
                  flush=True)
        print(f"PROBE alt {b} experts (chip 0, us from hub 0's start, median / last): "
              + "; ".join(f"{STAMP_NAMES[i]} {SM[i]:.1f}/{SX[i]:.1f}" for i in sorted(STAMP_NAMES) if np.isfinite(SM[i]))
              + f"; DONE 4 raised {SM[60]:.1f}/{SX[60]:.1f}", flush=True)
    recs["alternate"] = {"mhz": mhz, "mhz_end": mhz_end, "names": names, "builds": builds, "launches": launches}
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-of", default="50,17,3,30,44", help="the captured tokens, one a row (2-5)")
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--fixed", default="bf8", choices=("bf8", "bf16"))
    ap.add_argument("--captures", default=osh.CAPTURES)
    ap.add_argument("--alternate", type=int, default=0, help="N rounds of row 0 alone and each R-row build (--builds), in turn in "
                    "this process, each launch timed on every chip (instead of --time)")
    ap.add_argument("--builds", default="", help="with --alternate: the R-row builds, a comma list of switches joined by '+' (off, "
                    "tile, union, x4, w2, turn, h1, one, group, join, link, all), e.g. off,tile,tile+w2,tile+x4+w2+turn+h1")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--time", type=int, default=0, help="then this many launches of each build, timed by hub 0's stamps")
    ap.add_argument("--stamps", action="store_true", help="with --time: the streamers built with route_streamer.hpp's RS_STAMPS; "
                    "the stamps' times at R rows on chip 0, from each streamer's union read")
    ap.add_argument("--all-hubs", action="store_true", help="with --time: every row's hub stamps at R rows, on every chip")
    ap.add_argument("--row-tile", action="store_true", help="the R-row build puts the rows in one tile (b1/row_tile.py)")
    ap.add_argument("--reduce", default="", help="the R-row build with stage S2's switch (b1/route_reduce.py): all, a comma list of "
                    "union, x4, w2, turn, h1, one, group, join and link, or the mask")
    ap.add_argument("--one-row-rect", action="store_true", help="with --alternate: every round also launches row 0 alone with the route "
                    "hub's one multicast rectangle (OneShot.one_rect; b1/REDUCE.md 23), paired against row 0 alone; on the mock, that "
                    "launch is built too")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    toks = [int(v) for v in a.rows_of.split(",")]
    R = len(toks)
    if not 2 <= R <= 5:
        sys.exit("2 to 5 rows")
    reduce = route_reduce.parse(a.reduce)
    if not bench.MOCK:
        bench.require_clone_ttnn()
    if a.alternate and not (a.row_tile or a.builds or a.one_row_rect):
        sys.exit("--alternate needs launches to compare (--builds, --row-tile for --reduce's without and with it, or --one-row-rect)")
    if a.builds and not a.alternate:
        sys.exit("--builds is for --alternate")
    if a.one_row_rect and not (a.alternate or bench.MOCK):
        sys.exit("--one-row-rect is for --alternate (on the mock it builds row 0 alone with one rectangle)")
    builds = parse_builds(a.builds, a.row_tile, reduce) if a.alternate and (a.builds or a.row_tile) else []
    hub_extra = max([route_reduce.hub_bytes(reduce)] + [route_reduce.hub_bytes(m) for _, _, m in builds])
    mesh = osh.open_mesh()
    ok = True
    try:
        t0 = time.time()
        pr = Probe(mesh, a.layer, R, a.fixed, stamps=a.stamps, tile8=a.row_tile, reduce=reduce, hub_extra=hub_extra)
        print(f"PROBE layer {a.layer}, rows {toks}: hubs {pr.hubs}, fabric core {pr.fab}; region {pr.one.hub:#x} ({pr.hub_bytes} B), "
              f"act {pr.one.act:#x} ({R * fl.ACT_BYTES + UNION_BYTES} B); weights in {time.time() - t0:.0f} s"
              + ("; rows in one tile" if a.row_tile else "") + (f"; ROUTE_REDUCE {reduce} ({route_reduce.describe(reduce)})" if reduce else ""),
              flush=True)
        caps = np.load(f"{a.captures}/layer{a.layer}.npz")
        rows_in = []
        for tok in toks:
            rows_in.append((osh.upload_sharded(mesh, torch.from_numpy(caps["attn_out"][tok].copy()).reshape(1, 1, 1, 2560)),
                            osh.upload_replicated(mesh, torch.from_numpy(caps["attn_injection"][tok].copy()).reshape(1, 1, 1, 4)),
                            osh.upload_sharded(mesh, torch.from_numpy(caps["attn_residual"][tok].copy()).reshape(1, 4, 1, 2560)),
                            osh.upload_sharded(mesh, torch.zeros((1, 4, 1, 2560)))))
        if bench.MOCK:
            for i in range(R):
                pr.launch([rows_in[i]], a.timeout, f"row {i} alone")
            if a.one_row_rect:  # row 0 alone with the hub's one multicast rectangle
                pr.one.one_rect = True
                try:
                    pr.launch([rows_in[0]], a.timeout, "row 0 alone, one rectangle")
                finally:
                    pr.one.one_rect = False
            pr.launch(rows_in, a.timeout, f"{R} rows")
            for name, tile8, mask in builds:  # --alternate: every build it compares
                pr.tile8, pr.reduce = tile8, mask
                pr.launch(rows_in, a.timeout, f"{R} rows, {name}")
            print("PROBE mock: " + (f"the one-row build and {len(builds)} R-row builds ({', '.join(b[0] for b in builds)})" if builds else "both builds")
                  + (", and row 0 alone with one multicast rectangle," if a.one_row_rect else "") + " compiled and allocated", flush=True)
            return 0
        bf = lambda v: torch.from_numpy(np.asarray(v, dtype=np.float32).copy()).to(torch.bfloat16).float().numpy().astype(np.float64)
        ws = fl.Weights(a.layer, 1)
        refs, recs = [], {"rows": toks, "layer": a.layer, "row_tile": a.row_tile, "reduce": reduce}
        for i, tok in enumerate(toks):
            t1 = time.time()
            pr.launch([rows_in[i]], a.timeout, f"row {i} (token {tok}) alone")
            got = osh.download_sharded(rows_in[i][3])
            refs.append(got.copy())
            mid = bf(caps["attn_residual"][tok]).reshape(4, 2560) + bf(caps["attn_injection"][tok]).reshape(4)[:, None] * bf(caps["attn_out"][tok])[None]
            f64 = fl.reference(ws, mid.reshape(-1))
            c = bench.compare(got, f64["residual"])
            recs[f"ref{i}"] = c
            good = c["rms_rel"] < 6e-2
            ok &= good
            print(f"PROBE row {i} (token {tok}) alone: {time.time() - t1:.1f} s, residual rms against float64 {c['rms_rel']:.2e} {'ok' if good else 'WRONG'}", flush=True)
        for rep in range(a.repeats):
            for i, row in enumerate(rows_in):  # fresh outputs of zeros, so a row the launch did not write cannot pass
                ttnn.deallocate(row[3])
                rows_in[i] = (*row[:3], osh.upload_sharded(mesh, torch.zeros((1, 4, 1, 2560))))
            t1 = time.time()
            pr.launch(rows_in, a.timeout, f"{R} rows, repeat {rep}")
            dt = time.time() - t1
            line = []
            for i in range(R):
                got = osh.download_sharded(rows_in[i][3])
                same = bool(np.array_equal(bits(got), bits(refs[i])))
                n_diff = int(np.count_nonzero(bits(got) != bits(refs[i])))
                recs[f"rep{rep}_row{i}"] = {"equal": same, "differing": n_diff, "rms_rel": bench.compare(got, refs[i])["rms_rel"]}
                ok &= same
                line.append(f"row {i} {'equal' if same else f'DIFFERS in {n_diff} of {got.size}'}")
            print(f"PROBE {R} rows, repeat {rep}: {dt:.1f} s; " + ", ".join(line), flush=True)
        ttnn.deallocate(rows_in[0][3])
        rows_in[0] = (*rows_in[0][:3], osh.upload_sharded(mesh, torch.zeros((1, 4, 1, 2560))))
        pr.launch([rows_in[0]], a.timeout, "row 0 alone again")
        again = bool(np.array_equal(bits(osh.download_sharded(rows_in[0][3])), bits(refs[0])))
        recs["row0_again"] = again
        ok &= again
        print(f"PROBE row 0 alone after the row launches: {'equal' if again else 'DIFFERS'}", flush=True)
        if a.alternate:
            ok &= alternate(pr, a, rows_in, refs, recs, builds)
        if a.time:  # hub 0's stamps (CTRL in both builds): its step, first stamp to last, and the segments between
            for label, rin in (("1 row", [rows_in[0]]), (f"{R} rows", rows_in)):
                steps, segs, hubs = [], [], []
                for k in range(a.time):
                    pr.launch(rin, a.timeout, f"{label}, timing {k}")
                    v = pr.one.hub_view()
                    steps.append(max(v["step_us"]))
                    segs.append(v["segments"])
                    if a.all_hubs and len(rin) > 1:
                        hubs.append(pr.hub_times())
                med = {n: float(np.median([g[n] for g in segs])) for n in segs[0]}
                recs[f"time {label}"] = {"step_us": steps, "segments_median": med}
                print(f"PROBE time {label}: hub 0's step median {np.median(steps):.1f} us (min {min(steps):.1f}, max {max(steps):.1f}); "
                      "segments " + ", ".join(f"{n} {x:.1f}" for n, x in med.items()), flush=True)
                if hubs:  # every row's hub: each stamp's time from hub 0's start on the same chip, median over the launches
                    names = fl.stamp_names(1)
                    hm = np.median(np.array(hubs), axis=0)  # [chip][row][stamp]
                    recs[f"hubs {label}"] = {"names": names, "us_median": hm.round(2).tolist()}
                    print(f"PROBE hubs {label} (chip 0, us from hub 0's start; rows 0..{R - 1}): "
                          + "; ".join(f"{n} " + " ".join(f"{hm[0, r, k]:.1f}" for r in range(R)) for k, n in enumerate(names) if k), flush=True)
                    ends = hm[:, :, -1].max(axis=1)
                    print("PROBE hubs: each chip's last row end (us) " + ", ".join(f"chip {c} {x:.1f}" for c, x in enumerate(ends)), flush=True)
            if a.stamps:  # the last R-row launch's stamps on chip 0's streamers, each from its own union read
                import struct

                dev = pr.geo.device_ids[0]
                mhz = bench.wall_clock_mhz(dev, *pr.geo.ctrl_noc)
                per = []
                for core in pr.geo.streamers:
                    raw = ttnn.cluster.read_from_core(dev, *pr.geo.noc[core], pr.stamps, STAMP_BYTES)
                    w = struct.unpack("<16I", raw)
                    per.append([(((w[i] - w[0] + (1 << 31)) % (1 << 32)) - (1 << 31)) / mhz for i in range(14)])
                per = np.array(per)
                n_st = 14 if reduce & route_reduce.UNION else 13  # 13: the reader saw every row's GO (before its merge)
                recs["stamps"] = {STAMP_NAMES[i]: per[:, i].tolist() for i in range(n_st)}
                order = sorted(range(n_st), key=lambda i: np.median(per[:, i]))
                print("PROBE stamps (chip 0's streamers, us after their union read, median / max): "
                      + "; ".join(f"{STAMP_NAMES[i]} {np.median(per[:, i]):.1f} / {per[:, i].max():.1f}" for i in order), flush=True)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "route_rows_probe.json").write_text(json.dumps(recs, indent=1))
        print(f"PROBE {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 4
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
