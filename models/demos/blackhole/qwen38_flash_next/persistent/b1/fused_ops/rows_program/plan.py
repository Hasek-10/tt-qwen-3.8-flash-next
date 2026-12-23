# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The rows program P_R as data (b1/ROWS_PROGRAM.md 2): its launch list, its core map, the hub-range layout every core kind
keeps, and every multicast or broadcast-span write with the rules that make the sharing safe.  Nothing here opens a device;
``build.py`` turns the plan into programs on the mock cluster.

A launch of P_R is one layer's (or a lead launch's) at R rows on one program for every launch kind, as layer_route is at one
row.  Its pieces that other lanes are still building are named in STUBS; the plan carries their intended form, and the checks
report each rule that waits on one as PENDING with the stub's name, not as passing.

The geometry: ``geometry_data(geo)`` keeps what the plan needs of bench.Geometry, so the plan and its tests run without ttnn.
``geometry_mock.json`` is the mock 11x10 cluster's (build.py --save-geometry): its NoC map is the chips' (bench.mock_noc_map),
but its DRAM banks' primary cores differ, so CTRL is (4, 9) there and (5, 9) on the chips.  The counts a core kind are the same;
a build for the chips takes the chips' geometry."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEOMETRY = HERE / "geometry_mock.json"

# ---- the one-row program's L1, as the chips have it (NOTES 29a); P_R keeps every tensor where P_1 has it
HUB_BASE, HUB_BYTES = 982_656, 565_376  # the hub range (oneshot.HUB_BYTES), today a tensor on CTRL alone
ACT_BASE, ACT_BYTES = 960_000, 22_656  # the one-row activation region (layer.ACT_BYTES)
LOWEST, CB_BASE = 947_456, 111_616  # the lowest L1 tensor and the allocator's base for buffers
ROOM = LOWEST - CB_BASE
CODE_LIMIT = 70_656  # the kernel-config ring a core
CORES, STREAMERS = 110, 40
ACT_IDS, ACT_GO = 22_528, 22_592  # an activation row's ids and GO word (layer.ACT)
UNION_BYTES, READY = 256, 240  # the experts' union after the rows (gdn_rows.UNION_BYTES) and the reader's ready word in it
R_MAX = 5
LAYERS = 48
QSA_LAYERS = tuple(range(3, LAYERS, 4))
LEAD_LAYERS = (0, 1)  # lead.lead_layers: layer 0 (after the embedding) and layer 1 (after the PLE)

# ---- the hub range's layout in P_R, offsets from HUB_BASE (b1/ROWS_PROGRAM.md 2.4)
S_REGION = 129_216  # the QSA rows streamer region (qsa_rows.S["REGION"]); the span's last 256 bytes are the union's
QH_RING = 503_808  # the one-row QSA hub's rings (qstep.QH["RING"]); P_R's hub 2 keeps them there
SPAN = (QH_RING - S_REGION - UNION_BYTES, QH_RING)  # the broadcast span [374,336, 503,808) (qsa_rows.U["SPAN"])
S_CONTROL = 384  # S's control words GO .. ZERO (qsa_rows.S["TRACE"])
S_TRACE = (384, 640)  # S's stamps (qsa_rows.S["TRACE"] .. S["PARAM"]): in S's first kilobyte
ZERO_MAX = 8  # the words the QSA rows hub zeroes before its handoff (qsa_rows.ZERO_MAX)
AGG_SEM = 15  # the aggregators' semaphore in P_R: a GDN id a QSA launch does not use (gather; QSA_ROWS.md 2)
S_KEEP = 1_024  # S's first kilobyte: what the activation rows never cover
S_ACT, ACT_ROW = 67_136, 12_416  # S's ACT rows (qsa_rows.S["ACT"]) and a row's bytes (four chips' 3,072, then the hub's 128-byte zero pad)
ROUTE_LOW = 367_744  # the route hubs' MAILBOX .. IDS, today's offsets
ROUTE_HIGH = 59_136  # XOUT .. TAIL with one layer's slots, the injection and staging words, the rows scratch, h1's buffer
HUB2_LOW = 370_688  # the QSA rows hub's header, gated exchange, R windows, landing area, scratch ring (PART a buffer, RAW in DRAM)
QSA_RINGS = 12 * 4096  # hub 2's twelve QSA layers' rings
ONES_MASK = ((81_984, 84_032), (84_032, 88_128))  # the route hubs' constant tiles (layer.HUB ONES_OFF, MASK_OFF)
# P_1's QSA launch: S at the hub range's base (qstep: the streamers' region is the route hub's region tensor, free on every other
# core), QC_REGION bytes (qcore.QC["REGION"]), multicast to every core but CTRL and the QSA hub; P_1 runs between P_R's launches
P1_QSA_S = (0, 32_768)
# P_1's route hub on CTRL keeps today's layout (oneshot.HUB): TOP_OFF holds the five rankers' records (fl_rank.h RANK_PARTS), 128
# bytes each, ranker q's done word last; NCRISC's exchange index and the ranking turn are MAILBOX words (route_hub.hpp)
TOP_TODAY, RANK_PARTS = 499_840, 5
MAILBOX_WORDS = (("NCRISC's exchange index", 8), ("the ranking turn", 32))
QH_NC, QH_ONES = 8, 491_520  # the one-row QSA hub's NCRISC exchange index and scaler tile (4,096 bytes: the tile, then zeros)
QS_SLOT, QS_SLOTS = 444_416, 9  # the one-row QSA hub's fp32 slots, 4,096 bytes each: IQ, K, V, Q0-5 (qstep.QH SLOT .. SS)
P1_QC = {"GO": (0, 4), "zeros": (448, 512), "unit row": (4_608, 4_672), "ones tile": (6_144, 8_192)}  # qc_common.h's, as QsaStep.reset
ROUTE_ROWS_HPP = HERE.parent.parent / "unified_kernels" / "route_rows.hpp"


def route_rows_constants(path: Path = ROUTE_ROWS_HPP) -> dict:
    """route_rows.hpp's RF_* numbers (the fabric core's layout), each ``constexpr uint32_t NAME = EXPR;`` of numbers, names, + and *."""

    import re

    out = {}
    for name, expr in re.findall(r"constexpr uint32_t (RF_\w+) = ([\w +*]+);", path.read_text()):
        out[name] = eval(expr, {"__builtins__": {}}, dict(out))  # noqa: S307 - the header's own arithmetic on its own names
    return out


RF = route_rows_constants()
V_TILE_BYTES = 576  # a bfp4 tile (bfp.BFP4_TILE_BYTES)
N_SEL = 10

# ---- buffers a core (bytes) in P_R, the lanes' tables (rows_program_l1.py; REDUCE.md 7; QSA_ROWS.md 3)
F_RING, W01, ACT_OUT, TILE8, QSA_STREAM = 326_400, 69_120, 1_280, 8_704, 288_512
HEAD_CBS = {2: {2: 453_760, 3: 480_384, 4: 494_720, 5: 509_056}, 4: {2: 351_360, 3: 377_984, 4: 392_320, 5: 406_656}}
HEAD_RING = 1_536  # GdnHeadRows' staging for the history from the conv ring's slots (head_rows.l1(ring=True), REDUCE.md 11)
ROUTE_HUB_CBS, HUB2_CBS, HELPER_CBS = 116_736, 497_664, 405_504

# ---- code a core (bytes, the sum of its RISCs' binaries; the lanes' measurements unless build.py measured it)
CODE = {
    "streamer": 29_504 + 25_352,  # QSA rows streamer (QSA_ROWS.md) + the route streamer with tile and reduce (REDUCE.md 6)
    "route hub": 24_080 + 1_860 + 15_388 + 12_276 + 9_660,  # x4, w2, turn, h1 (REDUCE.md 6): the tightest
    "head": 50_500,  # GdnHeadRows (NOTES 30)
    "qhub": 51_900,  # the QSA rows hub (QSA_ROWS.md)
    "fabric": 4_036 + 3_944,  # RouteFabric with x4 (REDUCE.md 6)
}

# ---- the pieces other lanes are building, by name: (lane, what P_R needs, what the plan assumes meanwhile)
STUBS = {
    "HELPERS_AT_ROWS": ("wt/reduce", "the streamer kernel's helper words at R rows (not built: the GDN launch at rows runs without helpers)",
                        "helpers counted in the core map, no helper words"),
    "AGG_IN_HEAD": ("this lane, once the aggregators are bit-equal", "the QSA aggregators' block in the head kernel (idle in a QSA launch)",
                    "AGG_OPTIONS below; P_R uses the base form"),
}

# ---- the pieces that have landed in this branch: (the commit, the option P_R builds with)
LANDED = {
    "V_IN_HUB_RANGE": ("wt/reduce 3c17701ecb", "gdn_rows.program(v_hub=...): V a buffer backed by the hub-range tensor at V_HUB_OFFSET 0"),
    "ALL_CORE_HUB_TENSOR": ("wt/reduce 3c17701ecb", "gdn_rows.hub_range(mesh, geo, HUB_BYTES): every core's shard at the hubs' address"),
    "CB_RENUMBER": ("wt/reduce 3c17701ecb", "gdn_rows.program(union_ids=True): V on UNION_V_CB 14, the row tile on row_tile.UNION_IDS 15, 16"),
    "SPLIT_LINKS": ("wt/reduce 3c17701ecb", "gdn_rows.program(links=gdn_rows.SPLIT_LINKS): the fabric core forward on link 0, backward on 1"),
    "RING_SLOT_HISTORY": ("wt/reduce 3c17701ecb", "head_rows.pieces(ring=True), GDN_HR_RING: the history from the conv ring's three older slots"),
    "QSA_HANDOFF_TO_HUB_R": ("wt/qsarows ce15469dea", "RowsAttention.program(handoff=...): row r's output to route hub r, its handoff semaphore raised"),
    "QSA_HUB_REBASE": ("wt/qsarows ce15469dea", "RowsAttention.program(union=True): the hub's region below the span, the rings at 503,808, PART a buffer"),
    "S_BASE_ARG": ("wt/qsarows ce15469dea", "RowsAttention.program(s_base=...): S at the span's base"),
    "GO_ZEROING": ("wt/qsarows ce15469dea", "RowsAttention.program(zero_words=...): up to 8 words zeroed before the first handoff"),
    "TRACE_MOVE": ("wt/qsarows ce15469dea", "S's control words and stamps in its first kilobyte (TRACE 384)"),
    "DEVICE_SCALAR_COMMIT": ("wt/qsarows ce15469dea", "commit_program(position=None, n=None, union=True): P and n from device scalars, RAW in DRAM"),
    "ROUTE_W_ID": ("wt/reduce dde0c47b00", "gdn_rows.stream_buffers: the W01 ring at the parts' W id (11 in P_R)"),
    "ROUTE_HUB_REBASE": ("wt/reduce dde0c47b00", "gdn_rows.program(rebase=True), hub_layout(True): the high part from 503,808, ATTN at 520,960"),
    "QSA_RT_WORDS": ("this lane, S5.2", "qsa_launch.qsa_caps: the QSA block's words a core and RISC (ncrisc 10, brisc 19 or with the aggregators "
                     "19 + 2 R, trisc 9); union.union_rt pads a GDN launch's to them"),
    "ROUTE_HOLD_AT_ROWS": ("this lane, S5.2", "the union kernel's QSA hold: after the QSA block every RISC waits for the last row's GO word "
                           "(qsa_launch.last_go, the layer-kind word), which S never writes nonzero"),
    "ROUTE_QSA_INPUT": ("this lane, S5.2", "route_hub.hpp at rows: a QSA step whose attention-output address is 0 or 1 reads nothing (hub 2 "
                        "wrote the halves into ATTN and STAGE, or with 1 the whole row at ATTN, CUT_OUT's one write, and the hub copies nothing)"),
    "QSA_SEM_IDS": ("this lane, S5.2", "qsa_launch.capture: the QSA block's done semaphores at 7 and 8 (RowsAttention.program's are 0 and 1, "
                    "the route's)"),
    "GO_ZEROING_ALL_ROWS": ("this lane, S5.2", "qsa_launch.zero_words: the GO words of five rows and the ready word, 6 of the hub's 8"),
}

LINKS = {"fabric": {"forward": 0, "backward": 1}, "qhub": {"forward": 1, "backward": 0}}  # SPLIT_LINKS


# ---- the launch list
@dataclasses.dataclass(frozen=True)
class Launch:
    index: int  # the launch's place in a verify pass
    kind: str  # "lead", "gdn" or "qsa"
    layer: int
    before: tuple = ()  # the programs outside P_R that run before it (S5: R one-row passes each)


def launch_list() -> list[Launch]:
    """A verify pass's launches of P_R in order: the embedding, layer 0's lead launch and its own, the PLE, layer 1's lead launch,
    then layers 1 to 47; the final mixer and the LM head follow.  The list is the same for every R."""

    out = [Launch(0, "lead", 0, ("embedding",)), Launch(1, "gdn", 0), Launch(2, "lead", 1, ("ple",))]
    for layer in range(1, LAYERS):
        out.append(Launch(len(out), "qsa" if layer in QSA_LAYERS else "gdn", layer))
    return out


AFTER_PASS = ("final mixer", "lm head")


# ---- the geometry and the core map
def geometry_data(geo) -> dict:
    """What the plan keeps of bench.Geometry (and qstep.second_hub, gdn_route.head_groups) for a core map, as plain data."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as gdn_rows

    hub2 = qstep.second_hub(geo)
    out = {"grid": list(geo.grid), "ctrl": list(geo.ctrl), "hub2": list(hub2), "streamers": [list(c) for c in geo.streamers],
           "idle": [list(c) for c in geo.idle], "noc": {f"{x},{y}": list(v) for (x, y), v in geo.noc.items()},
           "rects": [list(r) for r in geo.rects], "placement": {}}
    for split in (2, 4):
        for rows in (1, 2, 3, 4, 5):
            if rows == 1 and split == 4:
                continue
            p = gdn_rows.placement(geo, rows, avoid=[hub2], split=split)
            out["placement"][f"{rows},{split}"] = {"heads": [list(c) for c in p.heads], "hubs": [list(c) for c in p.hubs],
                                                   "fab": list(p.fab) if p.fab else None, "idle": [list(c) for c in p.idle]}
    return out


def load_geometry(path: Path = GEOMETRY) -> dict:
    return json.loads(Path(path).read_text())


AGG_OPTIONS = {
    # where the QSA aggregators (one core a row) live in P_R; each core runs one binary in every launch
    "head": "the aggregator block in the head kernel's BRISC, on head cores 0 .. R-1 (idle in a QSA launch): no core lost, its code on every head core",
    "helpers": "the idle cores, then helpers, become aggregators (a kernel of their own): up to R helpers lost",
}


def core_map(geo: dict, rows: int, split: int | None = None, agg: str | None = None) -> dict:
    """{(x, y): role} for P_R (P_1 at rows = 1): "streamer", "hub0" (CTRL), "hub1" .. "hub{R-1}" (the route hubs of rows 1 ..
    R - 1), "fabric", "qhub" (the QSA hub, hub 2 in the documents), "head", "helper", "idle"; and "aggs": the aggregators' cores
    in row order when ``agg`` is "head" or "helpers"."""

    split = split or (2 if rows == 1 else 4)
    p = geo["placement"][f"{rows},{split}"]
    roles = {tuple(c): "streamer" for c in geo["streamers"]}
    roles[tuple(geo["ctrl"])] = "hub0"
    roles[tuple(geo["hub2"])] = "qhub"
    for r, c in enumerate(p["hubs"][1:], start=1):
        roles[tuple(c)] = f"hub{r}"
    if p["fab"]:
        roles[tuple(p["fab"])] = "fabric"
    for c in p["heads"]:
        roles[tuple(c)] = "head"
    left = [tuple(c) for c in p["idle"]]
    helpers = left[:40]
    for c in helpers:
        roles[c] = "helper"
    for c in left[40:]:
        roles[c] = "idle"
    W, H = geo["grid"]
    for x in range(W):
        for y in range(H):
            roles.setdefault((x, y), "idle")
    out = {"roles": roles, "split": split, "aggs": []}
    if agg == "head":
        out["aggs"] = [tuple(c) for c in p["heads"][:rows]]
    elif agg == "helpers":  # the idle cores first, then helpers
        pool = left[40:] + helpers[::-1]
        if len(pool) < rows:
            raise RuntimeError(f"{rows} aggregators: {len(pool)} idle cores and helpers")
        out["aggs"] = pool[:rows]
        for c in out["aggs"]:
            roles[c] = "agg"
    return out


def counts(cmap: dict) -> dict:
    out = {}
    for role in cmap["roles"].values():
        key = "hub1..R-1" if role.startswith("hub") and role != "hub0" else role
        out[key] = out.get(key, 0) + 1
    return out


# ---- the hub-range layout as data
@dataclasses.dataclass(frozen=True)
class Region:
    name: str
    start: int  # offsets from HUB_BASE
    end: int
    roles: tuple  # the core roles that keep it
    life: str  # "pass": kept across the launches of a pass (and steps); "launch": inside one launch; "phase": one phase of a launch
    owner: str  # the block that writes it
    stub: str = ""


def route_hub_roles(rows: int) -> tuple:
    """The cores with the route hubs' layout: row r's hub (CTRL for row 0).  The fabric core has its own (route_rows.hpp RF_*)."""

    return tuple(f"hub{r}" for r in range(rows))


def fabric_roles(rows: int) -> tuple:
    return ("fabric",) if rows > 1 else ()


# the route hub's ATTN slot in P_R: XOUT (two slots), KEPT, TOP, then ATTN, from the high part's start; STAGE after TAIL and the
# injection words (gdn_rows.hub_layout(True))
ATTN_P_R = QH_RING + 2 * 8192 + 2 * 64 + 5 * 128
STAGE_P_R = 550_784


def go_word(k: int) -> int:
    """GO word k of five from the span's top: row k's at five rows, row k - (5 - R)'s at R (the rows' regions end at the union)."""

    return QH_RING - UNION_BYTES - (R_MAX - k) * ACT_BYTES + ACT_GO


def act_rows(rows: int) -> tuple[int, int]:
    """The R activation rows and the union after them, at the span's top."""

    n = rows * ACT_BYTES + UNION_BYTES
    return (QH_RING - n, QH_RING)


def layout(rows: int) -> list[Region]:
    """The hub range of every core kind in P_R (b1/ROWS_PROGRAM.md 2.4)."""

    hubs = route_hub_roles(rows)
    spread = ("streamer", "helper", "head", "idle", "agg", *hubs, *fabric_roles(rows), "qhub")
    out = [
        Region("the fabric core's handoff counts and done word (RF_COUNT .. RF_DONE), read before the launch writes them", RF["RF_COUNT"],
               RF["RF_DONE"] + 4, fabric_roles(rows), "pass", "RouteHub (counts) / RouteFabric (clears them at its end)"),
        Region("the fabric core's descriptors and payload slots", RF["RF_DESC"], RF["RF_SLOTS"] + 2 * RF["RF_MAX_ROWS"] * RF["RF_SLOT_BYTES"],
               fabric_roles(rows), "launch", "RouteHub"),
        Region("route hub low: MAILBOX .. IDS (today's offsets)", 0, ROUTE_LOW, hubs, "pass", "RouteHub"),
        Region("route hub high: XOUT .. TAIL (one layer), INJA/INJB/STAGE, rows scratch, h1", QH_RING, QH_RING + ROUTE_HIGH, hubs, "pass",
               "RouteHub"),
        Region("QSA rows hub: header, gated exchange, R windows, landing area, scratch ring", 0, HUB2_LOW, ("qhub",), "launch", "QsaRowsHub",
               ),
        Region("QSA rings, 12 layers (shared with P_1)", QH_RING, QH_RING + QSA_RINGS, ("qhub",), "pass", "QsaHub / QsaRowsCommit"),
        Region("V: the W2 units at R rows (V_HUB_OFFSET 0)", 0, 10 * N_SEL * rows * V_TILE_BYTES, ("streamer", "helper"), "launch",
               "RouteStreamer"),
        Region("S: the QSA rows streamer region", SPAN[0], SPAN[0] + S_REGION, spread, "phase", "QsaRowsHub (multicast) / QsaRowsStreamer"),
        Region("S's control words GO .. ZERO", SPAN[0], SPAN[0] + S_CONTROL, spread, "pass", "QsaRowsHub"),
        Region("S's stamps (TRACE)", SPAN[0] + S_TRACE[0], SPAN[0] + S_TRACE[1], spread, "pass", "QsaRowsStreamer"),
        Region("the R activation rows and the union", *act_rows(rows), spread, "phase", "RouteHub (multicast) / RouteStreamer"),
    ]
    for r in range(rows):
        lo = act_rows(rows)[0] + r * ACT_BYTES
        out.append(Region(f"row {r}'s GO word", lo + ACT_GO, lo + ACT_GO + 4, spread, "pass", f"route hub {r} (reset at the launch's end)"))
    out.append(Region("the union's ready word", act_rows(rows)[0] + rows * ACT_BYTES + READY, act_rows(rows)[0] + rows * ACT_BYTES + READY + 4,
                      spread, "pass", "RouteStreamer"))
    return out


# ---- every multicast and broadcast-span write
@dataclasses.dataclass(frozen=True)
class Write:
    name: str
    writer: str  # the sending role
    dests: tuple  # the roles it lands on
    start: int
    end: int
    kinds: tuple  # the launch kinds it happens in
    phase: str  # "attention", "handoff", "route", "end"
    source: str
    stub: str = ""


PHASES = ("attention", "handoff", "route", "end")  # the order inside a launch (rule 1)


def writes(rows: int) -> list[Write]:
    """Every write that lands on other cores' hub ranges in a launch of P_R (multicasts and the span's broadcasts)."""

    hubs = route_hub_roles(rows)
    everyone = ("streamer", "helper", "head", "idle", "agg", *hubs, *fabric_roles(rows), "qhub")  # the route's rectangles cover the grid
    qsa_dests = tuple(r for r in everyone if r not in ("qhub", "hub0"))  # the QSA rectangles leave out CTRL and hub 2 (qstep.geometry)
    lo = act_rows(rows)[0]
    out = [Write("QSA rows: parameters, queries, lists, PFREE, activations into S", "qhub", qsa_dests, SPAN[0], SPAN[0] + S_REGION,
                 ("qsa",), "attention", "qsa_rows_hub.hpp (multicasts into S)")]
    for r in range(rows):
        row = (lo + r * ACT_BYTES, lo + (r + 1) * ACT_BYTES)
        hub = f"hub{r}"
        out.append(Write(f"row {r}'s activation row (u, lr, block, h, hp, ids, GO)", hub, everyone, *row, ("gdn", "qsa", "lead"), "route",
                         "route_hub.hpp at rows (mc into ACT row r)"))
        out.append(Write(f"row {r}'s GO reset", hub, everyone, row[0] + ACT_GO, row[0] + ACT_GO + 4, ("gdn", "qsa", "lead"), "end",
                         "route_hub.hpp mc_go(scratch, go_addr, 0)"))
        for name, at in (("ATTN", ATTN_P_R), ("STAGE", STAGE_P_R)):
            out.append(Write(f"QSA handoff of row {r}'s output to hub {r} ({name})", "qhub", (hub,), at, at + 20 * 64, ("qsa",), "handoff",
                             f"QsaRowsHub's handoff: each tile's {'first' if name == 'ATTN' else 'second'} 16 values into the route hub's "
                             f"{name} slot (the rebased layout's)"))
    for k in range(R_MAX):  # the GO words of five rows: this launch's, and those S covers at more rows (a later pass's)
        out.append(Write(f"GO zeroing, word {k} of five", "qhub", qsa_dests, go_word(k), go_word(k) + 4, ("qsa",), "handoff",
                         "rule 2 (QsaRowsHub's zero_words before its handoff)"))
    out.append(Write("GO zeroing, the union's ready word", "qhub", qsa_dests, lo + rows * ACT_BYTES + READY, lo + rows * ACT_BYTES + READY + 4,
                     ("qsa",), "handoff", "rule 2 (QsaRowsHub's zero_words)"))
    return out


# ---- the checks
@dataclasses.dataclass
class Finding:
    status: str  # "ok", "FAIL", "PENDING"
    what: str
    stub: str = ""


def _overlap(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


# ---- what a one-row launch reads before it writes (rule 2 the other way: P_1 runs between P_R's launches, ROWS_PROGRAM.md 2.4)
@dataclasses.dataclass(frozen=True)
class P1Word:
    name: str
    roles: tuple  # the cores it is on, in P_R's role names (hub0 is CTRL, qhub hub 2)
    start: int  # offsets from HUB_BASE
    end: int
    reader: str  # the one-row block that reads it before it writes it, and what it expects
    keeper: str  # "shared": P_R uses the same words the same way and leaves them as P_1 expects; "end": P_R overwrites them and
    #              its own last writes (``p1_restores``, section 3.3) leave them as P_1 expects; "untouched": outside the hub
    #              range, where no region or write of P_R lands
    shared_in: tuple = ("route hub low",)  # "shared": the P_R regions that may hold it (the ones that use it as P_1 does)


def p1_slot_rows() -> list[tuple[int, int]]:
    """The bytes of hub 2's nine one-row slots, from QS_SLOT, that a one-row QSA launch writes before its compute reads them: the
    projection rows ``qstep.row_places`` puts there (IQ's rows 0 to 3, K's rows 8 to 15, V's and each query head's rows 0 to 7,
    128 bytes a row), merged.  The rest of each slot, its padding, must be zero (QsaStep.reset's zeros, or P_1's restore)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep

    rows = sorted({a - QS_SLOT for n in range(72) for a in qstep.row_places(n, 0, 0)[:1] if QS_SLOT <= a < QS_SLOT + QS_SLOTS * 4096})
    out = []
    for a in rows:
        if out and out[-1][1] == a:
            out[-1] = (out[-1][0], a + 128)
        else:
            out.append((a, a + 128))
    return out


def p1_slot_padding(slots: bytes) -> list[int]:
    """The offsets (from QS_SLOT) of the nonzero bytes in hub 2's slots' padding: the bytes ``p1_slot_rows`` leaves out, which a
    one-row launch reads before anything of it writes them.  Empty when the slots are as a one-row launch expects them."""

    assert len(slots) == QS_SLOTS * 4096, len(slots)
    written = bytearray(len(slots))
    for lo, hi in p1_slot_rows():
        written[lo:hi] = b"\x01" * (hi - lo)
    return [i for i, (b, w) in enumerate(zip(slots, written)) if b and not w]


def p1_words() -> list[P1Word]:
    """The hub-range words a one-row launch (P_1's QSA, route and GDN launches) reads before it writes them.  Outside the hub range
    and untouched by P_R: the route's two exchange semaphores (global semaphores; every route hub clears them at its end) and the
    activation tensor's GO word (P_1's own tensor below the hub range; the route hub resets it at its end).  The rest of hub 2's
    one-row region and of the streamers' one-row QSA region a one-row launch writes before it reads (its exchanges, partial
    sums, stamps, lists, scores and activations): those P_R may leave as it likes.  Hub 2's slots are not among them: the hub
    reads each slot as a whole tile and a one-row launch writes only some of its rows (``p1_slot_rows``)."""

    out = [P1Word(f"CTRL: ranker {q}'s done word (today's TOP_OFF + {128 * q + 124:,})", ("hub0",), TOP_TODAY + 128 * q + 124,
                  TOP_TODAY + 128 * q + 128, "RouteHub at one row (QSA and GDN launches): BRISC waits for rankers 0 .. 3 to raise theirs "
                  "after the logits, then merges the five records; zero at its start (it clears them at its end)", "end")
           for q in range(RANK_PARTS)]
    out += [P1Word(f"CTRL: {name} (MAILBOX + {off})", ("hub0",), off, off + 4, "RouteHub at one row: NCRISC waits on it; zero at its start "
                   "(the route hub clears it at its end, in P_1 and in P_R alike)", "shared") for name, off in MAILBOX_WORDS]
    out.append(P1Word("hub 2: the one-row QSA hub's NCRISC exchange index (QH_NC)", ("qhub",), QH_NC, QH_NC + 4,
                      "QsaHub: NCRISC waits on it; zero at its start (it clears it at its end; so does the QSA rows hub, at the same "
                      "offset)", "shared", ("QSA rows hub",)))
    out.append(P1Word("hub 2: the one-row QSA hub's scaler tile (QH ONES, the tile and 2,048 zeros)", ("qhub",), QH_ONES, QH_ONES + 4096,
                      "QsaHub's compute: as QsaStep.reset writes it; no one-row launch writes it", "end"))
    out.append(P1Word("hub 2: the one-row QSA hub's nine slots (QS_SLOT .. QS_SS: IQ, K, V, Q0-5)", ("qhub",), QS_SLOT,
                      QS_SLOT + QS_SLOTS * 4096, "QsaHub's compute: each slot as a whole fp32 tile (the norms' sums of squares, the "
                      "rotations); a one-row launch writes some rows of each (p1_slot_rows) before its compute reads them, and the "
                      "rest is QsaStep.reset's zeros", "end"))
    out += [P1Word(f"streamers: the one-row QSA region's {name}", ("streamer",), lo, hi, "QsaStreamer: as QsaStep.reset leaves it (no "
                   "one-row launch writes it; the hub resets GO at its end)", "end") for name, (lo, hi) in P1_QC.items()]
    every = ("streamer", "helper", "head", "idle", "agg", *route_hub_roles(R_MAX), *fabric_roles(R_MAX), "qhub")
    out.append(P1Word("every core: the GO slot of P_1's activation tensor (64 bytes below the hub range)", every,
                      ACT_BASE + ACT_GO - HUB_BASE, ACT_BASE + ACT_BYTES - HUB_BASE, "RouteStreamer's readers and compute on the "
                      "streamers and the helpers: GO, a phase counter, zero at the start (OneShot's start write, oneshot.act_start, on "
                      "every core of the route's rectangles; every one-row launch ends with it zero)", "untouched"))
    return out


def p1_restores(rows: int) -> list[Write]:
    """P_R's last writes of every launch that leave the "end" words of ``p1_words`` as P_1 expects them (P_1's restore, section
    3.3): after RR_ONE's last multicast hub 0 zeroes CTRL's five done words, writes hub 2's scaler tile and zeroes hub 2's nine
    slots (route_hub.hpp ROUTE_P1_RESTORE), and after the route each streamer's BRISC writes its one-row QSA words (the union
    kernel's restore word)."""

    out = [Write(f"P_1's restore: CTRL's ranker {q}'s done word zeroed", "hub0", ("hub0",), TOP_TODAY + 128 * q + 124, TOP_TODAY + 128 * q + 128,
                 ("gdn", "qsa", "lead"), "end", "route_hub.hpp ROUTE_P1_RESTORE (hub 0, after one_end and the write barrier)")
           for q in range(RANK_PARTS)]
    out.append(Write("P_1's restore: hub 2's scaler tile from hub 0's ONES tile and zeros", "hub0", ("qhub",), QH_ONES, QH_ONES + 4096,
                     ("gdn", "qsa", "lead"), "end", "route_hub.hpp ROUTE_P1_RESTORE"))
    out.append(Write("P_1's restore: hub 2's nine one-row slots zeroed", "hub0", ("qhub",), QS_SLOT, QS_SLOT + QS_SLOTS * 4096,
                     ("gdn", "qsa", "lead"), "end", "route_hub.hpp ROUTE_P1_RESTORE (MEM_ZEROS, 512 bytes a write)"))
    out += [Write(f"P_1's restore: a streamer's one-row QSA {name}", "streamer", ("streamer",), lo, hi, ("gdn", "qsa", "lead"), "end",
                  "rows_union_streamer_kernel.cpp (BRISC, after the route)") for name, (lo, hi) in P1_QC.items()]
    return out


def p1_hits(rows: int, word: P1Word) -> list[str]:
    """What of P_R at ``rows`` lands on a P_1 word: its regions on the word's cores and its writes to them."""

    regs = [g.name for g in layout(rows) if set(g.roles) & set(word.roles) and _overlap((g.start, g.end), (word.start, word.end))]
    return regs + [w.name for w in writes(rows) if set(w.dests) & set(word.roles) and _overlap((w.start, w.end), (word.start, word.end))]


def check(rows: int, geo: dict | None = None, split: int | None = None, agg: str | None = None, code: dict | None = None) -> list[Finding]:
    """The layout's and the writes' rules at ``rows`` (b1/ROWS_PROGRAM.md 2.4); with ``geo`` the core map's too."""

    out = []

    def add(ok, what, stub=""):
        out.append(Finding("ok" if ok else ("PENDING" if stub else "FAIL"), what, stub))

    regs = layout(rows)
    # every region inside the hub range
    for g in regs:
        add(0 <= g.start < g.end <= HUB_BYTES, f"{g.name}: [{g.start:,}, {g.end:,}) inside the hub range")
    # a role's pass- and launch-long regions do not overlap each other (the S and activation-row phases share the span by rule 1)
    lasting = [g for g in regs if g.life != "phase"]
    for i, a in enumerate(lasting):
        for b in lasting[i + 1:]:
            hit = set(a.roles) & set(b.roles)
            if hit and _overlap((a.start, a.end), (b.start, b.end)):
                stub = a.stub or b.stub
                add(False, f"{a.name} [{a.start:,}, {a.end:,}) and {b.name} [{b.start:,}, {b.end:,}) overlap", stub)
    # the hubs' own regions stay out of the broadcast span
    for g in regs:
        if g.life != "phase" and set(g.roles) & {"hub0", "qhub", "fabric"}:
            add(not _overlap((g.start, g.end), SPAN) or g.name.startswith(("S's", "row", "the union")),
                f"{g.name} [{g.start:,}, {g.end:,}) clear of the broadcast span")
    # persistent constants outside the span (rule 3)
    for name, rng in zip(("ONES", "MASK"), ONES_MASK):
        add(not _overlap(rng, SPAN), f"the route hubs' {name} [{rng[0]:,}, {rng[1]:,}) outside the span")
    # the activation rows never cover what S keeps across launches (rule 2's control words, the stamps)
    act = act_rows(rows)
    add(not _overlap(act, (SPAN[0], SPAN[0] + S_KEEP)), f"activation rows [{act[0]:,}, {act[1]:,}) clear S's first kilobyte")
    trace = (SPAN[0] + S_TRACE[0], SPAN[0] + S_TRACE[1])
    add(not _overlap(act, trace), f"S's stamps [{trace[0]:,}, {trace[1]:,}) clear of the activation rows")
    zeroed = [w for w in writes(rows) if w.name.startswith("GO zeroing")]
    add(len(zeroed) <= ZERO_MAX, f"the QSA rows hub zeroes {len(zeroed)} words before its handoff (at most {ZERO_MAX})")
    v = next(g for g in regs if g.name.startswith("V"))
    add(v.end <= SPAN[0], f"V [0, {v.end:,}) below the span on the streamers", "")
    # every write lands only where its destinations keep nothing (rule 4 and the layout)
    keep = [g for g in regs if g.life in ("pass", "launch") and not g.name.startswith(("S's", "row", "the union"))]
    for w in writes(rows):
        for g in keep:
            hit = set(w.dests) & set(g.roles)
            if w.name.startswith("QSA handoff") and g.owner == "RouteHub" and g.start >= QH_RING:
                continue  # the handoff writes the hub's own ATTN slot, inside its region by design
            if hit and _overlap((w.start, w.end), (g.start, g.end)):
                add(False, f"{w.name} ({w.writer}) lands on {g.name} of {sorted(hit)}")
    # words that cross a launch (rule 2): S overwrites the GO words and the ready word; a zeroing write must follow in the handoff
    s_write = next(w for w in writes(rows) if w.phase == "attention")
    crossing = [g for g in regs if "GO word" in g.name or "ready word" in g.name]
    for g in crossing:
        if _overlap((s_write.start, s_write.end), (g.start, g.end)):
            fix = [w for w in writes(rows) if w.phase == "handoff" and w.start <= g.start and g.end <= w.end and set(s_write.dests) <= set(w.dests)]
            stub = next((w.stub for w in fix if w.stub), "")
            add(bool(fix) and not stub, f"S overwrites {g.name}: zeroed in the handoff by {', '.join(w.name for w in fix) or 'nothing'}", stub)
    # words that cross from P_1 (rule 2): P_1's QSA launch writes S at the range's base on every core but CTRL and the QSA hub, so
    # what P_R reads before writing on those cores stays out of it (the fabric core's counts and done word)
    p1_dests = tuple(r for r in ("streamer", "helper", "head", "idle", "agg", *route_hub_roles(rows), *fabric_roles(rows)) if r != "hub0")
    for g in regs:
        if g.life == "pass" and g.name.startswith("the fabric core's") and set(g.roles) & set(p1_dests):
            add(not _overlap((g.start, g.end), P1_QSA_S), f"{g.name} [{g.start:,}, {g.end:,}) clear of P_1's QSA S [{P1_QSA_S[0]:,}, {P1_QSA_S[1]:,})")
    # and the other way (P_R before P_1): what a one-row launch reads before it writes is either a word P_R shares with it (the
    # route hubs' MAILBOX, today's offsets, cleared at both programs' ends) or rewritten by the switch's restore
    restores = p1_restores(rows)
    for w in p1_words():
        hits = p1_hits(rows, w)
        if w.keeper == "untouched":
            add(not hits and (w.end <= 0 or w.start >= HUB_BYTES), f"P_1's {w.name}: outside the hub range, and nothing of P_R lands on it"
                + (f", but {', '.join(hits)} do" if hits else ""))
            continue
        if w.keeper == "shared":
            stray = [h for h in hits if not h.startswith(w.shared_in)]
            add(not stray, f"P_1's {w.name}: P_R uses it as P_1 does" + (f", but {', '.join(stray)} land on it" if stray else ""))
            continue
        cover = [x for x in restores if set(w.roles) <= set(x.dests) and x.start <= w.start and w.end <= x.end]
        add(w.keeper == "end" and bool(cover), f"P_1's {w.name}: " + (f"P_R overwrites it ({'; '.join(hits[:2])}); " if hits else "")
            + (f"P_R's end writes it back ({cover[0].source})" if cover else "nothing of P_R's end writes it back"))
    # the restore lands on nothing P_R keeps across its launches, but the GO words, which P_R ends with zero: a zeroing write
    # leaves them so
    for x in restores:
        clash = [g.name for g in regs if g.life == "pass" and set(x.dests) & set(g.roles) and _overlap((x.start, x.end), (g.start, g.end))
                 and not ("GO word" in g.name and "zeroed" in x.name)]
        add(not clash, f"{x.name} [{x.start:,}, {x.end:,}) on nothing P_R keeps across launches" + (f", but on {', '.join(clash)}" if clash else ""))
    # the QSA hold (ROWS_PROGRAM.md 5.6): the last row's GO word is never S's data: S's ACT rows end S, and the word falls in the
    # last row's zero pad, which only a launch at five rows writes
    last = act_rows(rows)[0] + (rows - 1) * ACT_BYTES + ACT_GO
    pad = (SPAN[0] + S_ACT + R_MAX * ACT_ROW - 128, SPAN[0] + S_ACT + R_MAX * ACT_ROW)
    add(S_ACT + R_MAX * ACT_ROW == S_REGION and pad[0] <= last and last + 4 <= pad[1],
        f"the QSA hold's word (row {rows - 1}'s GO, {last:,}) in S's last zero pad [{pad[0]:,}, {pad[1]:,})")
    if geo is not None:
        cmap = core_map(geo, rows, split, agg)
        c = counts(cmap)
        add(len(cmap["roles"]) == CORES, f"{len(cmap['roles'])} cores in the map")
        add(c.get("streamer") == STREAMERS, f"{c.get('streamer')} streamers")
        add(c.get("hub1..R-1", 0) == rows - 1 and c.get("fabric", 0) == (1 if rows > 1 else 0), f"{rows - 1} more route hubs and the fabric core")
        add(c.get("head") == 12 * cmap["split"], f"{c.get('head')} head cores at split {cmap['split']}")
        add(c.get("helper", 0) <= 40, f"{c.get('helper', 0)} helpers")
        noc = geo["noc"]
        rects = geo["rects"]
        inside = lambda xy: any(min(r[0], r[2]) <= noc[f"{xy[0]},{xy[1]}"][0] <= max(r[0], r[2]) and min(r[1], r[3]) <= noc[f"{xy[0]},{xy[1]}"][1] <= max(r[1], r[3]) for r in rects)
        add(inside(tuple(geo["hub2"])), "the QSA hub inside the route's rectangles (rule 4: the activation rows land on it)")
    sizes = dict(CODE, **(code or {}))
    for kind, n in sizes.items():
        add(n <= CODE_LIMIT, f"code a {kind} core {n:,} B ({CODE_LIMIT - n:,} under the ring)")
    return out


def buffers(rows: int, split: int = 4, v_in_hub_range: bool = True) -> dict:
    """Buffers a core kind in P_R (bytes): the CBs the mock build allocates."""

    v = 10 * N_SEL * rows * V_TILE_BYTES
    streamer = F_RING + W01 + ACT_OUT + TILE8 + QSA_STREAM + (0 if v_in_hub_range else v)
    return {"streamer": streamer, "helper": HELPER_CBS, "head": HEAD_CBS[split][rows] + HEAD_RING, "route hub": ROUTE_HUB_CBS, "qhub": HUB2_CBS,
            "fabric": ROUTE_HUB_CBS}


def report(rows: int, geo: dict | None = None, split: int | None = None, agg: str | None = None, code: dict | None = None) -> tuple[int, int, int]:
    findings = check(rows, geo, split, agg, code)
    for f in findings:
        print(f"  [{f.status}] {f.what}" + (f" (stub {f.stub}: {STUBS[f.stub][0]})" if f.stub else ""))
    print("  landed: " + "; ".join(f"{k} ({v[0]})" for k, v in LANDED.items()))
    n = {s: sum(f.status == s for f in findings) for s in ("ok", "FAIL", "PENDING")}
    return n["ok"], n["FAIL"], n["PENDING"]
