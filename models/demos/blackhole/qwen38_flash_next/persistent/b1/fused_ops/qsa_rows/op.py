"""qsa_rows: one QSA layer's attention for R consecutive tokens in one launch (stage S4, NOTES 30; b1/QSA_ROWS.md).

The launch runs at positions P .. P + R - 1 (P read on the device from the position scalar, R = 1 .. R_MAX) on the one-row
launch's cores: the 40 streamers run the QsaRowsStreamer block, the second hub core (qstep.second_hub) the QsaRowsHub block, and
the fabric runs on the hub core as in the one-row launch.  Every row is bit for bit the one-row launch (QsaStreamer and QsaHub
with the position on the device) that a sequential decode would run for its token: its attention output, its K|V row, its block
key and its kept blocks.  Row r's attention output goes to row r of the output tensor (today's tensor form with R rows) and, with
``handoff``, to route hub r of the rows program, whose handoff semaphore the hub then raises.

The layer's ring of raw index keys is not written by the launch: row r's raw key goes to the layer's RAW slot r, and
``commit_program`` copies the first n rows' into the ring once the verify step knows n, with P and n given or read from device
scalars (QSA_ROWS.md, section 4).

``union=True`` lays the launch out as the rows program (stage S5, ROWS_PROGRAM.md 2.4) needs it: the hub's PART becomes a
buffer of the hub core, the rest of its region sits below the broadcast span (``U["SPAN"]`` from the region's base) with the
rings at the one-row hub's offset, the raw keys also go to a DRAM tensor (``raw_tensor``), and S starts at ``s_base`` (the span's
base in the rows program).  ``zero_words`` are multicast to zero before the first handoff (the route's GO words, which S
overwrites on the other cores).

Nothing here changes a build without rows: the blocks, kernels and layouts are this module's own, the one-row launch keeps its
own (``one_program`` builds it from QsaStep.pieces and the QsaStreamer and QsaHub blocks, for the probe's reference).

Two switches change how the attention runs, never what it computes (every row stays bit for bit the one-row launch's):
``split=2`` runs the odd rows' attention on a second set of 40 cores the launch otherwise leaves idle (``set_b_cores``), into
a second partial-sum area on the hub (PART_B, a CB of the hub core alone), so one set's product overlaps the hub's sums and
gate of the other set's row; ``deep=True`` gives the streamers' OUT CB 64 pages (a whole row's 60 partial-sum pages), sends
those pages 8 to a flush, and lets the hub's fronts run ahead by a row (every row's scratch ring built at once; the hub's O1
and Q CBs hold two rows); ``agg=True`` gives each row an aggregator on an idle core (``agg_cores``, the QsaRowsAgg block),
which sums the row's counts each round and merges its list, so the hub's R rows of sums and merges run on R cores at once;
``xg=True`` exchanges and multicasts each row's gated values as soon as the row is gated, while the next row's attention runs,
rather than all rows' after the last.

``cuts`` (a bit word, ``CUT_*``; 0 builds the hub as before) changes how the hub moves bytes, never which bytes: ``CUT_OUT``
sends the output phase's zero words back to back and hands each row in one 1,280-byte write (a ``Handoff`` with ``stage`` 0),
with one wait for the semaphores' acknowledgements after the last row; ``CUT_IN`` reads the layer input a tile face at a time
(the R rows at once) and puts each row's halves in place with local NoC writes rather than the BRISC's loads and stores;
``CUT_FTRACE`` stamps each row's front on the hub's compute and the BRISC's preparation (``front_trace``); ``CUT_PREP`` writes
the scaler tile of row 0's window and copies it to the further rows' with local NoC writes, and converts the cos | sin rows a word
(two values) a load, in the preparation the BRISC runs while the projections do.  ``CUT_ROWTILE`` is the streamers' bit (the hub's
word never carries it): at R > 1 the projections and the output projection multiply each weight tile once into one 8x32 tile
that holds the R rows, which the unpacker gathers from the rows' 1x32 tiles (b1/row_tile.hpp, b1/ROWTILE.md), instead of once a
row; the streamer kernel takes the define QR_ROW_TILE, two named CT args and two CBs (``ROW_TILE_IDS``), and every row's sums
stay the one-row launch's.  At R = 1 the bit changes nothing.  ``CUT_PHASED`` (the hub's, with ``deep``) runs each row's front
in two halves: the index query and the block key a row at a time, then the cache row and the queries of every row while the
selection runs (qsa_rows.hpp); ``front_trace`` then also holds the second halves' stamps from ``C_SECOND``.  Two of the hub's
bits are diagnostics for the fronts: ``CUT_TTRACE`` (with ``CUT_PHASED`` and ``CUT_FTRACE``) has each of the hub's three
compute threads write the last point of the fronts it passed into its own word (``thread_trace``), and ``CUT_SERIAL`` (with
``CUT_PHASED``) has the BRISC wait for every second half before the index queries' exchange, so the second halves run alone.
The hub stamps every phase (``STAMP``, ``stamps``) and every streamer its own (``TRACE``, ``trace``).

  * ``S`` and ``H``: the streamers' and the hub's region layout at R_MAX rows, ``U`` the rows program's (qsa_rows.hpp's;
    ``header_layout`` reads the header, test_stage3.py checks they agree);
  * ``rows_places(n, q)``: where projection output tile n of row 0 goes in the hub's region, a second place, and the stride a row;
  * ``RowsAttention(step)``: ``program`` (the launch at R rows), ``one_program`` (the one-row reference), ``commit_program``,
    ``reset`` (the regions' constants, on chips), ``write_ring`` / ``ring`` / ``lists`` / ``stamps`` / ``trace`` (the probe's
    views), ``receiver_kernel`` (the probe's stand-in for route hub r).
"""

from __future__ import annotations

import re
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import ttnn

from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
from models.demos.blackhole.qwen38_flash_next.persistent import qcore
from models.demos.blackhole.qwen38_flash_next.persistent import qstep
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as s3
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = Path(__file__).resolve().parent / "kernels"
BLOCKS = KDIR.parents[2] / "unified_kernels"
HEADER = BLOCKS / "qsa_rows.hpp"
ROWS_STREAMER = KDIR / "qsa_rows_streamer_kernel.cpp"
ROWS_HUB = KDIR / "qsa_rows_hub_kernel.cpp"
RECEIVER = KDIR / "qsa_rows_receiver_kernel.cpp"
ONE_STREAMER = KDIR / "qsa_one_streamer_kernel.cpp"
COMMIT = KDIR / "qsa_rows_commit_kernel.cpp"
AGG = KDIR / "qsa_rows_agg_kernel.cpp"

R_MAX = 5
CORES, RANKS, ROUNDS = 40, 4, 4
LIST, PARAM_ROW, STR_IN, STR_G = 1088, 128, 80, 194
ACT_ROW, OUTP_ROW, RAW_ROW, N_LAYERS = STR_G * 64, 4 * 4096, 768, 12


def _up(v: int, to: int) -> int:
    return -(-v // to) * to


def layout() -> tuple[dict, dict]:
    """The streamers' region (S) and the hub's (H) at R_MAX rows, from their rules (qsa_rows.hpp holds the numbers)."""

    s = dict(GO=0, POS=16, PFREE=32, PFREE_B=48, PB=64, PA=80, HIST=96, FLAG=256, ZERO=320, TRACE=384, PARAM=640, QI=1280, QI_ROW=1024,
             Q_ROW=3200, MASK_ROW=2048, SCORES_ROW=1024)
    s["Q"] = s["QI"] + R_MAX * s["QI_ROW"]
    s["ONES"] = _up(s["Q"] + R_MAX * s["Q_ROW"], 2048)
    s["MASK"] = s["ONES"] + 2048
    s["SCORES"] = s["MASK"] + R_MAX * s["MASK_ROW"]
    s["LISTS"] = s["SCORES"] + R_MAX * s["SCORES_ROW"]
    s["IDS"] = s["LISTS"] + RANKS * R_MAX * LIST
    s["ACT"] = s["IDS"] + R_MAX * LIST
    s["REGION"] = s["ACT"] + R_MAX * ACT_ROW
    qh = qstep.QH
    h = dict(PARAM=512, XG=2048, PART=qh["PART"])
    h["COMMIT"] = h["PARAM"] + R_MAX * PARAM_ROW  # the commit's scalars (P, and n 64 bytes on)
    h["CTRACE"] = h["COMMIT"] + 128  # the hub compute's front stamps (CUT_FTRACE), below the gated exchange
    h["TTRACE"] = h["CTRACE"] + 64  # its threads' last points (CUT_TTRACE), after the 16 stamps
    h["XIN"] = h["PART"]
    h["XQ"] = h["XIN"] + R_MAX * RANKS * 1280
    h["XH"] = h["XQ"] + R_MAX * RANKS * 256
    h["HIST"] = h["XH"] + ROUNDS * RANKS * R_MAX * 64
    h["IDS"] = h["HIST"] + ROUNDS * CORES * R_MAX * 32
    h["SCR_ROWS"] = h["HIST"]
    h["XI"] = h["IDS"] + R_MAX * CORES * LIST
    h["PRE_END"] = h["XI"] + RANKS * R_MAX * LIST
    h["OUTP"] = h["PART"]
    h["OUT"] = h["OUTP"] + R_MAX * OUTP_ROW
    h["WIN0"] = h["PART"] + CORES * 8192 + 8192
    h["WIN"] = qh["TMP"] - qh["SLOT"]
    h["ONE_SLOT"] = qh["SLOT"]
    h["TMP"] = h["WIN0"] + R_MAX * h["WIN"]
    h["SCR"] = h["TMP"] + R_MAX * 3072
    h["RING"] = h["SCR"] + 4096
    h["RAW"] = h["RING"] + N_LAYERS * 4096
    h["REGION"] = h["RAW"] + N_LAYERS * R_MAX * RAW_ROW
    assert h["PRE_END"] <= h["PART"] + CORES * 8192 and h["OUT"] + R_MAX * 4096 <= h["PART"] + CORES * 8192
    assert h["XG"] + R_MAX * ACT_ROW <= h["PART"] and h["PARAM"] + R_MAX * PARAM_ROW <= h["XG"]
    assert s["TRACE"] + 4 * 64 <= min(s["PARAM"], 1024), "S's control words and stamps in its first kilobyte"
    return s, h


def union_layout(h: dict, s: dict) -> dict:
    """The rows program's hub layout (ROWS_PROGRAM.md 2.4), offsets from the hub range's base: the launch's raw keys after the gated
    exchange, the windows, landing area and scratch ring after them and below the broadcast span, the rings at the one-row hub's
    QS_RING; PART is a buffer of the hub core (PART_BYTES)."""

    u = dict(RANGE=osh.HUB_BYTES, RING=qstep.QH["RING"], RAW=_up(h["XG"] + R_MAX * ACT_ROW, 512))
    u["WIN0"] = _up(u["RAW"] + R_MAX * RAW_ROW, 4096)
    u["TMP"] = u["WIN0"] + R_MAX * h["WIN"]
    u["SCR"] = u["TMP"] + R_MAX * 3072
    u["LOW_END"] = u["SCR"] + 4096
    u["SPAN"] = u["RING"] - (s["REGION"] + 256)  # the span: S and 256 bytes above it, as the rows program lays it out
    assert u["LOW_END"] <= u["SPAN"] and u["RING"] + N_LAYERS * 4096 <= u["RANGE"]
    return u


S, H = layout()
U = union_layout(H, S)
PART_BYTES = CORES * 8192  # PART: a row's partial sums, and before and after the attention the arrays aliased in it
ZERO_MAX = 8  # the words a launch can zero before its handoff (QsaRowsHub::ZERO_MAX)
HANDOFF_SEM = 9  # every route hub's handoff semaphore in the rows program (ROWS_PROGRAM.md 2.3)


def header_layout(path: Path = HEADER) -> tuple[dict, dict]:
    """qsa_rows.hpp's S_* and H_* numbers (and WIN, ONE_SLOT, R_MAX), as written there."""

    s, h = {}, {}
    for name, value in re.findall(r"constexpr uint32_t (\w+) = (\d+);", path.read_text()):
        if name.startswith("S_"):
            s[name[2:]] = int(value)
        elif name.startswith("H_"):
            h[name[2:]] = int(value)
        elif name in ("WIN", "ONE_SLOT"):
            h[name] = int(value)
        elif name == "R_MAX":
            h["R_MAX"] = s["R_MAX"] = int(value)
    return s, h


def header_union(path: Path = HEADER) -> dict:
    """qsa_rows.hpp's U_* numbers (the rows program's layout), as written there."""

    return {k[2:]: int(v) for k, v in re.findall(r"constexpr uint32_t (U_\w+) = (\d+);", path.read_text())}


def header_constants(names: tuple[str, ...], path: Path = HEADER) -> dict:
    """qsa_rows.hpp's numbers of these names (one constexpr each)."""

    found = {k: int(v) for k, v in re.findall(r"constexpr uint32_t (\w+) = (\d+);", path.read_text()) if k in names}
    missing = set(names) - set(found)
    if missing:
        raise RuntimeError(f"qsa_rows.hpp has no {sorted(missing)}")
    return found


def header_stamps(path: Path = HEADER) -> tuple[dict, dict]:
    """The hub's stamp slots (T_*: word index at QH_STAMP) and a streamer's trace slots (TN_*, TB_*, TT_*: word index at S_TRACE)."""

    text = path.read_text()
    hub = {k[2:]: int(v) for k, v in re.findall(r"\b(T_\w+) = (\d+)", text)}
    core = {k: int(v) for k, v in re.findall(r"\b(T[NBT]_\w+) = (\d+)", text)}
    core["WORDS"] = int(re.search(r"TRACE_WORDS = (\d+)", text).group(1))
    return hub, core


STAMP, TRACE = header_stamps()
PB_CB, PA_CB, DONE_B_SEM, AGG_SEM = (lambda c: (c["PB_CB"], c["PA_CB"], c["DONE_B_SEM"], c["AGG_SEM"]))(
    header_constants(("PB_CB", "PA_CB", "DONE_B_SEM", "AGG_SEM")))
RAW_PAGE, H_COMMIT = (lambda c: (c["RAW_PAGE"], c["H_COMMIT"]))(header_constants(("RAW_PAGE", "H_COMMIT")))
CUT_OUT, CUT_IN, CUT_FTRACE, CUT_ROWTILE, CUT_PREP, CUT_HEADS, CUT_KEYS, CUT_ATOMIC, CUT_STAGE, CUT_KEYED, CUT_CANDS, CUT_PHASED, H_CTRACE, C_WORDS = (
    lambda c: (c["CUT_OUT"], c["CUT_IN"], c["CUT_FTRACE"], c["CUT_ROWTILE"], c["CUT_PREP"], c["CUT_HEADS"], c["CUT_KEYS"], c["CUT_ATOMIC"],
               c["CUT_STAGE"], c["CUT_KEYED"], c["CUT_CANDS"], c["CUT_PHASED"], c["H_CTRACE"], c["C_WORDS"]))(
    header_constants(("CUT_OUT", "CUT_IN", "CUT_FTRACE", "CUT_ROWTILE", "CUT_PREP", "CUT_HEADS", "CUT_KEYS", "CUT_ATOMIC", "CUT_STAGE",
                      "CUT_KEYED", "CUT_CANDS", "CUT_PHASED", "H_CTRACE", "C_WORDS")))
CUT_TTRACE, CUT_SERIAL, H_TTRACE, C_THREADS = (lambda c: (c["CUT_TTRACE"], c["CUT_SERIAL"], c["H_TTRACE"], c["C_THREADS"]))(
    header_constants(("CUT_TTRACE", "CUT_SERIAL", "H_TTRACE", "C_THREADS")))
# CUT_TTRACE's points (qsa_rows.hpp's WP_*): the last point of a half a compute thread passed
WHERE = {k: int(v) for k, v in re.findall(r"constexpr uint32_t WP_(\w+) = (\d+);", HEADER.read_text())}
A_HEADS, A_CHUNKS, HU_ROW = (lambda c: (c["A_HEADS"], c["A_CHUNKS"], c["HU_ROW"]))(header_constants(("A_HEADS", "A_CHUNKS", "HU_ROW")))
C_PREP = 2 * R_MAX  # CUT_FTRACE's two preparation stamps in front_trace's words (qsa_rows::C_PREP)
C_SECOND = C_PREP + 2  # with CUT_PHASED: the second halves' start and end, the last sent, and how many went before the lists
CUTS = (CUT_OUT | CUT_IN | CUT_FTRACE | CUT_ROWTILE | CUT_PREP | CUT_HEADS | CUT_KEYS | CUT_ATOMIC | CUT_STAGE | CUT_KEYED | CUT_CANDS
        | CUT_PHASED | CUT_TTRACE | CUT_SERIAL)
HUB_CUTS = CUT_OUT | CUT_IN | CUT_FTRACE | CUT_PREP | CUT_ATOMIC | CUT_PHASED | CUT_TTRACE | CUT_SERIAL  # the hub's word (qr_cuts)
STREAM_CUTS = CUT_KEYS | CUT_ATOMIC | CUT_STAGE | CUT_KEYED | CUT_CANDS  # the streamers' BRISC word (qr_scuts)


def check_cuts(cuts: int, deep: bool, agg: bool) -> None:
    """The cuts word's rules: its bits, and what each bit needs (ValueError otherwise).  CUT_ATOMIC adds the counts at the
    aggregators; CUT_STAGE stages CUT_HEADS's pages; CUT_KEYED and CUT_CANDS change the two-key loops (CUT_KEYS); CUT_STAGE and
    CUT_CANDS use the deep form's OUT CB of 64 pages as their memory; CUT_PHASED keeps the second halves' pages in the deep form's
    O1 and Q, after every row's token went at once; CUT_TTRACE and CUT_SERIAL work on CUT_PHASED's halves, and CUT_TTRACE's words
    are zeroed with CUT_FTRACE's stamps."""

    if cuts & ~CUTS:
        raise ValueError(f"cuts {cuts:#x}: CUT_OUT, CUT_IN, CUT_FTRACE, CUT_ROWTILE, CUT_PREP, CUT_HEADS, CUT_KEYS, CUT_ATOMIC, CUT_STAGE, "
                         "CUT_KEYED, CUT_CANDS, CUT_PHASED, CUT_TTRACE and CUT_SERIAL only")
    if cuts & CUT_ATOMIC and not agg:
        raise ValueError("cuts & CUT_ATOMIC: the counts go to the aggregators (agg=True)")
    if cuts & CUT_STAGE and not cuts & CUT_HEADS:
        raise ValueError("cuts & CUT_STAGE: it stages CUT_HEADS's pages")
    if cuts & (CUT_KEYED | CUT_CANDS) and not cuts & CUT_KEYS:
        raise ValueError("cuts & (CUT_KEYED | CUT_CANDS): they change CUT_KEYS's loops")
    if cuts & (CUT_STAGE | CUT_CANDS) and not deep:
        raise ValueError("cuts & (CUT_STAGE | CUT_CANDS): the deep form's OUT CB holds the stage and the lists (deep=True)")
    if cuts & CUT_PHASED and not deep:
        raise ValueError("cuts & CUT_PHASED: the second halves' pages wait in the deep form's O1 and Q (deep=True)")
    if cuts & (CUT_TTRACE | CUT_SERIAL) and not cuts & CUT_PHASED:
        raise ValueError("cuts & (CUT_TTRACE | CUT_SERIAL): they work on CUT_PHASED's halves")
    if cuts & CUT_TTRACE and not cuts & CUT_FTRACE:
        raise ValueError("cuts & CUT_TTRACE: its words are zeroed with CUT_FTRACE's stamps")
def where(word: int) -> str:
    """A CUT_TTRACE word as text: the half, the row and the last point the thread passed ("-" when it passed none)."""

    if not word:
        return "-"
    point, half = word & 0xFF, {1: "first", 2: "second"}.get(word >> 12, str(word >> 12))
    if WHERE["SCALAR"] <= point < WHERE["O1"]:
        name = f"SCALAR {point - WHERE['SCALAR']}"
    else:
        name = {v: k for k, v in WHERE.items()}.get(point, str(point))
    return f"{half} half row {(word >> 8) & 0xF} past {name}"


# CUT_ROWTILE's CBs on the streamers (act8_cb, out8_cb): above the attention's 0 .. 10, and the rows program's own row-tile CBs
# on the same cores (its row_tile.UNION_IDS), with the same formats and pages, so the two blocks can share them
ROW_TILE_IDS = (15, 16)
# CUT_HEADS's CBs on the streamers (and set B's cores): the mask's unit rows, a row's exponentials and its attention pages, above
# every id the rows program gives those cores (the attention's 0 to 10, the route's 11 to 13, V's 14, the row tile's 15 and 16)
HEADS_IDS = (17, 18, 19)
AO8_PAGES = 2 * (A_CHUNKS + 1)  # two rows' nine pages: a row's product never waits for the writer to send the row before's
A = {k[2:]: v for k, v in header_constants(("A_HIST", "A_IDS", "A_SUM", "A_LIST", "A_END")).items()}  # an aggregator's arrays
PARAM_ROUNDS = header_constants(("PARAM_ROUNDS",))["PARAM_ROUNDS"]  # a row's decisions a round, in its parameters
DEEP_OUT_PAGES, DEEP_BATCH = 64, 8  # deep=True: the streamers' OUT CB (16 pages otherwise) and its pages a flush (1 otherwise)


def idle_cores(geo) -> list[tuple[int, int]]:
    """The cores the launch leaves idle, row by row: inside the multicast rectangles (which leave out the two hub cores, so the
    hub's multicasts reach them) and not a streamer."""

    def inside(xy):
        x, y = geo.noc[xy]
        return any(min(x0, x1) <= x <= max(x0, x1) and min(y0, y1) <= y <= max(y0, y1) for x0, y0, x1, y1, _, _ in geo.rects)

    streamers = set(geo.streamers)
    return [c for c in sorted(geo.noc, key=lambda c: (c[1], c[0])) if c not in streamers and inside(c)]


def set_b_cores(geo) -> list[tuple[int, int]]:
    """Set B of the split: the first 40 idle cores.  Core j of set B takes core j's blocks."""

    idle = idle_cores(geo)
    if len(idle) < CORES:
        raise RuntimeError(f"{len(idle)} idle cores: the split needs {CORES}")
    return idle[:CORES]


def agg_cores(geo) -> list[tuple[int, int]]:
    """The rows' aggregators (agg): the R_MAX idle cores after set B's, row r's the r-th."""

    idle = idle_cores(geo)
    if len(idle) < CORES + R_MAX:
        raise RuntimeError(f"{len(idle)} idle cores: set B and the aggregators need {CORES + R_MAX}")
    return idle[CORES : CORES + R_MAX]


def header_pages(path: Path = HEADER) -> dict:
    """qsa_rows.hpp's page counts of the CBs a row leaves at their bases (FRONT_PAGES, O1_PAGES, GROUPS)."""

    found = dict(re.findall(r"constexpr uint32_t (FRONT_PAGES|O1_PAGES|GROUPS) = (\d+);", path.read_text()))
    return {k: int(v) for k, v in found.items()}


def cb_pages(cbs) -> dict[int, int]:
    """A CB index's pages over the descriptors given (the last descriptor's, when an index has several)."""

    return {int(f.buffer_index): int(c.total_size) // int(f.page_size) for c in cbs for f in c.format_descriptors}


def check_pages(pieces) -> None:
    """The kernels realign the hub's X2, SS, RC and O1 and the streamers' T and E after each row by the header's page counts
    (qsa_rows.hpp, skip_pages): the one-row pieces must hold exactly those pages."""

    want = header_pages()
    if want["GROUPS"] != qcore.GROUPS:
        raise RuntimeError(f"qsa_rows.hpp GROUPS {want['GROUPS']}, qcore.GROUPS {qcore.GROUPS}")
    hub, stream = cb_pages(pieces.hub_cbs), cb_pages(pieces.stream_cbs)
    need = {qstep.H_X2: want["FRONT_PAGES"], qstep.H_SS: want["FRONT_PAGES"], qstep.H_RC: want["FRONT_PAGES"], qstep.H_O1: want["O1_PAGES"]}
    for index, n in need.items():
        if hub.get(index) != n:
            raise RuntimeError(f"hub CB {index}: {hub.get(index)} pages, the rows kernels assume {n}")
    for name, per_group in (("T", 16), ("E", 6)):
        if stream.get(pieces.ids[name]) != per_group * want["GROUPS"]:
            raise RuntimeError(f"streamer CB {name}: {stream.get(pieces.ids[name])} pages, the rows kernels assume {per_group * want['GROUPS']}")


def rows_places(n: int, q: int, union: bool = False) -> tuple[int, int, int]:
    """Where projection output tile n of row 0 goes in the hub's region, where a second time (0: nowhere), and the stride from one
    row to the next.  The one-row launch's places (qstep.row_places) moved into row r's front window, except the raw index key's
    four tiles (n = 4..7), which go to the layer's RAW slot of the row instead of the ring (union: the launch's raw keys at
    U["RAW"], which the hub copies to the RAW tensor)."""

    if 4 <= n < 8:
        t, raw = n - 4, U["RAW"] if union else H["RAW"] + q * R_MAX * RAW_ROW
        return raw + t * 128, (raw + 512 + (1 - t) * 128 if t < 2 else 0), RAW_ROW
    first, second = qstep.row_places(n, 0, q)
    shift = (U if union else H)["WIN0"] - qstep.QH["SLOT"]
    if not qstep.QH["SLOT"] <= first < qstep.QH["TMP"]:
        raise ValueError(f"projection tile {n} lands outside the front window")
    return first + shift, (second + shift if second else 0), H["WIN"]


def window(r: int, union: bool = False) -> int:
    """Row r's front window: the base the hub's compute runs row r's norms and rotations on (an offset from the region's base)."""

    return (U if union else H)["WIN0"] - qstep.QH["SLOT"] + r * H["WIN"]


STREAM_CONFIG = dict(fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, full_sync=True)


def row_tile_cbs(cores) -> list:
    """CUT_ROWTILE's CBs on the streamers ``cores``: act8_cb (one 8x32 bf16 page, which gives the matmul init in0's geometry;
    the gather writes no tile to it) and out8_cb (8x32 fp32 pages, a unit's R rows each), at ``ROW_TILE_IDS`` with row_tile.py's
    formats and pages (the rows program's row-tile CBs)."""

    def cb(index, dtype, page, pages):
        return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page, tile=ttnn.TileDescriptor(ttnn.Tile([8, 32])))])

    return [cb(ROW_TILE_IDS[0], ttnn.bfloat16, row_tile.ACT8_PAGE, row_tile.ACT8_PAGES),
            cb(ROW_TILE_IDS[1], ttnn.float32, row_tile.OUT8_PAGE, row_tile.OUT_PAGES)]


def heads_cbs(cores) -> list:
    """CUT_HEADS's CBs on ``cores`` at ``HEADS_IDS``: hu (8x32 bf16, A_HEADS pages of 512 bytes: the mask's unit row at the start of
    each, HU_ROW apart; it also gives the scores' matmul init in0's geometry), e8 (8x32 fp32, a page a group: a row's exponentials)
    and ao8 (8x32 fp32, AO8_PAGES: a row's eight product pages and its sums)."""

    def cb(index, dtype, page, pages):
        return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page, tile=ttnn.TileDescriptor(ttnn.Tile([8, 32])))])

    return [cb(HEADS_IDS[0], ttnn.bfloat16, HU_ROW, A_HEADS), cb(HEADS_IDS[1], ttnn.float32, 1024, qcore.GROUPS),
            cb(HEADS_IDS[2], ttnn.float32, 1024, AO8_PAGES)]


@dataclass
class Handoff:
    """Row r's output to route hub r: ``hubs`` the route hubs' NOC coordinates (a row each, the same on every chip), ``attn`` and
    ``stage`` the L1 addresses on a route hub of the first and second 16 values (32 bytes each) of each of the chip's 20 tiles of
    the row (64 bytes a tile); with ``stage`` 0 (CUT_OUT), the row's 1,280 bytes in one write at ``attn`` (each tile's 32 values
    in its 64 bytes: the layout the route hub builds at ATTN from the output tensor).  ``attn`` is required: the rows program
    always gives it, and a route hub reading row r from the output tensor instead is not a form this launch builds.  ``sem``: the
    handoff semaphore id.  The probe's: ``receivers`` (logical coordinates, a row each) run a stand-in for the route hubs that
    waits on ``sem``, does the route hub's part of the form (nothing, or its copy of the second halves) and writes four words at
    ``receipt`` (QsaRowsReceiver); ``attn`` and ``stage`` are then the stand-ins' own L1 addresses."""

    hubs: list
    attn: int
    stage: int
    sem: int = HANDOFF_SEM
    receivers: list | None = None
    receipt: int = 0


class RowsAttention:
    """The launch at R rows on a QsaStep's cores and tensors (its position on the device), and the one-row reference."""

    def __init__(self, step: qstep.QsaStep):
        if step.position_source != "device":
            raise RuntimeError("the launch at R rows reads P on the device: build the QsaStep with QWEN38_QSA_POS=device")
        self.step, self.geo = step, step.geo
        self.sreg = step.base  # S's base in the last program built (the probe's views read S there)
        self._raw = self._n = None

    def _check(self, rows: int, position: int):
        if not 1 <= rows <= R_MAX:
            raise ValueError(f"{rows} rows: 1 to {R_MAX}")
        complete = (position + rows) // 4
        if qstep.position_rows_max(-(-complete // 32)) > qcore.MAX_ROWS:
            raise RuntimeError(f"positions {position}..{position + rows - 1}: a streamer would score more than {qcore.MAX_ROWS} key tile rows")
        if len(self.step.layers) > N_LAYERS:
            raise ValueError(f"at most {N_LAYERS} QSA layers")

    def program(self, q: int, rows: int, position: int, cache, keys, block, out, *, split: int = 1, deep: bool = False,
                agg: bool = False, xg: bool = False, union: bool = False, s_base: int | None = None, handoff=None, zero_words=(),
                agg_sem: int = AGG_SEM, cuts: int = 0) -> ttnn.MeshProgramDescriptor:
        """The launch at ``rows`` rows of QSA layer ``q`` from ``position`` (the scalar must hold it; the program depends on it
        modulo 4 alone).  ``block``: the layer input, row r token P + r (today's block tensor with ``rows`` rows); ``out``: the
        attention output in the same form, or None.  ``split``: 2 runs the odd rows' attention on set B; ``deep``: the streamers'
        OUT CB holds a row's 60 partial-sum pages, which go out 8 to a flush, and the hub's fronts run ahead by a row; ``agg``: each
        row's sums of the rounds and its list merge on the row's aggregator (semaphore ``agg_sem``); ``xg``: each row's gated
        values exchanged and multicast as soon as the row is gated; ``union``: the rows program's layout, with S at ``s_base``
        (default: the region's base); ``handoff``: row r's output to route hub r (``Handoff``); ``zero_words``: L1 addresses
        (16-byte aligned, at most ZERO_MAX) multicast to zero before the first handoff; ``cuts``: CUT_* (the module's docstring)."""

        self._check(rows, position)
        if split not in (1, 2):
            raise ValueError(f"split {split}: 1 or 2")
        if union and split == 2:
            raise ValueError("union: the rows program has no set B (ROWS_PROGRAM.md 2.2), and PART and PART_B together do not fit the hub")
        if len(zero_words) > ZERO_MAX or any(w % 16 for w in zero_words):
            raise ValueError(f"zero_words: at most {ZERO_MAX} addresses, each 16-byte aligned")
        if handoff is not None and len(handoff.hubs) < rows:
            raise ValueError(f"handoff: {len(handoff.hubs)} route hubs for {rows} rows")
        if out is None and handoff is None:
            raise ValueError("the rows' output goes nowhere: give out, or a handoff")
        if handoff is not None and not handoff.attn:
            raise ValueError("handoff: no ATTN address; the route hub reading row r from the output tensor is not a form this launch "
                             "builds (the rows program gives ATTN)")
        if handoff is not None and (handoff.attn % 16 or handoff.stage % 16):
            raise ValueError("handoff: the route hub's addresses must be 16-byte aligned (a NoC write keeps its source's low bits)")
        if handoff is not None and not handoff.stage and not cuts & CUT_OUT:
            raise ValueError("handoff: a row in one write (stage 0) needs cuts & CUT_OUT")
        check_cuts(cuts, deep, agg)
        rt8 = bool(cuts & CUT_ROWTILE) and rows > 1
        heads8 = bool(cuts & CUT_HEADS)
        step, geo = self.step, self.geo
        strip = step.strips[step.layers[q]]
        p = step.pieces(q, position, cache, keys, block)  # the one-row parts: buffers, rectangles, counters, the line
        check_pages(p)
        ids, hub = p.ids, step.base
        sreg = hub if s_base is None else s_base
        if not (hub <= sreg and sreg + S["REGION"] + (A["END"] - A["HIST"] if agg else 0) <= hub + (U["RANGE"] if union else max(H["REGION"], U["RANGE"]))):
            raise ValueError(f"S at {sreg} is outside the hub range from {hub}")
        self.sreg = sreg
        defines = [(k, v) for k, v in p.hub_defines if k in s3.QSA_KEPT]
        out_pages, batch = (DEEP_OUT_PAGES, DEEP_BATCH) if deep else (16, 1)
        stream_cbs = [c for c in p.stream_cbs if ids["OUT"] not in {int(f.buffer_index) for f in c.format_descriptors}]
        stream_cbs.append(fl.tiny_cb(ids["OUT"], ttnn.float32, 128, out_pages, p.st))
        hub_cbs = list(p.hub_cbs)
        if deep:
            # the fronts run ahead by a row: O1 and Q hold two rows' pages (each row's run starts at a page that leaves it whole);
            # CUT_PHASED: O1 every row's first-half run of two pages, then the R cache rows, and Q the R rows' two tiles
            deeper = ({qstep.H_O1: 3 * rows, qstep.H_Q: 2 * rows} if cuts & CUT_PHASED
                      else {qstep.H_O1: 2 * header_pages()["O1_PAGES"], qstep.H_Q: 4})
            hub_cbs = [c for c in hub_cbs if not deeper.keys() & {int(f.buffer_index) for f in c.format_descriptors}]
            hub_cbs += [fp.cb_descriptor(index, ttnn.bfloat16, 2048, pages, p.hub) for index, pages in deeper.items()]
            if len(hub_cbs) != len(p.hub_cbs) or any(cb_pages(hub_cbs)[index] != n for index, n in deeper.items()):
                raise RuntimeError("deep: the hub's O1 and Q CBs were not replaced one for one")
        if len(stream_cbs) != len(p.stream_cbs) or cb_pages(stream_cbs)[ids["OUT"]] != out_pages:
            raise RuntimeError("the streamers' OUT CB was not replaced one for one")
        cbs = stream_cbs + [p.f_cb, p.act_cb] + hub_cbs
        if rt8:
            if set(ROW_TILE_IDS) & set(ids.values()):
                raise RuntimeError(f"rows in one tile: CBs {ROW_TILE_IDS} clash with the streamers' {sorted(ids.values())}")
            cbs += row_tile_cbs(p.st)
        if heads8:
            if set(HEADS_IDS) & (set(ids.values()) | set(ROW_TILE_IDS)):
                raise RuntimeError(f"heads in one tile: CBs {HEADS_IDS} clash with the streamers' {sorted(ids.values())} or {ROW_TILE_IDS}")
            cbs += heads_cbs(p.st)
        if union:
            cbs.append(fp.cb_descriptor(PA_CB, ttnn.float32, 4096, PART_BYTES // 4096, p.hub))  # PART, a buffer of the hub core
        sems = list(p.sems)
        if split == 2:
            cores_b = set_b_cores(geo)
            sb = osh.merged(cores_b)
            # set B: the streamers' CBs with their formats and pages (the weight ring cut to one chunk: set B streams none, its
            # compute only takes the ring's format), and the hub's PART_B
            same = lambda c, total=None: ttnn.CBDescriptor(total_size=int(total or c.total_size), core_ranges=sb, format_descriptors=list(c.format_descriptors))
            cbs += [same(c) for c in stream_cbs] + [same(p.f_cb, 10 * p.f_tile), same(p.act_cb)]
            if heads8:
                cbs += heads_cbs(sb)
            cbs.append(fp.cb_descriptor(PB_CB, ttnn.float32, 4096, 2 * CORES, p.hub))
            full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(geo.grid[0] - 1, geo.grid[1] - 1))])
            sems.append(fp.semaphore_descriptor(DONE_B_SEM, full))
        aggs = agg_cores(geo)[:rows] if agg else []
        if agg:
            full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(geo.grid[0] - 1, geo.grid[1] - 1))])
            sems.append(fp.semaphore_descriptor(agg_sem, full))
        hub_config = builder.compute_config(ttnn.MathFidelity.HiFi4, fp32_dest=True, full_sync=True, unpack_fp32=[qstep.H_VF])
        sets = {"qr_rows": rows, "qr_set": 0, "qr_split": split}
        named_s = {"ncrisc": {"qr_k_cb": ids["K"], "qr_in_cb": ids["IN"], "f_cb": ids["F"], "f_ring": p.ring, **sets},
                   "brisc": {"qr_out_cb": ids["OUT"], "qr_done_sem0": 0, "qr_done_sem1": 1, "qr_batch": batch, "qr_agg": int(agg), "qr_agg_sem": agg_sem,
                             "qr_union": int(union), **sets},
                   "trisc": {**{f"qr_{k.lower()}_cb": ids[k] for k in ("K", "QI", "OUT", "IN", "T", "Q", "E", "ONES", "MASK", "ACT")}, "f_cb": ids["F"],
                             **sets}}
        named_b = {risc: {**named, "qr_set": 1} for risc, named in named_s.items()}
        named_b["brisc"]["qr_done_sem1"] = DONE_B_SEM
        named_b["brisc"]["qr_agg"] = 0  # set B sends no counts and no lists
        defines_s = p.front
        if rt8:  # the streamers alone (set B runs no projections)
            named_s["brisc"]["qr_out8_cb"] = ROW_TILE_IDS[1]
            named_s["trisc"].update(qr_act8_cb=ROW_TILE_IDS[0], qr_out8_cb=ROW_TILE_IDS[1])
            defines_s = list(p.front) + [("QR_ROW_TILE", "1")]
        defines_b = p.front
        if heads8:  # both sets
            for named in (named_s, named_b):
                named["ncrisc"]["qr_hu_cb"] = HEADS_IDS[0]
                named["brisc"]["qr_ao8_cb"] = HEADS_IDS[2]
                named["trisc"].update(qr_hu_cb=HEADS_IDS[0], qr_e8_cb=HEADS_IDS[1], qr_ao8_cb=HEADS_IDS[2])
            defines_s = list(defines_s) + [("QR_HEADS", "1")]
            defines_b = list(p.front) + [("QR_HEADS", "1")]
        if cuts & STREAM_CUTS:  # the streamers alone (set B runs no rounds and no emit)
            named_s["brisc"]["qr_scuts"] = cuts & STREAM_CUTS
            defines_s = list(defines_s) + [("QR_SCUTS", "1")]
        hub_cuts = cuts & HUB_CUTS
        hub_dm = {"qr_rows": rows, "qr_sem0": 0, "qr_split": split, "qr_deep": int(deep), "qr_agg": int(agg), "qr_xg": int(xg), "qr_union": int(union),
                  "qr_agg_sem": agg_sem, "qr_handoff_sem": HANDOFF_SEM if handoff is None else handoff.sem, "qr_cuts": hub_cuts}
        named_h = {"ncrisc": dict(hub_dm), "brisc": dict(hub_dm),
                   "trisc": {"qr_rows": rows, "qr_split": split, "qr_deep": int(deep), "qr_union": int(union), "qr_cuts": hub_cuts}}
        if handoff is not None and handoff.receivers:
            # the probe's stand-ins for the route hubs: each waits on its handoff semaphore and writes its receipt
            cores_r = list(handoff.receivers)[:rows]
            sems.append(fp.semaphore_descriptor(handoff.sem, osh.merged(cores_r)))
        hands = [rows, handoff.attn, handoff.stage] if handoff is not None else [0, 0, 0]
        hubs = [v for xy in (handoff.hubs[:rows] if handoff is not None else []) for v in xy]
        tail = [self.raw_tensor().buffer_address() if union else 0, *hands, *hubs, *[0] * (2 * R_MAX - len(hubs)),
                len(zero_words), *zero_words, *[0] * (ZERO_MAX - len(zero_words))]
        out_program = ttnn.MeshProgramDescriptor()
        for rank, rk in enumerate(p.ranks):
            word = qstep.ROWS_DERIVED | rank
            r_rt, w_rt, c_rt = [], [], []
            for j, scorer in enumerate(geo.streamers):
                c = ttnn.CoreCoord(*scorer)
                units = strip["plan"][j]
                proj, outs = [u for u in units if u[0] == -1], [u for u in units if u[0] != -1]
                off, total = strip["info"][j]
                places = [v for _, _, (n,), _ in proj for v in rows_places(n, q, union)]
                w_rt.append((c, [sreg, *geo.ctrl_noc, hub, j, word, len(outs), *[o for _, _, offs, _ in outs for _, o in offs], len(proj), *places,
                                 *[v for a in aggs for v in geo.noc[a]]]))
                r_rt.append((c, [j // fl.R, keys.buffer_address(), cache.buffer_address(), sreg, j, step.zeros.buffer_address(), word,
                                 strip["tensor"].buffer_address() + off * strip["tile"], total, sum(u.tiles for _, u, _, _ in proj)]))
                c_rt.append((c, [word | (j << 8), sreg, len(outs), *[u.act_start | (u.kt << 16) for _, u, _, _ in outs], len(proj),
                                 *[u.act_start | (u.kt << 16) for _, u, _, _ in proj]]))
            n_rects = rk.hub_rt[9]
            rects = rk.hub_rt[10 : 10 + 6 * n_rects]
            dm = [rank, hub, sreg, *step.sem_addrs, fl.S, qcore.K, n_rects, *rects,
                  step.position_tensor.buffer_address(), cache.buffer_address(), keys.buffer_address(), step.cos.buffer_address(), step.sin.buffer_address(),
                  step.wstore.buffer_address(), q % fl.BANKS, (q // fl.BANKS) * 4096, block.buffer_address(), 0 if out is None else out.buffer_address(), q, *tail]
            trisc_ct, _ = s3._kernel_args(rk.hub_compute, p.hub_core)
            positional = {"ncrisc": list(p.hub_dm_ct), "brisc": list(p.hub_dm_ct), "trisc": trisc_ct}
            streamer = list(builder.unified_kernel(ROWS_STREAMER, p.st, {"ncrisc": r_rt, "brisc": w_rt, "trisc": c_rt}, named_s, None,
                                                   builder.compute_config(**STREAM_CONFIG), defines_s))
            if split == 2:
                # set B: core j reads its blocks' cache rows and zeros as core j does, and writes into PART_B
                rt_b = {"ncrisc": [(ttnn.CoreCoord(*c), [j // fl.R, 0, cache.buffer_address(), sreg, j, step.zeros.buffer_address(), 0, 0, 0, 0])
                                   for j, c in enumerate(cores_b)],
                        "brisc": [(ttnn.CoreCoord(*c), [sreg, *geo.ctrl_noc, hub, j]) for j, c in enumerate(cores_b)],
                        "trisc": [(ttnn.CoreCoord(*c), [0, sreg]) for c in cores_b]}
                streamer += list(builder.unified_kernel(ROWS_STREAMER, sb, rt_b, named_b, None, builder.compute_config(**STREAM_CONFIG), defines_b))
            if agg:
                # row r's aggregator: the row's counts each round and its list, from every streamer, summed and merged for the hub
                streamer.append(fp.writer_kernel(str(AGG), osh.merged(aggs), [],
                                                 [(ttnn.CoreCoord(*c), [sreg, *geo.ctrl_noc, hub, rank, r, CORES, int(union), agg_sem])
                                                  for r, c in enumerate(aggs)], [("QR_AGG_ATOMIC", "1")] if cuts & CUT_ATOMIC else ()))
            if handoff is not None and handoff.receivers:
                streamer.append(self.receiver_kernel(cores_r, handoff.receipt, handoff.sem, handoff.attn, handoff.stage))

            def hub_kernels(fwd, bwd):
                rt = {"ncrisc": [(p.hub_core, dm + list(bwd))], "brisc": [(p.hub_core, dm + list(fwd))], "trisc": [(p.hub_core, [hub, fl.S, position % 4])]}
                return builder.unified_kernel(ROWS_HUB, p.hub, rt, named_h, positional, hub_config, defines)

            out_program[ttnn.MeshCoordinateRange(rk.coordinate, rk.coordinate)] = self._with_fabric(p, rank, rk, streamer, hub_kernels, cbs, sems)
        return out_program

    def one_program(self, q: int, position: int, cache, keys, block) -> ttnn.MeshProgramDescriptor:
        """The one-row launch at ``position`` as the rows' reference: QsaStep.pieces with the position on the device, the QsaStreamer
        block on the streamers and the QsaHub block on the hub (stage3_hubs.qsa_hub).  Its output is ``step.out``."""

        step = self.step
        p = step.pieces(q, position, cache, keys, block)
        h = s3.qsa_hub(p)
        ids = p.ids
        cbs = p.stream_cbs + [p.f_cb, p.act_cb] + p.hub_cbs
        named_s = {"ncrisc": {"qsa_k_cb": ids["K"], "qsa_in_cb": ids["IN"], "f_cb": ids["F"], "f_ring": p.ring},
                   "brisc": {"qsa_out_cb": ids["OUT"], "qsa_done_sem0": 0, "qsa_done_sem1": 1},
                   "trisc": {**{f"qsa_{k.lower()}_cb": ids[k] for k in ("K", "QI", "OUT", "IN", "T", "Q", "E", "ONES", "MASK", "ACT")}, "f_cb": ids["F"]}}
        out_program = ttnn.MeshProgramDescriptor()
        for rank, rk in enumerate(p.ranks):
            streamer = builder.unified_kernel(ONE_STREAMER, p.st, {"ncrisc": rk.reader, "brisc": rk.writer, "trisc": rk.compute}, named_s, None,
                                              builder.compute_config(**STREAM_CONFIG), p.front)
            out_program[ttnn.MeshCoordinateRange(rk.coordinate, rk.coordinate)] = self._with_fabric(
                p, rank, rk, streamer, lambda fwd, bwd, rank=rank: s3.qsa_kernels(p, h, rank, fwd, bwd), cbs)
        return out_program

    @staticmethod
    def _with_fabric(p, rank, rk, streamer, hub_kernels, cbs, sems=None) -> ttnn.ProgramDescriptor:
        seed = fp.program_descriptor(list(streamer) + list(hub_kernels([], [])), cbs=cbs, semaphores=p.sems if sems is None else sems)
        bwd = ttnn.setup_fabric_connection(rk.node, p.lines.nodes[rank - 1], 0, seed, p.hub_core) if rank > 0 else []
        fwd = ttnn.setup_fabric_connection(rk.node, p.lines.nodes[rank + 1], 0, seed, p.hub_core) if rank + 1 < fl.RING else []
        return ttnn.ProgramDescriptor(kernels=list(streamer) + list(hub_kernels(fwd, bwd)), semaphores=list(seed.semaphores), cbs=list(cbs))

    def commit_program(self, q: int, position: int | None, n: int | None, *, union: bool = False) -> ttnn.MeshProgramDescriptor:
        """The commit of the first ``n`` rows of the launch at ``position`` into QSA layer ``q``'s ring (the hub core's BRISC).  A
        position of None is read from the position scalar on the device, an n of None from ``n_tensor`` (``write_n``); ``union``:
        the raw keys from the RAW tensor, the rings at the rows program's offset."""

        if n is not None and not 1 <= n <= R_MAX:
            raise ValueError(f"commit {n} rows: 1 to {R_MAX}")
        if position is None and self.step.position_tensor is None:
            raise RuntimeError("no position scalar to read P from")
        scalars = [0 if position is None else position, 0 if n is None else n, self.step.position_tensor.buffer_address() if position is None else 0,
                   self.n_tensor().buffer_address() if n is None else 0, self.raw_tensor().buffer_address() if union else 0]
        core = ttnn.CoreCoord(*self.geo.ctrl)
        kernel = fp.writer_kernel(str(COMMIT), bench.crs([self.geo.ctrl]), [], [(core, [self.step.base, q, *scalars])])
        out_program = ttnn.MeshProgramDescriptor()
        for coordinate, _ in qstep.gr_fold.line(self.step.mesh).ranks():
            out_program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = fp.program_descriptor([kernel])
        return out_program

    def tensors(self, q: int, cache, keys, block, out, union: bool = False) -> list:
        step = self.step
        return [block, cache, keys, step.strips[step.layers[q]]["tensor"], step.cos, step.sin, step.wstore, step.zeros, step.position_tensor,
                *([] if out is None else [out]), *([self.raw_tensor()] if union else [])]

    def raw_tensor(self):
        """The RAW tensor (union): a page of RAW_PAGE bytes a QSA layer, page q in DRAM bank q mod 8, holding the layer's last launch's
        raw keys, RAW_ROW bytes a row, which the commit reads."""

        if self._raw is None:
            self._raw = ttnn.from_torch(torch.zeros((1, 1, N_LAYERS, RAW_PAGE // 4), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                        device=self.step.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.step.mesh))
        return self._raw

    def n_tensor(self):
        """The commit's n scalar (word 0 of a DRAM tensor, as the position scalar)."""

        if self._n is None:
            self._n = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.step.mesh,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.step.mesh))
        return self._n

    def write_n(self, n: int):
        host = ttnn.from_torch(torch.full((1, 1, 1, 1), n, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.step.mesh))
        ttnn.copy_host_to_device_tensor(host, self.n_tensor())

    @staticmethod
    def receiver_kernel(cores, receipt: int, sem: int, attn: int, stage: int = 0):
        """The probe's stand-in for route hub r on cores[r] (QsaRowsReceiver): the handoff's form from its addresses (0 one write
        at ``attn``, 1 split halves at ``attn`` and ``stage``), both the stand-in's own L1."""

        if not attn:
            raise ValueError("the stand-in's ATTN address: its own L1, never 0 (the firmware's mailboxes start there)")
        form = 0 if not stage else 1
        return fp.writer_kernel(str(RECEIVER), osh.merged(cores), [], [(ttnn.CoreCoord(*c), [receipt, sem, form, attn, stage]) for c in cores])

    # ---- the probe's views (chips only)
    def reset(self):
        """The hub's region and the streamers' regions (and set B's cores' and the aggregators') from a clean start: zeros, the scaler tile in every
        front window, the ones tile and every row's unit row.  The launch rewrites the streamers' constants, the scaler tiles and
        its pacing words itself each time, but not every zero of the hub's region (the gated rows' padding tiles, for one), so a
        launch at R rows after a one-row launch on the same cores still needs this first; the probe runs it before each launch.
        The one-row launch's reset (QsaStep.reset) is its own."""

        if bench.MOCK:
            return
        geo, base = self.geo, self.step.base
        ones = np.zeros((4, 16, 16), np.float32)
        ones[:, 0] = 1.0
        scaler = qstep.bf16_bytes(ones.reshape(-1)) + bytes(2048)
        unit = np.zeros(32, np.float32)
        unit[0] = 1.0
        for d in geo.device_ids:
            qstep.write(d, geo.ctrl_noc, base, bytes(H["REGION"]))
            for r in range(R_MAX):
                for union in (False, True):
                    qstep.write(d, geo.ctrl_noc, base + window(r, union) + qstep.QH["ONES"], scaler)
            for address in self.step.sem_addrs:
                qstep.write(d, geo.ctrl_noc, address, bytes(4))
            for core in list(geo.streamers) + set_b_cores(geo) + agg_cores(geo):
                for sreg in (base, base + U["SPAN"]):  # S at the region's base, and at the span's (union)
                    qstep.write(d, geo.noc[core], sreg, bytes(S["REGION"]))
                    qstep.write(d, geo.noc[core], sreg + S["ONES"], qstep.bf16_bytes(np.ones(1024, np.float32)))
                    for r in range(R_MAX):
                        qstep.write(d, geo.noc[core], sreg + S["Q"] + r * S["Q_ROW"] + 48 * 64, qstep.bf16_bytes(unit))

    def ring_at(self, q: int, rows_layout: bool, union: bool = False) -> int:
        """Layer q's ring: the rows layout's, or the one-row launch's (where the rows program's sit too)."""

        return self.step.base + (U["RING"] if union else H["RING"] if rows_layout else qstep.QH["RING"]) + q * 4096

    def write_ring(self, q: int, rings: list[bytes], rows_layout: bool, union: bool = False):
        """A ring tile a chip (4,096 bytes) into layer q's ring (ring_at)."""

        for d, ring in zip(self.geo.device_ids, rings):
            qstep.write(d, self.geo.ctrl_noc, self.ring_at(q, rows_layout, union), ring)

    def ring(self, q: int, rows_layout: bool, union: bool = False) -> list[bytes]:
        return [qstep.read(d, self.geo.ctrl_noc, self.ring_at(q, rows_layout, union), 4096) for d in self.geo.device_ids]

    def raw(self, q: int, rows: int, union: bool = False) -> list[bytes]:
        """Layer q's raw keys of the last launch a chip: the region's RAW slots, or (union) the RAW tensor's page q."""

        if union:
            return [ttnn.to_torch(t).numpy().astype(np.uint32).reshape(N_LAYERS, -1)[q].tobytes()[: rows * RAW_ROW]
                    for t in ttnn.get_device_tensors(self.raw_tensor())]
        at = self.step.base + H["RAW"] + q * R_MAX * RAW_ROW
        return [qstep.read(d, self.geo.ctrl_noc, at, rows * RAW_ROW) for d in self.geo.device_ids]

    def lists(self, rows: int) -> list[np.ndarray]:
        """After a launch at R rows: each row's kept blocks, sorted (chip 0's first streamer's copy of the four lists)."""

        d, core = self.geo.device_ids[0], self.geo.streamers[0]
        raw = np.frombuffer(qstep.read(d, self.geo.noc[core], self.sreg + S["LISTS"], RANKS * R_MAX * LIST), np.uint16).reshape(RANKS, R_MAX, LIST // 2)
        return [np.sort(np.concatenate([raw[c, r, 1 : 1 + int(raw[c, r, 0])].astype(np.int64) for c in range(RANKS)])) for r in range(rows)]

    def selection(self, rows: int) -> list[list[dict]]:
        """After a launch at R rows, each chip's selection parameters a row (the hub's H_PARAM): "key" (the K-th largest key's 16
        bits, 0 for a row that keeps every block), "quotas" (a u16 a core: the blocks equal to the key it keeps), "rounds" (after
        each round: [prefix, need]; zeros for a row that keeps every block or when the rounds were passed over)."""

        out = []
        for d in self.geo.device_ids:
            raw = qstep.read(d, self.geo.ctrl_noc, self.step.base + H["PARAM"], rows * PARAM_ROW)
            chip = []
            for r in range(rows):
                row = raw[r * PARAM_ROW : (r + 1) * PARAM_ROW]
                words = np.frombuffer(row, np.uint32)
                rounds = words[PARAM_ROUNDS // 4 : PARAM_ROUNDS // 4 + ROUNDS]
                chip.append({"key": int(words[0]), "quotas": np.frombuffer(row[16 : 16 + 2 * CORES], np.uint16).astype(int).tolist(),
                             "rounds": [[int(v) & 0xFFFF, int(v) >> 16] for v in rounds]})
            out.append(chip)
        return out

    def agg_counts(self, r: int) -> np.ndarray:
        """After a launch with agg: [chips, rounds, cores, 16] the counts row r's aggregator took from each core each round."""

        core = agg_cores(self.geo)[r]
        return np.stack([np.frombuffer(qstep.read(d, self.geo.noc[core], self.sreg + A["HIST"], ROUNDS * CORES * 32), np.uint16).reshape(ROUNDS, CORES, 16)
                         for d in self.geo.device_ids])

    def window_bytes(self, r: int | None, union: bool = False) -> list[bytes]:
        """A chip's front window as the hub holds it: row r's of the launch at R rows, or (r None) the one-row launch's slots ..
        cos | sin rows (the same layout, at qstep.QH["SLOT"])."""

        at = self.step.base + (qstep.QH["SLOT"] if r is None else (U if union else H)["WIN0"] + r * H["WIN"])
        return [qstep.read(d, self.geo.ctrl_noc, at, H["WIN"]) for d in self.geo.device_ids]

    def flags(self, rows: int, split: int = 1) -> np.ndarray:
        """After a launch at R rows: [chips, cores, rows] the readers' attention flags (groups | partial << 8 | 0x80000000); with
        the split, the odd rows' from set B's core j."""

        def read(cores):
            return np.stack([np.stack([np.frombuffer(qstep.read(d, self.geo.noc[core], self.sreg + S["FLAG"], 4 * rows), np.uint32)
                                       for core in cores]) for d in self.geo.device_ids])

        flags = read(self.geo.streamers)
        if split == 2:
            flags[:, :, 1::2] = read(set_b_cores(self.geo))[:, :, 1::2]
        return flags

    def stamps(self) -> list[np.ndarray]:
        """The hub's stamps a chip (wall-clock cycles, the low words; STAMP names the slots; 0: a phase not run), as the launch at
        R rows leaves them."""

        return [np.frombuffer(qstep.read(d, self.geo.ctrl_noc, self.step.base + qstep.QH["STAMP"], 4 * STAMP["WORDS"]), np.uint32).copy()
                for d in self.geo.device_ids]

    def front_trace(self) -> list[np.ndarray]:
        """CUT_FTRACE's stamps a chip: row r's front on the hub's compute from word 2 r to word 2 r + 1 (with CUT_PHASED its first
        half), the BRISC's preparation at C_PREP (its reads in) and C_PREP + 1 (the tables converted and the scaler tiles written);
        with CUT_PHASED, C_SECOND and + 1 the second halves' start and end on the compute, + 2 the BRISC's last second half sent,
        + 3 how many it had sent before the lists (a count, not a time); 0: not run."""

        return [np.frombuffer(qstep.read(d, self.geo.ctrl_noc, self.step.base + H_CTRACE, 4 * C_WORDS), np.uint32).copy()
                for d in self.geo.device_ids]

    def thread_trace(self) -> list[np.ndarray]:
        """CUT_TTRACE's words a chip: the last point of the fronts the hub's unpacker, math thread and packer passed (``where``)."""

        return [np.frombuffer(qstep.read(d, self.geo.ctrl_noc, self.step.base + H_TTRACE, 4 * C_THREADS), np.uint32)[:3].copy()
                for d in self.geo.device_ids]

    def trace(self, cores) -> np.ndarray:
        """[chips, cores, TRACE["WORDS"]] these cores' stamps (TRACE names the slots; 0: a phase the core did not run)."""

        return np.stack([np.stack([np.frombuffer(qstep.read(d, self.geo.noc[core], self.sreg + S["TRACE"], 4 * TRACE["WORDS"]), np.uint32)
                                   for core in cores]) for d in self.geo.device_ids])


def describe_layout() -> types.SimpleNamespace:
    """The layout's sizes for the report: the hub's region, the streamers', and the parts aliased in PART."""

    return types.SimpleNamespace(hub_region=H["REGION"], stream_region=S["REGION"], part=CORES * 8192, before_attention=H["PRE_END"] - H["PART"],
                                 after_attention=H["OUT"] + R_MAX * 4096 - H["PART"], windows=R_MAX * H["WIN"], raw=N_LAYERS * R_MAX * RAW_ROW,
                                 union_low=U["LOW_END"], union_span=U["SPAN"], union_rings=U["RING"], union_end=U["RING"] + N_LAYERS * 4096)
