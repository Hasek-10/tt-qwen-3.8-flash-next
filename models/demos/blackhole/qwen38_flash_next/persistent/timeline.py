# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A launch's phase timeline: ``full.py --time-phases`` (with ``--time``).

After a layer is timed alone (``full.traced_layer``: one layer's launch as a trace, 200 launches back to back), every stamp
word the launch's kernels wrote in its last launch is read from L1 and printed chip by chip, in microseconds from the
launch's start on that chip, each word under the name of the phase it marks:

  * the route hub's (``b1/unified_kernels/route_hub.hpp``): a step's marks in words 0 up (``mark()``, in the step's order),
    word 31 its own start, 29 the heads' reads done (a GDN launch: the weights may stream), 30 the handoffs in;
  * the QSA hub's, in a QSA layer's launch (``qsa_hub.hpp``, QH_STAMP): 16 marks, the front to the attention output;
  * the QSA streamers' (``qsa_streamer.hpp``, QC_STAMP): four words a core, as the median and the latest over a chip's cores;
  * with ``--edge-stamps`` (a diagnostic build, PD_EDGE_STAMPS): each hub kernel's own entry, last step and exit.

The GDN head cores and the route's streamers write no stamps in the build that serves (GDN_HR_STAMPS and RS_STAMPS are the
rows probes'): the hub's words 29 to 31 bracket the heads, and each "gathered" mark ends a streamer phase.

A chip has one wall clock, so every word of a chip is on one axis.  The launch's start on a chip is the earliest of its
kernels' first stamps (the route hub's word 31 or, with ``--edge-stamps``, its entry; in a QSA launch the QSA hub's too).
A layer timed alone has the phases it has in the step; what differs is what lies between two launches (``PERIOD``).

``--time-phases auto`` takes one launch of each kind (``pick``): a GDN layer before a GDN layer, a GDN layer before a QSA
layer, and a QSA layer.  Nothing here imports ttnn when the module is imported; ``collect`` reads the device."""

from __future__ import annotations

import statistics

STALE_US = 5000.0  # a word further than this from the launch's start was left by another launch
WRAP = 1 << 32

# ---- the words' names, from the kernels
ROUTE_STEP = ("step start: every input in L1", "u out: the gated-residual read on the streamers", "GR down gathered", "X12 exchanged",
              "low rank out", "z gathered", "block input out", "router partials gathered", "X3 exchanged", "logits summed",
              "expert ids out", "gate|up gathered", "h' out", "y gathered", "X4 exchanged", "residual written")
ROUTE_STEP_GDN_1 = "u out: gated values exchanged, output projection gathered, the gated-residual read"
ROUTE_TAIL = ("tail: X12 exchanged", "tail: projection written", "tail: block input out")
ROUTE_WAITS = {31: "hub start", 29: "heads' reads done: the weights may stream", 30: "handoffs in: the attention output is written"}
ROUTE_EDGE = {27: "BRISC entry, before the fabric connection opens", 24: "NCRISC entry", 23: "BRISC: every step done, before the connection closes",
              22: "NCRISC: every exchange sent", 26: "BRISC exit", 25: "NCRISC exit"}
QSA_HUB = ("start: the layer input handed over", "projection rows in", "norms, rotations, index queries exchanged, cache row appended",
           "scores in", "round 1", "round 2", "round 3", "round 4", "kept lists in", "lists exchanged", "lists out: attention GO",
           "partial sums in", "gated out", "gated exchanged: output projection GO", "output projection rows in",
           "attention output out: the handoff")
QSA_EDGE = {20: "BRISC entry, before the fabric connection opens", 22: "NCRISC entry", 18: "BRISC: every step done, before the connection closes",
            19: "NCRISC: every exchange sent", 21: "BRISC exit", 23: "NCRISC exit"}
QSA_STREAMER = ("scores written", "kept list sent", "partial sums sent", "output projection rows sent")
ROUTE_WORDS, QSA_WORDS = 32, 27
KINDS = ("GDN launch before a GDN layer", "GDN launch before a QSA layer", "QSA launch")


def route_names(gdn: bool, tail: bool, proj: bool, edge: bool = False) -> dict[int, str]:
    """Word -> phase for a one-step launch's route hub: ``gdn`` (the launch starts with its output projection: F_OUT),
    ``tail`` (the next layer's attention GR read: F_TAIL), ``proj`` (the tail also runs a projection: the next GDN layer's,
    or with --qsa-tail-proj the next QSA layer's)."""

    names = dict(enumerate(ROUTE_STEP))
    if gdn:
        names[1] = ROUTE_STEP_GDN_1
    at = len(ROUTE_STEP)
    if tail:
        for name in (ROUTE_TAIL if proj else (ROUTE_TAIL[0], ROUTE_TAIL[2])):
            names[at] = name
            at += 1
    names.update(ROUTE_WAITS if gdn else {k: v for k, v in ROUTE_WAITS.items() if k != 29})
    if edge:
        names.update(ROUTE_EDGE)
    return names


def qsa_names(edge: bool = False) -> dict[int, str]:
    return {**dict(enumerate(QSA_HUB)), **(QSA_EDGE if edge else {})}


def pick(types: list[str]) -> dict[str, int]:
    """One layer of each launch kind from the layers' types ("qsa" for a QSA layer, anything else a GDN layer): the first of
    each kind from layer 4 on (after the PLE's layers and the first QSA layer; in today's model layers 4, 6 and 7), else from
    layer 2 on, and before the last layer (those launches run a tail read and follow one): kind -> layer."""

    qsa = [t == "qsa" for t in types]
    out = {}
    for i in [*range(4, len(types) - 1), *range(2, min(4, len(types) - 1))]:
        kind = KINDS[2] if qsa[i] else KINDS[1] if qsa[i + 1] else KINDS[0]
        if kind == KINDS[2] and qsa[i + 1]:
            continue  # a QSA layer before a QSA layer: its launch has no projection in its tail
        out.setdefault(kind, i)
    missing = [k for k in KINDS if k not in out]
    if missing:
        raise ValueError(f"no layer for: {', '.join(missing)}")
    return out


def kind_of(types: list[str], layer: int) -> str:
    qsa = [t == "qsa" for t in types]
    if qsa[layer]:
        return KINDS[2]
    return KINDS[1] if layer + 1 < len(types) and qsa[layer + 1] else KINDS[0]


# ---- the arithmetic
def signed(word: int, origin: int) -> int:
    """``word - origin`` on the wall clock's 32-bit low word, as the nearer of the two ways round."""

    return ((int(word) - int(origin) + (WRAP >> 1)) % WRAP) - (WRAP >> 1)


def start_of(chip: dict, edge: bool = False) -> int | None:
    """A chip's launch start: the earliest first stamp of its kernels (``chip``: {"mhz", "route": [words], "qsa": [words] or
    None}): the route hub's word 31, a QSA launch's QSA hub's word 0, and with ``edge`` the kernels' entries.  A word further
    than STALE_US from the route hub's start is another launch's."""

    route, qsa = chip["route"], chip.get("qsa")
    ref = route[31] or route[0]
    if not ref:
        return None
    firsts = [route[k] for k in ((31, 27, 24) if edge else (31,)) if route[k]]
    if qsa:
        firsts += [qsa[k] for k in ((0, 20, 22) if edge else (0,)) if qsa[k]]
    near = [w for w in firsts if abs(signed(w, ref)) / chip["mhz"] <= STALE_US]
    return min(near, key=lambda w: signed(w, ref)) if near else ref


def microseconds(word: int, origin: int | None, mhz: float) -> float | None:
    """A stamp in us from ``origin``; None for a zero word, no origin, or a word left by another launch."""

    if not word or origin is None:
        return None
    us = signed(word, origin) / mhz
    return round(us, 2) if -1.0 <= us <= STALE_US else None


def rows(record: dict) -> list[dict]:
    """The table's rows for one launch, in chip 0's order of time: {"source", "word", "name", "us": [a value a chip]}.
    ``record``: {"gdn", "tail", "proj", "edge", "chips": [{"mhz", "route", "qsa", "streamers"}]} (``collect``'s)."""

    chips = record["chips"]
    origins = [start_of(c, record.get("edge", False)) for c in chips]
    out = []

    def add(source, word, name, values):
        if any(v is not None for v in values):
            out.append({"source": source, "word": word, "name": name, "us": values})

    for word, name in sorted(route_names(record["gdn"], record["tail"], record["proj"], record.get("edge", False)).items()):
        add("route hub", word, name, [microseconds(c["route"][word], o, c["mhz"]) for c, o in zip(chips, origins)])
    if all(c.get("qsa") for c in chips):
        for word, name in sorted(qsa_names(record.get("edge", False)).items()):
            add("QSA hub", word, name, [microseconds(c["qsa"][word], o, c["mhz"]) for c, o in zip(chips, origins)])
        for word, name in enumerate(QSA_STREAMER):
            for what, fold in (("median", statistics.median), ("latest", max)):
                values = []
                for c, o in zip(chips, origins):
                    us = [u for u in (microseconds(s[word], o, c["mhz"]) for s in c.get("streamers") or []) if u is not None]
                    values.append(round(fold(us), 2) if us else None)
                add(f"QSA streamers, {what}", word, name, values)
    first = lambda r: next((v for v in r["us"] if v is not None), 0.0)
    return sorted(out, key=lambda r: (first(r), r["source"], r["word"]))


def table(record: dict) -> str:
    """The launch's table as text: a line a stamp word, us from the launch's start on each chip, and the step chip 0 took to
    reach the word from the one before it."""

    rs = rows(record)
    chips = len(record["chips"])
    cell = lambda v: f"{v:9.1f}" if v is not None else "        -"
    name_w = max([len(r["name"]) for r in rs] + [10])
    src_w = max([len(r["source"]) for r in rs] + [6])
    head = (f"== timeline: {record['kind']}, layer {record['layer']} alone, {record['us_per_launch']:.1f} us a launch "
            f"(us from the launch's start on each chip; + is chip 0's step from the row above)")
    lines = [head, f"   | {'source':<{src_w}} word  {'phase':<{name_w}} " + " ".join(f"   chip {c}" for c in range(chips)) + "        +"]
    before = None
    for r in rs:
        v0 = r["us"][0]
        step = f"{v0 - before:9.1f}" if v0 is not None and before is not None else "        -"
        lines.append(f"   | {r['source']:<{src_w}} {r['word']:>4}  {r['name']:<{name_w}} " + " ".join(cell(v) for v in r["us"]) + step)
        before = v0 if v0 is not None else before
    summary = totals(record)
    if summary:
        lines.append("   | " + "; ".join(f"{k} {v:.1f} us" for k, v in summary.items()))
    return "\n".join(lines)


def totals(record: dict) -> dict:
    """Chip 0's sums: the launch's start to the route hub's last mark, and what of the launch's period lies outside that
    (PERIOD: the dispatch between two launches, the kernels' start and end); with --edge-stamps the hub kernel's own
    residency (BRISC entry to exit) and its two ends."""

    chip = record["chips"][0]
    origin = start_of(chip, record.get("edge", False))
    us = lambda word, words=None: microseconds((chip["route"] if words is None else words)[word], origin, chip["mhz"])
    marks = [us(w) for w in range(16 + (int(record["tail"]) * (3 if record["proj"] else 2)))]
    marks = [m for m in marks if m is not None]
    out = {}
    if marks:
        out["start to the route hub's last mark"] = max(marks)
        out["the rest of the launch's period"] = record["us_per_launch"] - max(marks)
    if record.get("edge") and us(27) is not None and us(26) is not None:
        out["route hub BRISC entry to exit"] = us(26) - us(27)
        if us(23) is not None:
            out["its close and last barrier"] = us(26) - us(23)
        if us(31) is not None:
            out["its open"] = us(31) - us(27)
    return out


# ---- the device
def collect(one, step, layer: int, kind: str, us_per_launch: float, edge: bool = False) -> dict:
    """Every stamp word of the last launch (the device is synchronised first): each chip's route hub words, and for a QSA
    launch its QSA hub's words and its QSA streamers' four.  ``one``: the OneShot; ``step``: the QsaStep (None without)."""

    import struct

    import numpy as np
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    ttnn.synchronize_device(one.mesh)
    has_tail, proj, pre = one.t[layer]["kind"]
    record = {"kind": kind, "layer": layer, "us_per_launch": float(us_per_launch), "gdn": bool(pre), "tail": bool(one.t[layer]["tail"]),
              "proj": bool(proj), "edge": bool(edge), "chips": []}
    qsa = kind == KINDS[2] and step is not None
    for d in one.geo.device_ids:
        chip = {"mhz": float(bench.wall_clock_mhz(d, *one.geo.ctrl_noc)),
                "route": [int(v) for v in one.peek(d, osh.HUB["STAMP_OFF"], 4 * ROUTE_WORDS, np.uint32)], "qsa": None, "streamers": None}
        if qsa:
            from models.demos.blackhole.qwen38_flash_next.persistent import qstep

            geo = step.geo
            chip["qsa"] = list(struct.unpack(f"<{QSA_WORDS}I", qstep.read(d, geo.ctrl_noc, step.base + qstep.QH["STAMP"], 4 * QSA_WORDS)))
            chip["streamers"] = [list(struct.unpack("<4I", qstep.read(d, geo.noc[core], step.base + qstep.QC["STAMP"], 16))) for core in geo.streamers]
        record["chips"].append(chip)
    return record
