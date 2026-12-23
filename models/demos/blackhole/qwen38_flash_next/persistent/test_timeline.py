# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""timeline.py off the chips: the words' names against the kernels' own marks, the picks, the arithmetic and the table."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import timeline as tl

HERE = Path(__file__).resolve().parent
BLOCKS = HERE / "b1/unified_kernels"
MHZ = 1350.0
T0 = tl.WRAP - 50_000  # near the 32-bit wrap: a launch's stamps cross it


def words(us: dict, n: int, t0: int = T0) -> list[int]:
    """Stamp words from {word: us after t0} (the clock's low 32 bits; a word not named stays 0)."""

    out = [0] * n
    for word, value in us.items():
        out[word] = (t0 + round(value * MHZ)) % tl.WRAP or 1
    return out


# prof77's layer 4 (a GDN launch before a GDN layer), chip 0, us from the step's start; the hub started 23.5 us before it
GDN_STEP = [0.0, 10.8, 13.3, 15.4, 17.6, 20.0, 21.2, 22.8, 26.2, 27.6, 31.5, 42.6, 45.6, 49.7, 52.6, 53.6, 60.9, 78.0, 78.0]


def gdn_chip(shift: float = 0.0, edge: bool = False) -> dict:
    us = {w: 23.5 + v + shift for w, v in enumerate(GDN_STEP)}
    us.update({31: 0.0, 29: 8.4, 30: 23.4})
    if edge:
        us.update({27: -2.0, 24: -1.5, 23: 102.0, 22: 60.0, 26: 104.5, 25: 104.0})
    return {"mhz": MHZ, "route": words(us, tl.ROUTE_WORDS), "qsa": None, "streamers": None}


def record(chips, **kw) -> dict:
    return {"kind": tl.KINDS[0], "layer": 4, "us_per_launch": 144.2, "gdn": True, "tail": True, "proj": True, "edge": False, "chips": chips, **kw}


def test_the_route_hubs_words_are_named_in_the_order_of_its_marks():
    """route_hub.hpp's ``mark();  // name`` sites, in the step's order, are the words timeline.py names: the names follow the
    kernel's source, a word each (the mark of a second pair's block input is PAIRS > 1's, which no build here has)."""

    text = (BLOCKS / "route_hub.hpp").read_text()
    body = text[text.index("mark();  // start"):]
    marks = re.findall(r"^\s*mark\(\);  // (.+)$", body, re.M)
    assert marks == ["start", "u out", "GRD gathered", "X12", "low rank out", "z gathered", "attention block_in out", "block_in out",
                     "router partials gathered", "X3", "logits summed", "ids out", "gate|up gathered", "h' out", "y gathered", "X4",
                     "residual written", "tail X12", "projection written", "tail block_in out"]
    one_pair = [m for m in marks if m != "attention block_in out"]
    assert len(one_pair) == len(tl.ROUTE_STEP) + len(tl.ROUTE_TAIL) == 19
    names = tl.route_names(True, True, True)
    for word, (mark, key) in enumerate(zip(one_pair, ("start", "u out", "GR down", "X12", "low rank", "z gathered", "block input", "router partials", "X3",
                                                      "logits", "ids", "gate|up", "h'", "y gathered", "X4", "residual written", "tail: X12",
                                                      "tail: projection written", "tail: block input"))):
        assert key in names[word], (word, mark, names[word])
    # the words before the steps, as the kernel writes them
    for word, what in ((31, "wait_stamp[31]"), (29, "wait_stamp[29]"), (30, "wait_stamp[30]")):
        assert what in text and word in names
    assert 29 not in tl.route_names(False, True, True)  # a QSA layer's launch has no reads hold
    assert max(k for k in tl.route_names(False, True, False) if k < 20) == 17 and tl.route_names(False, True, False)[17] == tl.ROUTE_TAIL[2]
    assert max(k for k in tl.route_names(True, False, False) if k < 20) == 15


def test_the_edge_words_are_the_kernels_and_take_no_phases_word():
    """--edge-stamps' words in both hubs are the ones PD_EDGE_STAMPS writes, and none is a mark's or a wait's."""

    for name, area, table, taken in (("route_hub.hpp", "STAMP_OFF", tl.ROUTE_EDGE, set(range(19)) | {28, 29, 30, 31}),
                                     ("qsa_hub.hpp", "QH_STAMP", tl.QSA_EDGE, set(range(16)) | {24, 25, 26})):
        text = (BLOCKS / name).read_text()
        written = {int(w) for w in re.findall(rf"pd_store\(base \+ {area} \+ 4 \* (\d+), static_cast<uint32_t>\(pd_clock\(\)\)\);", text)}
        assert written == set(table) and not written & taken, name
        assert text.count("#ifdef PD_EDGE_STAMPS") == 3
    qsa = (BLOCKS / "qsa_hub.hpp").read_text()
    assert len(tl.QSA_HUB) == 16 and "stamp[24] = prefix;" in qsa and "stamp[26] = kept;" in qsa
    streamer = (BLOCKS / "qsa_streamer.hpp").read_text()
    assert [int(w) for w in re.findall(r"stamp\[(\d)\] = static_cast<uint32_t>\(pd_clock\(\)\);", streamer)] == [0, 1, 2, 3] and len(tl.QSA_STREAMER) == 4


def test_pick_takes_one_launch_of_each_kind():
    types = (["gdn", "gdn", "gdn", "qsa"] * 12)
    picked = tl.pick(types)
    assert picked == {tl.KINDS[0]: 4, tl.KINDS[1]: 6, tl.KINDS[2]: 7}  # prof77's layers
    assert tl.pick(["gdn", "gdn", "gdn", "qsa", "gdn", "gdn"]) == {tl.KINDS[1]: 2, tl.KINDS[2]: 3, tl.KINDS[0]: 4}
    assert [tl.kind_of(types, i) for i in (4, 6, 7, 47, 46)] == [tl.KINDS[0], tl.KINDS[1], tl.KINDS[2], tl.KINDS[2], tl.KINDS[1]]
    with pytest.raises(ValueError, match="QSA launch"):
        tl.pick(["gdn"] * 8)


def test_a_stamp_is_microseconds_from_the_launchs_start_across_the_clocks_wrap():
    chip = gdn_chip()
    assert max(chip["route"]) > 2**32 - 200_000 and min(v for v in chip["route"] if v) < 200_000  # the stamps cross the wrap
    origin = tl.start_of(chip)
    assert origin == chip["route"][31]
    assert tl.microseconds(chip["route"][0], origin, MHZ) == pytest.approx(23.5, abs=0.01)
    assert tl.microseconds(chip["route"][18], origin, MHZ) == pytest.approx(101.5, abs=0.01)
    assert tl.microseconds(0, origin, MHZ) is None and tl.microseconds(5, None, MHZ) is None
    stale = (origin + round(2e6 * MHZ)) % tl.WRAP  # two seconds on: another launch's
    assert tl.microseconds(stale, origin, MHZ) is None
    assert tl.signed(5, tl.WRAP - 5) == 10 and tl.signed(tl.WRAP - 5, 5) == -10


def test_the_table_has_every_word_by_name_in_time_order():
    rec = record([gdn_chip(), gdn_chip(-0.4), gdn_chip(-1.5), gdn_chip(-1.1)])
    rows = tl.rows(rec)
    assert [r["word"] for r in rows] == [31, 29, 30, *range(19)]
    assert all(r["source"] == "route hub" for r in rows) and rows[0]["us"] == [0.0, 0.0, 0.0, 0.0]
    by = {r["word"]: r for r in rows}
    assert by[29]["name"].startswith("heads' reads done") and by[29]["us"][0] == pytest.approx(8.4, abs=0.01)
    assert by[16]["us"] == pytest.approx([84.4, 84.0, 82.9, 83.3], abs=0.01)
    assert tl.totals(rec) == pytest.approx({"start to the route hub's last mark": 101.5, "the rest of the launch's period": 42.7}, abs=0.02)
    text = tl.table(rec)
    assert text.startswith(f"== timeline: {tl.KINDS[0]}, layer 4 alone, 144.2 us a launch")
    lines = text.split("\n")
    assert len(lines) == 2 + 22 + 1 and all(line.startswith("   | ") for line in lines[1:])
    x4 = next(line for line in lines if "X4 exchanged" in line)
    assert x4.split()[-5:] == ["76.1", "75.7", "74.6", "75.0", "2.9"]  # four chips, then chip 0's step from the row above


def test_edge_stamps_move_the_start_and_add_the_kernels_ends():
    rec = record([gdn_chip(edge=True)] * 4, edge=True)
    assert tl.start_of(rec["chips"][0], True) == rec["chips"][0]["route"][27]
    assert tl.start_of(rec["chips"][0]) == rec["chips"][0]["route"][31]  # without the switch the words are not read
    by = {r["word"]: r for r in tl.rows(rec)}
    assert by[27]["us"][0] == 0.0 and by[31]["us"][0] == pytest.approx(2.0, abs=0.01) and by[26]["name"] == "BRISC exit"
    totals = tl.totals(rec)
    assert totals["route hub BRISC entry to exit"] == pytest.approx(106.5, abs=0.02)
    assert totals["its close and last barrier"] == pytest.approx(2.5, abs=0.02) and totals["its open"] == pytest.approx(2.0, abs=0.02)
    assert 27 not in {r["word"] for r in tl.rows(record([gdn_chip(edge=True)] * 4))}


def test_a_qsa_launch_has_both_hubs_and_the_streamers():
    route = {31: 0.0, 30: 50.8, **{w: 51.9 + v for w, v in enumerate([0.0, 3.6, 6.1, 8.1])}}
    qsa = {w: 0.3 + 3.0 * w for w in range(16)}
    streamers = [[1, 2, 3, 4], [2, 3, 4, 5], [9, 9, 9, 9]]
    chip = {"mhz": MHZ, "route": words(route, tl.ROUTE_WORDS), "qsa": words({**qsa, 24: 9e6, 26: 9e6}, tl.QSA_WORDS),
            "streamers": [words(dict(enumerate([10.0 * k for k in s])), 4) for s in streamers]}
    rec = {"kind": tl.KINDS[2], "layer": 7, "us_per_launch": 166.3, "gdn": False, "tail": True, "proj": True, "edge": False, "chips": [chip] * 4}
    rows = tl.rows(rec)
    assert {r["source"] for r in rows} == {"route hub", "QSA hub", "QSA streamers, median", "QSA streamers, latest"}
    hub = [r for r in rows if r["source"] == "QSA hub"]
    assert [r["word"] for r in hub] == list(range(16)) and hub[15]["name"].startswith("attention output out") and hub[15]["us"][0] == pytest.approx(45.3, abs=0.01)
    med = {r["word"]: r["us"][0] for r in rows if r["source"] == "QSA streamers, median"}
    late = {r["word"]: r["us"][0] for r in rows if r["source"] == "QSA streamers, latest"}
    assert med == pytest.approx({0: 20.0, 1: 30.0, 2: 40.0, 3: 50.0}, abs=0.01) and late == pytest.approx({w: 90.0 for w in range(4)}, abs=0.01)
    assert "QSA streamers, latest" in tl.table(rec)
