# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The rows program's plan (plan.py) off the device: the launch list, the core maps on the mock cluster's geometry, the hub-range
layout and the writes' checks, including that the checker catches a write onto a kept region.

    bin/offchip rowsprog py -m pytest -q $R/models/demos/blackhole/qwen38_flash_next/persistent/b1/fused_ops/rows_program/test_rows_program.py
"""

import dataclasses
from pathlib import Path

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import plan

GEO = plan.load_geometry()


def test_launch_list():
    ls = plan.launch_list()
    assert len(ls) == 50
    assert [l.kind for l in ls].count("lead") == 2 and [l.kind for l in ls].count("qsa") == 12 and [l.kind for l in ls].count("gdn") == 36
    assert (ls[0].kind, ls[0].layer, ls[1].kind, ls[1].layer, ls[2].kind, ls[2].layer) == ("lead", 0, "gdn", 0, "lead", 1)
    assert ls[2].before == ("ple",) and [l.layer for l in ls[3:]] == list(range(1, 48))
    assert all(l.kind == "qsa" for l in ls if l.layer in plan.QSA_LAYERS and l.kind != "lead")


@pytest.mark.parametrize("rows,split,helpers,idle", [(1, 2, 40, 4), (2, 4, 18, 0), (3, 4, 17, 0), (4, 4, 16, 0), (5, 4, 15, 0),
                                                       (2, 2, 40, 2), (3, 2, 40, 1), (5, 2, 39, 0)])
def test_core_maps(rows, split, helpers, idle):
    cmap = plan.core_map(GEO, rows, split)
    c = plan.counts(cmap)
    assert len(cmap["roles"]) == plan.CORES and c["streamer"] == plan.STREAMERS and c["hub0"] == 1 and c["qhub"] == 1
    assert c.get("hub1..R-1", 0) == rows - 1 and c.get("fabric", 0) == (rows > 1)
    assert c["head"] == 12 * split and c.get("helper", 0) == helpers and c.get("idle", 0) == idle


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_aggregators_cost(rows):
    base = plan.counts(plan.core_map(GEO, rows))
    on_heads = plan.core_map(GEO, rows, agg="head")
    on_helpers = plan.core_map(GEO, rows, agg="helpers")
    assert plan.counts(on_heads) == base and len(on_heads["aggs"]) == rows
    assert all(on_heads["roles"][c] == "head" for c in on_heads["aggs"])
    lost = max(0, rows - base.get("idle", 0))
    assert plan.counts(on_helpers)["helper"] == base["helper"] - lost and plan.counts(on_helpers)["agg"] == rows


@pytest.mark.parametrize("rows", [2, 3, 4, 5])
def test_layout_and_writes(rows):
    findings = plan.check(rows, GEO)
    assert not [f for f in findings if f.status == "FAIL"], [f.what for f in findings if f.status == "FAIL"]
    pending = {f.stub for f in findings if f.status == "PENDING"}
    assert not pending, pending
    for w in plan.writes(rows):
        assert 0 <= w.start < w.end <= plan.HUB_BYTES and w.phase in plan.PHASES


def test_activation_rows_at_the_span_top():
    for rows in (2, 3, 4, 5):
        lo, hi = plan.act_rows(rows)
        assert hi == plan.QH_RING and lo >= plan.SPAN[0] + plan.S_KEEP
    assert plan.act_rows(5)[0] == 390_272


def test_checker_catches_a_write_on_a_kept_region(monkeypatch):
    bad = plan.Write("a stray multicast onto the route hubs' low part", "qhub", ("hub0", "streamer"), 360_000, 380_000, ("qsa",),
                     "attention", "test")
    original = plan.writes
    monkeypatch.setattr(plan, "writes", lambda rows: original(rows) + [bad])
    fails = [f.what for f in plan.check(3) if f.status == "FAIL"]
    assert any("stray multicast" in w and "route hub low" in w for w in fails), fails


def test_checker_catches_a_region_in_the_span(monkeypatch):
    original = plan.layout
    extra = plan.Region("a hub constant in the span", 400_000, 402_048, ("hub0",), "pass", "RouteHub")
    monkeypatch.setattr(plan, "layout", lambda rows: original(rows) + [extra])
    fails = [f.what for f in plan.check(2) if f.status == "FAIL"]
    assert any("a hub constant in the span" in w for w in fails), fails


@pytest.mark.parametrize("rows", [2, 3, 4, 5])
def test_p1_words_after_p_r(rows):
    """What a one-row launch reads before writing: CTRL's five rankers' done words (today's TOP_OFF) lie in the broadcast span at
    every R, so the top activation row lands on them; so it does on hub 2's scaler tile, and V on the streamers' one-row QSA
    words; P_R's own end writes each back (P_1's restore).  The MAILBOX words and hub 2's exchange index are used alike."""

    words = plan.p1_words()
    tops = [w for w in words if "done word" in w.name]
    assert len(tops) == plan.RANK_PARTS and all(w.keeper == "end" for w in tops)
    for w in tops:
        assert plan.SPAN[0] <= w.start < w.end <= plan.SPAN[1]
        assert any("activation rows" in h for h in plan.p1_hits(rows, w)), plan.p1_hits(rows, w)
    scaler = [w for w in words if "scaler tile" in w.name]
    assert len(scaler) == 1 and any("activation rows" in h for h in plan.p1_hits(rows, scaler[0]))
    slots = [w for w in words if "nine slots" in w.name]
    assert len(slots) == 1 and slots[0].keeper == "end" and any("activation rows" in h for h in plan.p1_hits(rows, slots[0]))
    for w in words:
        if w.keeper == "shared":
            assert all(h.startswith(w.shared_in) for h in plan.p1_hits(rows, w)), (w.name, plan.p1_hits(rows, w))
        elif w.keeper == "untouched":
            assert not plan.p1_hits(rows, w) and w.end <= 0, (w.name, plan.p1_hits(rows, w))
        else:
            assert any(set(w.roles) <= set(x.dests) and x.start <= w.start and w.end <= x.end for x in plan.p1_restores(rows)), w.name
    assert all(plan.p1_hits(rows, w) for w in words if w.name.startswith("streamers"))  # V covers the one-row QSA words
    assert all(f.status == "ok" for f in plan.check(rows) if "P_1's" in f.what)


# the p1 hunt on the chips (rows_program_qsa_probe --hunt p1, runs/hunt-20261221T131622Z): every NEEDED section was hub 2's
# QS_SLOT, at these offsets inside a slot, in some of the nine slots (B, the host's reset, holds zeros there)
HUNT_P1_NEEDED = {2: (0x400, 0x1000), 5: (0x0, 0x1000)}


@pytest.mark.parametrize("rows", sorted(HUNT_P1_NEEDED))
def test_p1_restore_covers_the_chips_hunt(rows):
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep

    assert plan.QS_SLOT == qstep.QH["SLOT"] and plan.QS_SLOT + plan.QS_SLOTS * 4096 == qstep.QH["SS"] and plan.QH_ONES == qstep.QH["ONES"]
    lo, hi = HUNT_P1_NEEDED[rows]
    zeroed = [x for x in plan.p1_restores(rows) if "qhub" in x.dests and "zeroed" in x.name]
    for k in range(plan.QS_SLOTS):
        a, b = plan.QS_SLOT + 4096 * k + lo, plan.QS_SLOT + 4096 * k + hi
        assert any(x.start <= a and b <= x.end for x in zeroed), (rows, k)


@pytest.mark.parametrize("rows", [2, 3, 4, 5])
def test_p1_restore_leaves_hub2_as_the_reset(rows):
    """Hub 2's hub range as QsaStep.reset leaves it, then every P_R write and region on hub 2 filled with a pattern, then P_1's
    restore: every word a one-row launch reads before writing it on hub 2 holds the reset's bytes again."""

    import numpy as np

    from models.demos.blackhole.qwen38_flash_next.persistent.qattn import bf16_bytes

    reset = np.zeros(plan.HUB_BYTES, np.uint8)
    ones = np.zeros((4, 16, 16), np.float32)
    ones[:, :, 0] = 1.0
    scaler = np.frombuffer(bf16_bytes(ones.reshape(-1)) + bytes(2048), np.uint8)
    reset[plan.QH_ONES : plan.QH_ONES + 4096] = scaler
    img = reset.copy()
    for g in plan.layout(rows):
        if "qhub" in g.roles and g.life != "pass":
            img[g.start : g.end] = 0xA5
    for w in plan.writes(rows):
        if "qhub" in w.dests:
            img[w.start : w.end] = 0x5A
    for x in plan.p1_restores(rows):
        if "qhub" not in x.dests:
            continue
        img[x.start : x.end] = scaler if "scaler tile" in x.name else 0
    for w in plan.p1_words():
        if w.roles == ("qhub",) and w.keeper == "end":
            assert (img[w.start : w.end] == reset[w.start : w.end]).all(), (rows, w.name)
    assert (img[plan.QS_SLOT : plan.QS_SLOT + plan.QS_SLOTS * 4096] == 0).all()


def test_checker_catches_a_p1_word_left_stale(monkeypatch):
    original = plan.p1_words
    shared = plan.P1Word("CTRL: a word P_R is said to share", ("hub0",), plan.TOP_TODAY, plan.TOP_TODAY + 4, "test", "shared")
    unrestored = plan.P1Word("hub 2: a word no end writes back", ("qhub",), plan.QH_ONES - 4, plan.QH_ONES, "test", "end")
    alone = plan.P1Word("every core: a word P_R is said to leave alone", ("streamer",), plan.SPAN[1] - 8, plan.SPAN[1] - 4, "test", "untouched")
    monkeypatch.setattr(plan, "p1_words", lambda: original() + [shared, unrestored, alone])
    fails = [f.what for f in plan.check(2) if f.status == "FAIL"]
    assert any("a word P_R is said to share" in w for w in fails), fails
    assert any("a word no end writes back" in w for w in fails), fails
    assert any("a word P_R is said to leave alone" in w for w in fails), fails


def test_p1_slot_rows_are_the_launch_rows():
    """The rows a one-row QSA launch writes in hub 2's slots, against qstep.row_places for every projection row, and what they
    leave as padding: 8,704 bytes written, IQ's first 512, K's rows 8 to 15, V's and each head's first 1,024."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep

    rows = plan.p1_slot_rows()
    want = [(0, 512), (4096 + 1024, 4096 + 2048), (8192, 8192 + 1024)] + [((3 + h) * 4096, (3 + h) * 4096 + 1024) for h in range(6)]
    assert rows == want and sum(hi - lo for lo, hi in rows) == 8704
    assert plan.QS_SLOT == qstep.QH["SLOT"] and plan.QS_SLOT + plan.QS_SLOTS * 4096 == qstep.QH["SS"]
    hits = {a - plan.QS_SLOT for n in range(120) for a in qstep.row_places(n, 5, 1) if plan.QS_SLOT <= a < qstep.QH["SS"]}
    assert hits == {a for lo, hi in rows for a in range(lo, hi, 128)}


def test_p1_slot_padding_catches_the_padding_alone():
    """A one-row launch's vectors in their rows are as P_1 expects; one byte in the padding of any slot is not (K's first rows
    and IQ's tail among it)."""

    import numpy as np

    slots = np.zeros(plan.QS_SLOTS * 4096, np.uint8)
    rng = np.random.default_rng(0)
    for lo, hi in plan.p1_slot_rows():
        slots[lo:hi] = rng.integers(1, 256, hi - lo)
    assert plan.p1_slot_padding(slots.tobytes()) == []
    for at in (512, 1023, 4096, 4096 + 1023, 4096 + 2048, 8192 + 1024, 8 * 4096 + 4095):
        bad = slots.copy()
        bad[at] = 1
        assert plan.p1_slot_padding(bad.tobytes()) == [at], at


def test_p1_go_slot_below_the_hub_range():
    """P_1's activation tensor ends at the hub range's base, and its GO slot (oneshot.ACT_START's second half) is on every core
    of the route's rectangles: outside every P_R region and write."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    assert plan.ACT_BASE + plan.ACT_BYTES == plan.HUB_BASE and plan.ACT_BYTES == fl.ACT_BYTES and plan.ACT_GO == fl.ACT["ACT_GO"]
    go = [w for w in plan.p1_words() if w.keeper == "untouched"]
    assert len(go) == 1 and (go[0].start, go[0].end) == (-64, 0)
    for rows in (2, 3, 4, 5):
        assert {"streamer", "helper", "idle", "head", "qhub", "hub0"} <= set(go[0].roles)
        assert all(0 <= g.start < g.end <= plan.HUB_BYTES for g in plan.layout(rows))
        assert all(0 <= w.start < w.end <= plan.HUB_BYTES for w in plan.writes(rows) + plan.p1_restores(rows))
        assert any(f.status == "ok" and "GO slot of P_1's activation tensor" in f.what for f in plan.check(rows))


def test_buffers_fit_the_room():
    for rows in (2, 3, 4, 5):
        for kind, n in plan.buffers(rows).items():
            assert n <= plan.ROOM, (rows, kind, n)
    assert plan.buffers(5, v_in_hub_range=False)["streamer"] > plan.ROOM  # without move 1 the streamers do not fit at five rows


def test_stubs_name_their_lane():
    for name, (lane, need, meanwhile) in plan.STUBS.items():
        assert lane and need and meanwhile, name
    assert not set(plan.STUBS) & set(plan.LANDED)
    for name, (commit, option) in plan.LANDED.items():
        assert commit and option, name


def test_plan_matches_the_lanes_layouts():
    """The plan's constants against the modules they come from (they import ttnn: the offchip run has it)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qop

    assert (plan.S_REGION, plan.SPAN[0], plan.QH_RING, plan.HUB2_LOW) == (qop.S["REGION"], qop.U["SPAN"], qop.U["RING"], qop.U["LOW_END"])
    assert plan.S_TRACE == (qop.S["TRACE"], qop.S["PARAM"]) and plan.S_CONTROL == qop.S["TRACE"] and plan.S_TRACE[1] <= plan.S_KEEP
    assert plan.ZERO_MAX == qop.ZERO_MAX and plan.HUB_BYTES == osh.HUB_BYTES == qop.U["RANGE"]
    assert plan.UNION_BYTES == rop.UNION_BYTES and plan.SPAN[1] - plan.SPAN[0] == plan.S_REGION + plan.UNION_BYTES
    assert plan.TOP_TODAY == osh.HUB["TOP_OFF"] and rop.hub_layout(True)["TOP_OFF"] >= plan.QH_RING  # P_R's own TOP sits above the span
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import union as runion

    assert plan.QH_ONES == qstep.QH["ONES"] and plan.QH_NC == 8 and plan.P1_QC["ones tile"] == (qstep.QC["ONES"], qstep.QC["ONES"] + 2048)
    assert plan.P1_QC["unit row"][0] == qstep.QC["Q"] + 48 * 64 and plan.P1_QC["zeros"][0] == runion.QC_ZERO
    hpp = (plan.ROUTE_ROWS_HPP.parent.parent.parent / "kernels" / "qc_common.h").read_text()
    assert "constexpr uint32_t QH_NC = 8;" in hpp and "constexpr uint32_t QC_GO = 0;" in hpp
    rank = (Path(osh.__file__).parent / "kernels" / "fl_rank.h").read_text()
    assert f"RANK_PARTS = {plan.RANK_PARTS}," in rank


def test_mock_l1_small_is_the_chips():
    """The mock opens with the chips' L1_SMALL region, so that its L1 addresses and margins are the chips'."""

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.tests.tp_harness import DEVICE_PARAMS

    assert osh.L1_SMALL == DEVICE_PARAMS["l1_small_size"]
