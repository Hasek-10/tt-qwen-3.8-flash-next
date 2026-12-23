# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P_R's QSA launch builder (qsa_launch.py) off the device: the words the QSA rows hub zeroes, the QSA hold's word, the
handoff's slots, the union's runtime words (QSA_RT_WORDS and the layer-kind word) and a QSA row's route hub arguments, with the
plan's numbers checked against the ops' own.

    bin/offchip rowsprog py -m pytest -q $R/models/demos/blackhole/qwen38_flash_next/persistent/b1/fused_ops/rows_program/test_qsa_launch.py
"""

import types

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import plan
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import qsa_launch as ql
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import union as runion
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop

BASE = 982_656  # the hub range on the chips


def core(x, y):
    return types.SimpleNamespace(x=x, y=y)


def test_plan_numbers_are_the_ops():
    lay = rop.hub_layout(True)
    assert (plan.ATTN_P_R, plan.STAGE_P_R) == (lay["ATTN_OFF"], lay["STAGE_OFF"])
    assert (plan.S_ACT, plan.S_REGION, plan.SPAN[0]) == (qr.S["ACT"], qr.S["REGION"], qr.U["SPAN"])
    assert plan.ACT_ROW == qr.RANKS * 3072 + 128 and plan.S_ACT + plan.R_MAX * plan.ACT_ROW == plan.S_REGION
    assert (plan.ACT_BYTES, plan.ACT_GO, plan.ZERO_MAX, plan.R_MAX) == (fl.ACT_BYTES, fl.ACT["ACT_GO"], qr.ZERO_MAX, qr.R_MAX)


@pytest.mark.parametrize("rows", [2, 3, 4, 5])
def test_zero_words_cover_every_row_count(rows):
    act = BASE + plan.act_rows(rows)[0]
    union = act + rows * fl.ACT_BYTES
    words = ql.zero_words(act, rows)
    assert len(words) == qr.R_MAX + 1 <= qr.ZERO_MAX
    assert words[:-1] == [BASE + plan.go_word(k) for k in range(qr.R_MAX)] and words[-1] == union + plan.READY
    for r in range(rows):  # this launch's GO words among them
        assert act + r * fl.ACT_BYTES + fl.ACT["ACT_GO"] in words
    for other in range(2, qr.R_MAX + 1):  # and every other row count's: the rows end at the union at any R
        lo = BASE + plan.act_rows(other)[0]
        assert all(lo + r * fl.ACT_BYTES + fl.ACT["ACT_GO"] in words for r in range(other))


@pytest.mark.parametrize("rows", [2, 3, 4, 5])
def test_the_hold_word_is_the_last_rows_go_and_never_s(rows):
    act = BASE + plan.act_rows(rows)[0]
    last = ql.last_go(act + rows * fl.ACT_BYTES)
    assert last == act + (rows - 1) * fl.ACT_BYTES + fl.ACT["ACT_GO"] == BASE + plan.go_word(qr.R_MAX - 1)
    s = last - BASE - qr.U["SPAN"]  # its offset in S: the last ACT row's zero pad
    assert qr.S["ACT"] + qr.R_MAX * plan.ACT_ROW - 128 <= s < qr.S["REGION"]
    assert [f for f in plan.check(rows) if "QSA hold" in f.what and f.status == "ok"]


def test_handoff_slots():
    geo = types.SimpleNamespace(noc={(4, 9): (5, 11), (5, 0): (6, 2)})
    h = ql.handoff(geo, [(4, 9), (5, 0)], BASE)
    lay = rop.hub_layout(True)
    assert (h.attn, h.stage, h.sem) == (BASE + lay["ATTN_OFF"], BASE + lay["STAGE_OFF"], rop.ids().handoff) and h.hubs == [(5, 11), (6, 2)]
    one = ql.handoff(geo, [(4, 9), (5, 0)], BASE, in_place=True)  # CUT_OUT's one write: the whole row at ATTN
    assert (one.attn, one.stage) == (h.attn, 0)


def test_union_rt_pads_to_the_caps_and_carries_the_hold():
    a, b = core(1, 1), core(2, 1)
    route = {risc: [(a, [7, 8]), (b, [9])] for risc in ql.RISCS}
    qsa = {risc: [(a, [1, 2, 3])] for risc in ql.RISCS}
    caps = ql.qsa_caps([qsa, {risc: [(a, [1]), (b, [5, 6])] for risc in ql.RISCS}])
    assert caps["brisc"] == {(1, 1): 3, (2, 1): 2}
    out = ql.union_rt(route, qsa, caps, hold=0x1234, restore=0x5000)
    assert out["ncrisc"] == [(a, [6, 0x1234, 0x5000, 1, 2, 3, 7, 8]), (b, [5, 0, 0, 0, 0, 9])]  # the restore word on the QSA cores
    assert ql.union_rt(route, qsa, caps, hold=0x1234)["brisc"][0][1][2] == 0
    with pytest.raises(ValueError):
        ql.union_rt(route, qsa, caps)
    with pytest.raises(RuntimeError):
        ql.union_rt(route, {risc: [(a, [1, 2, 3, 4])] for risc in ql.RISCS}, caps, hold=1)
    # a GDN launch's words line up with the QSA launch's: kind 0, the same counts
    gdn = runion.union_rt(route, caps, 0x5000, [(1, 1)])
    assert [len(x) for _, x in gdn["ncrisc"]] == [len(x) for _, x in out["ncrisc"]] and all(x[1] == 0 for _, x in gdn["trisc"])
    assert [x[2] for _, x in gdn["brisc"]] == [0x5000, 0]
    assert runion.union_rt(route, 2)["brisc"] == [(a, [5, 0, 0, 0, 0, 7, 8]), (b, [5, 0, 0, 0, 0, 9])]


def hub_dm(flags, inputs=1, n_rects=2):
    rects = [(0, 0, 3, 9, 20, 0), (4, 0, 8, 9, 20, 0)]
    xa = 13 + 6 * n_rects
    dm = [0] * (xa + hop.STEP_ARGS)
    dm[3], dm[12] = 111, n_rects
    for k, r in enumerate(rects):
        dm[13 + 6 * k : 19 + 6 * k] = list(r)
    dm[xa + 1] = 4096  # the attention output's address, which a QSA row's step drops
    dm[xa + hop.A_FLAGS], dm[xa + hop.A_INPUT] = flags, inputs
    return dm, [0, 0, 0, flags], rects


def test_qsa_row_hub_args():
    dm, tr, rects = hub_dm(hop.F_TAIL | hop.F_INPUT)
    xa = 13 + 12
    act, union = 400_000, 400_000 + 3 * fl.ACT_BYTES
    out, tr2 = ql.qsa_row_hub_args(dm, tr, 2, act=act, rects=rects, hub_noc=(6, 2), fab_noc=(7, 2), hub0_noc=(5, 11), union=union)
    assert out[3] == act + 2 * fl.ACT_BYTES and out[xa + 1] == 0 and tr2 == tr
    assert [out[13 + 6 * k + 5] for k in range(2)] == [0, 1]  # the loopback: the rectangle holding the hub
    assert out[len(dm):] == [2, 7, 2, 5, 11, union] and dm[xa + 1] == 4096  # the caller's list untouched
    out, _ = ql.qsa_row_hub_args(dm, tr, 2, act=act, rects=rects, hub_noc=(6, 2), fab_noc=(7, 2), hub0_noc=(5, 11), union=union, in_place=True)
    assert out[xa + 1] == 1  # the row in place at ATTN: the route hub neither reads nor copies
    for flags, inputs in ((hop.F_TAIL | hop.F_INPUT | hop.F_READS, 1), (hop.F_OUT | hop.F_INPUT, 1), (hop.F_TAIL, 1), (hop.F_INPUT, 2)):
        d, t, r = hub_dm(flags, inputs)
        with pytest.raises(RuntimeError):
            ql.qsa_row_hub_args(d, t, 0, act=act, rects=r, hub_noc=(6, 2), fab_noc=(7, 2), hub0_noc=(5, 11), union=union)


def test_row_tile_named_args_are_qsa_rows_and_the_routes_buffers():
    """CUT_ROWTILE in the union: the QSA block's row-tile args name the route's row-tile buffers, which qsa_rows' own ids equal."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile

    assert tuple(qr.ROW_TILE_IDS) == tuple(row_tile.UNION_IDS)
    off, on = runion.qsa_named(3), runion.qsa_named(3, row_tile_=True)
    assert on["brisc"] == {**off["brisc"], "qr_out8_cb": row_tile.UNION_IDS[1]}
    assert on["trisc"] == {**off["trisc"], "qr_act8_cb": row_tile.UNION_IDS[0], "qr_out8_cb": row_tile.UNION_IDS[1]}
    assert on["ncrisc"] == off["ncrisc"] and runion.qsa_named(1, row_tile_=True) == runion.qsa_named(1)
    route = row_tile.add_named({"ncrisc": {}, "brisc": {}, "trisc": {}}, 3, row_tile.UNION_IDS)
    runion.union_named(route, 3, row_tile_=True)  # no clash with the route's names


def test_the_fabric_cores_crossing_words_clear_p1s_qsa_s():
    """The fabric core's handoff counts and done word are read before a launch writes them; P_1's QSA launch (S at the range's
    base, QC_REGION bytes, on every core but CTRL and the QSA hub) runs between P_R's launches, so they sit above it."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qcore

    assert plan.P1_QSA_S == (0, qcore.QC["REGION"])
    RF = plan.RF
    assert RF["RF_COUNT"] >= plan.P1_QSA_S[1] and RF["RF_BASE"] == plan.P1_QSA_S[1]
    slots_end = RF["RF_SLOTS"] + 2 * RF["RF_MAX_ROWS"] * RF["RF_SLOT_BYTES"]
    assert slots_end <= plan.SPAN[0]  # below the broadcast span
    for rows in (2, 3, 5):
        found = [f for f in plan.check(rows) if "clear of P_1's QSA S" in f.what]
        assert found and all(f.status == "ok" for f in found)


def test_hub2_and_the_fabric_core_take_distinct_routers():
    """A router's worker channel takes one core: hub 2's link and the fabric core's differ in each direction."""

    assert all(q != f for q, f in zip(ql.QHUB_LINKS, rop.SPLIT_LINKS))
    assert ql.QHUB_LINKS == (1, 0) and rop.SPLIT_LINKS == (0, 1)


def test_heads_and_cuts_named_args_and_defines_are_qsa_rows():
    """The kept QSA form in the union: CUT_HEADS's buffers and args, the streamers' cuts word, and the defines, as
    RowsAttention.program gives them to qsa_rows_streamer_kernel.cpp (whose macros the union kernel mirrors)."""

    kernel = runion.KERNEL.read_text()
    qsa_kernel = qr.ROWS_STREAMER.read_text()
    for macro in ("QR_HEADS_READER_ARGS", "QR_HEADS_WRITER_ARGS", "QR_HEADS_COMPUTE_ARGS", "QR_SCUTS_WRITER_ARGS"):
        assert macro in kernel and macro in qsa_kernel
    for name in ("qr_hu_cb", "qr_e8_cb", "qr_ao8_cb", "qr_scuts"):
        assert f'CTA("{name}")' in kernel and f'CTA("{name}")' in qsa_kernel
    hu, e8, ao8 = qr.HEADS_IDS
    scuts = qr.CUTS & qr.STREAM_CUTS
    on = runion.qsa_named(5, deep=True, agg=True, row_tile_=True, heads=True, scuts=scuts)
    off = runion.qsa_named(5, deep=True, agg=True, row_tile_=True)
    assert on["ncrisc"] == {**off["ncrisc"], "qr_hu_cb": hu}
    assert on["brisc"] == {**off["brisc"], "qr_ao8_cb": ao8, "qr_scuts": scuts}
    assert on["trisc"] == {**off["trisc"], "qr_hu_cb": hu, "qr_e8_cb": e8, "qr_ao8_cb": ao8}
    with pytest.raises(ValueError):
        runion.qsa_named(5, scuts=qr.CUT_OUT)
    assert runion.qsa_defines(row_tile_=True, heads=True, scuts=scuts) == runion.QSA_DEFINES + [runion.QSA_ROW_TILE, runion.QSA_HEADS,
                                                                                               runion.QSA_SCUTS]
    ids = runion.union_ids(heads=True)
    assert len(set(ids.values())) == len(ids) and {hu, e8, ao8} <= set(ids.values()) and max(ids.values()) < 32
    assert runion.qsa_stream_bytes(deep=True, heads=True) == runion.QSA_STREAM_BYTES + runion.DEEP_BYTES + runion.HEADS_BYTES


def test_p1_restore_defines():
    """P_1's restore: the streamers' offsets are the one-row QSA's (qc_common.h), the route hubs' need RR_ONE and name today's
    TOP_OFF, hub 2's scaler tile and hub 2's NoC x, y; the kernel's code is under its define alone."""

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce

    d = dict(runion.P1_DEFINES)
    assert int(d["P1_QC_ONES"]) == qstep.QC["ONES"] and int(d["P1_QC_UNIT"]) == qstep.QC["Q"] + 48 * 64 and int(d["P1_QC_ZERO"]) == 448
    assert int(d["P1_QC_STAMP"]) == qstep.QC["STAMP"] and runion.P1_STREAMER_STAMPS + 8 <= int(d["P1_QC_STAMP"]) + 64
    stream = (plan.ROUTE_ROWS_HPP.parent / "qsa_streamer.hpp").read_text()
    assert max(int(k) for k in __import__("re").findall(r"\bstamp\[(\d+)\] =", stream)) < 14  # the one-row launch's stamp words
    hub = dict(runion.p1_hub_defines((5, 10), route_reduce.parse("x4,w2,h1,one,join,link")))
    assert hub == {"ROUTE_P1_RESTORE": "1", "P1_TOP_OFF": str(osh.HUB["TOP_OFF"]), "P1_QH_ONES": str(qstep.QH["ONES"]),
                   "P1_QS_SLOT": str(qstep.QH["SLOT"]), "P1_QS_SLOT_BYTES": str(9 * 4096), "P1_HUB2_X": "5", "P1_HUB2_Y": "10"}
    with pytest.raises(ValueError):
        runion.p1_hub_defines((5, 10), route_reduce.parse("x4,w2,turn,h1"))
    text = (plan.ROUTE_ROWS_HPP.parent / "route_hub.hpp").read_text()
    start = text.index("#ifdef ROUTE_P1_RESTORE")
    block = text[start : text.index("#endif", text.index("pd_store(at + 4", start))]  # to the block's own #endif
    assert "P1_TOP_OFF + 128 * q + 124" in block and "MEM_ZEROS_BASE" in block and "RR_ON(RR_ONE)" in block
    zero_slots = "for (uint32_t k = 0; k < P1_QS_SLOT_BYTES / 512; ++k) {\n                        noc_async_write(MEM_ZEROS_BASE, slots + 512 * k, 512);"
    assert "base + P1_QS_SLOT)" in block and zero_slots in block
    assert block.index(zero_slots) < block.rindex("noc_async_write_barrier();") < block.index("pd_store(at, t0);")
    assert "P1_STAMP_SKIP = 4 * (8 + 5 * 12)" in block
    assert "FINE_WORDS = 8 + 5 * FINE_EVENTS" in text and "FINE_EVENTS = 12" in text and runion.P1_HUB_STAMP_SKIP == 4 * (8 + 5 * 12)
    assert text.count("ROUTE_P1_RESTORE") == 2  # the define's block and its assert's message: nothing outside it
