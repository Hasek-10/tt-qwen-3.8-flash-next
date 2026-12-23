# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Stage D1's checks on host arrays and the walk's bookkeeping, and the opt-in plumbing.  No device: bin/offchip draft98 py -m pytest -q .../test_mtp_launch.py"""

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import mtp_drafts as md
from models.demos.blackhole.qwen38_flash_next.persistent import mtp_launch as ml
from models.demos.blackhole.qwen38_flash_next.persistent import mtp_replay as rp
from models.demos.blackhole.qwen38_flash_next.persistent import rounds as rd
from models.demos.blackhole.qwen38_flash_next.persistent.test_mtp_replay import CacheOps
from models.demos.blackhole.qwen38_flash_next.persistent.test_rounds import PROMPT, Toy


def test_rms_rel_is_the_relative_rms_difference():
    b = np.array([3.0, 4.0])
    assert ml.rms_rel(b, b) == 0.0
    assert ml.rms_rel(b + 0.5, b) == pytest.approx(0.5 / np.sqrt((9 + 16) / 2))
    assert ml.rms_rel(np.zeros(4), np.ones(4)) == pytest.approx(1.0)


def test_top2_takes_the_first_of_equal_logits_like_the_argmax():
    r = ml.top2(np.array([1.0, 5.0, 5.0, 2.0], np.float32))
    assert (r["top1"], r["top2"], r["margin"]) == (1, 2, 0.0) and r["top1"] == rd.argmax_token([1.0, 5.0, 5.0, 2.0])
    assert ml.top2(np.array([0.0, 1.5, 4.0]))["margin"] == pytest.approx(2.5)


def table(drafts, n=51):
    return rp.DraftTable(n, drafts)


def test_agreement_per_draft_and_joint_and_the_listing_of_differences():
    ref = table({51: [1, 2, 3, 4], 52: [5, 6, 7, 8], 53: [9, 9, 9, 9]})
    got = table({51: [1, 2, 3, 4], 52: [5, 0, 7, 8], 53: [9, 9, 0, 0], 54: [1, 1, 1, 1]})
    a = ml.agreement(ref, got)
    assert a["positions"] == 3 and a["per_draft"] == [(3, 3), (2, 3), (2, 3), (2, 3)] and a["joint"] == (1, 3)
    rec = lambda m: {"top1": 1, "top2": 2, "v1": 3.0, "v2": 3.0 - m, "margin": m}  # noqa: E731
    items = ml.disagreements(ref, got, {52: [rec(1), rec(0.1), rec(1), rec(1)], 53: [rec(1)] * 4})
    assert [(d["position"], d["draft"], d["eager"], d["launch"]) for d in items] == [(52, 2, 6, 0), (53, 3, 9, 0), (53, 4, 9, 0)]
    assert ml.near_ties(items, 0.5) == (1, 3) and ml.near_ties(items, 2.0) == (3, 3)


def test_the_gates_name_what_failed():
    agree = {"per_draft": [(96, 100)] * 4, "joint": (80, 100), "positions": 100}
    ok = ml.gates(rms=[0.01, 0.02], agree=agree, tokens_ref={3: 2.65, 5: 3.76}, tokens_got={3: 2.70, 5: 3.70}, deterministic=True)
    assert all(p for _, p, _ in ok) and len(ok) == 5
    bad = ml.gates(rms=[0.01, 0.2], agree={"per_draft": [(90, 100)] * 4, "joint": (1, 100), "positions": 100}, tokens_ref={3: 2.65, 5: 3.76},
                   tokens_got={3: 2.40, 5: 3.70}, deterministic=False)
    failed = {n for n, p, _ in bad if not p}
    assert failed == {"layer output rms_rel", "d_1 agreement", "tokens a round at R=3", "two launch walks identical"}
    assert not ml.gates(rms=[], agree=agree, tokens_ref={}, tokens_got={}, deterministic=True)[0][1], "no alignment rows is no pass"


class FakeProbe(CacheOps):
    """The walk's ops with the probe's records: a row is logged with its kind, the residual a function of the cache, and the logits' two tops."""

    def __init__(self, truth, scale=0.0):
        super().__init__(truth)
        self.records, self.kind, self.scale = [], "prefill", scale

    def row(self, token, root, state, position, retain, predict):
        state2, h, pred = super().row(token, root, state, position, retain, predict)
        rec = {"kind": self.kind, "position": position, "token": token, "mixed": np.full(4, float(position)), "layer_s": 0.001}
        if self.kind != "extension":
            rec["residual"] = np.full(4, float(self.cache[position] % 97)) * (1 + self.scale)
        if predict:
            rec.update(pred=pred, top1=pred, top2=pred + 1, v1=2.0, v2=1.0, margin=1.0)
        self.records.append(rec)
        return state2, h, pred


@pytest.fixture(scope="module")
def greedy():
    return rd.one_row_greedy(Toy(), PROMPT, 40, log=lambda line: None)


def run_walk(greedy, scale=0.0):
    ops = FakeProbe(PROMPT + greedy.tokens, scale)
    drafter = md.MtpDrafter(ops, 5)
    t, rows = ml.walk(drafter, ops, greedy, log=lambda line: None)
    return t, rows, ops


def test_the_walk_equals_mtp_replays_table_and_tags_the_rows(greedy):
    ops = FakeProbe(PROMPT + greedy.tokens)
    plain = rp.build_table(md.MtpDrafter(ops, 5), greedy, log=lambda line: None)
    t, rows, probe = run_walk(greedy)
    assert t.drafts == plain.drafts
    p = len(PROMPT) + 3
    assert [r["kind"] for r in rows[p]] == ["align"] * 1 + ["extension"] * 3 or [r["kind"] for r in rows[p]][1:] == ["extension"] * 3
    assert len(rows[p]) == 4 and rows[p][0]["pred"] == t.drafts[p][0] and [r["pred"] for r in rows[p][1:]] == t.drafts[p][1:]
    assert sum(r["kind"] == "prefill" for r in probe.records) == len(PROMPT)


def test_residual_rms_compares_alignment_rows_and_refuses_other_inputs(greedy):
    _, _, a = run_walk(greedy)
    _, _, b = run_walk(greedy, scale=0.01)
    r = ml.residual_rms(a, b)
    assert len(r) == len(ml.aligned(a)) and max(r) == pytest.approx(0.01, rel=1e-6)
    assert ml.same_bits(a, run_walk(greedy)[2]) and not ml.same_bits(a, b)
    c = run_walk(greedy)[2]
    c.records[3]["mixed"] = c.records[3]["mixed"] + 1
    with pytest.raises(RuntimeError, match="other input"):
        ml.residual_rms(a, c)


def test_millis_and_report():
    ops = FakeProbe([1] * 10)
    ops.records = [{"layer_s": 0.001 * i} for i in range(1, 6)]
    m = ml.millis(ops)
    assert m["rows"] == 5 and m["min"] == pytest.approx(1.0) and m["median"] == pytest.approx(3.0)
    lines = ml.report(["x"], [("a", True, "1"), ("b", False, "2")], [{"position": 5, "draft": 1, "eager": 1, "launch": 2,
                                                                       "launch_row": {"top1": 2, "top2": 1, "v1": 1.0, "v2": 0.9, "margin": 0.1}, "eager_row": None}], 0.5)
    text = "\n".join(lines)
    assert "GATE PASS a" in text and "GATE FAIL b" in text and "1 of them where" in text and "DIFF p 5 d_1" in text and "margin 0.100" in text


def test_the_thirteenth_ring_is_opt_in_and_fits_both_layouts():
    import types
    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import plan

    assert qstep.ring_slots({}) == 12 and qstep.ring_slots({"PERSIST_MTP_LAUNCH": "0"}) == 12 and qstep.ring_slots({"PERSIST_MTP_LAUNCH": "1"}) == 13
    assert qstep.N_QSA == 12, "the default region is the twelve's"
    assert qstep.QH["RING"] + 13 * 4096 <= osh.HUB_BYTES, "hub 2's one-row region with a thirteenth ring fits the hub range"
    assert 503_808 + 13 * 4096 <= plan.HUB_BYTES, "and so do P_R's rings at the one-row hub's own offset"


def test_the_mtp_layer_reads_the_checkpoints_mtp_tensors():
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    assert fl.MTP_LAYER == 48 and fl.layer_prefix(48) == "mtp.layers.0." and fl.layer_prefix(3) == "model.language_model.layers.3."
    from models.demos.blackhole.qwen38_flash_next.tt import qsa

    assert qsa.MTP_LAYER_INDEX == fl.MTP_LAYER


def test_the_cli_refuses_without_the_opt_in(tmp_path):
    with pytest.raises(SystemExit):
        ml.main(["d1", "--greedy", str(tmp_path / "g.npz"), "--table", str(tmp_path / "t.npz"), "--out", str(tmp_path)])


class Tensor:
    """A device tensor that knows whether it is allocated."""

    def __init__(self, name):
        self.name, self.live = name, True

    def address(self):
        if not self.live:
            raise RuntimeError(f"Tensor {self.name} is not allocated")
        return 1


def test_a_launch_walk_after_an_eager_walk_reads_a_live_input():
    """The decoder layer frees its attention input before the route runs; the launch is deferred to the route.  The first chip run died there
    ('Tensor is not allocated' in QsaStep.pieces): the launch must be fed OneShot's block tensor, copied into in place."""

    import types

    block, copies, reads = Tensor("block"), [], []
    one = types.SimpleNamespace(block=block)

    class Attention:
        def forward_decode(self, hidden, state, **kw):  # the eager attention: reads its input at once
            hidden.address()
            return "eager"

    attention = Attention()

    class Layer:
        def __init__(self):
            self.attention = attention

        def forward_decode(self):  # the decoder layer: GR read, attention, free the input, route
            gr = Tensor("gr read")
            out = self.attention.forward_decode(gr, None, cos=1)
            gr.live = False
            self.route()
            return out

        def route(self):
            pass

    layer = Layer()
    assert layer.forward_decode() == "eager"  # the eager walk

    deferred = []

    def hooked(hidden, state, **kw):  # qstep.install's hook: only records, the launch runs with the route
        deferred.append(hidden)
        return "launch"

    attention.forward_decode = hooked
    layer.route = lambda: reads.append(deferred[-1].address())  # attention_route's launch reads the block at the route
    with pytest.raises(RuntimeError, match="not allocated"):
        layer.forward_decode()  # without the feed: the first chip run's failure
    ml.feed_block(layer, one, copy=lambda src, dst: copies.append((src.name, dst.name)))
    assert layer.forward_decode() == "launch" and reads == [1] and copies == [("gr read", "block")]
    assert layer.attention.forward_decode(block, None) == "launch" and len(copies) == 1, "an input that is already the block is not copied"


def test_a_backbone_step_runs_before_the_first_mtp_launch():
    """layer_route refuses a QSA launch before any GDN launch: the run primes with one backbone step, after the install and before the walks."""

    import inspect
    import types

    calls = []
    ml.prime(types.SimpleNamespace(step=lambda *a: calls.append(a)), types.SimpleNamespace(prompt=[7, 8]))
    assert calls == [(7, 0, False)]
    src = inspect.getsource(ml.main)
    assert src.index("install(backend)") < src.index("prime(backend, greedy)") < src.index("walk(drafter, ops, greedy)", src.index("prime(backend, greedy)"))


def test_the_stage_stats_and_the_first_divergence():
    ok = np.ones(8)
    assert ml.stage_stats(ok) == {"n": 8, "bad": 0, "finite": True, "rms": 1.0, "max": 1.0}
    bad = ml.stage_stats(np.array([1.0, np.inf, np.nan, 3.0]))
    assert (bad["bad"], bad["finite"], bad["max"]) == (2, False, 3.0)
    eager = {"gr_read.attention_input": ok, "attention.out": ok, "route.out": ok, "layer.out": ok}
    assert ml.first_divergence({"eager": eager, "launch": dict(eager)}) is None
    launch = dict(eager, **{"attention.out": ok * 1.0, "route.out": np.array([1.0, np.inf] * 4), "layer.out": ok * 9e21})
    assert ml.first_divergence({"eager": eager, "launch": launch})[0] == "route.out"
    launch = dict(eager, **{"attention.out": ok * 5.0})
    assert ml.first_divergence({"eager": eager, "launch": launch})[0] == "attention.out"
    hub = dict(eager, **{"hub.xin": np.full(8, 1e9)})
    assert ml.first_divergence({"eager": eager, "launch": hub})[0] == "hub.xin", "a hub scratch stage a thousand times the layer's residual"
    assert ml.first_divergence({"eager": eager, "launch": dict(eager, **{"hub.ids": np.full(8, 400)})}) is None, "expert ids are not magnitudes"


class FakeHarness:
    def download_sharded(self, t):
        import torch

        if t is None:
            raise ValueError("a freed tensor")
        return torch.tensor(t, dtype=torch.float32)


def test_the_recorder_keeps_stages_by_run_and_row_and_the_reason_a_read_fails():
    rec = ml.StageRecorder(FakeHarness())
    rec.put("layer.out", [1.0])  # before the first row: ignored
    rec.begin_row(0)
    rec.put("layer.out", [1.0, 2.0])
    rec.put("route.out", None)
    rec.run = "launch"
    rec.begin_row(0)
    rec.put("layer.out", [np.inf])
    assert list(rec.rows["eager"][0]) == ["layer.out"] and rec.rows["launch"][0]["layer.out"].tolist() == [np.inf]
    assert rec.errors and "route.out" in rec.errors[0]
    text = "\n".join(ml.diagnose_lines(rec))
    assert "FIRST DIVERGENCE at layer.out" in text and "NOT FINITE" in text and "unread" in text


def test_wrap_layer_records_what_passes_and_undoes():
    import types

    rec = ml.StageRecorder(FakeHarness())
    rec.begin_row(0)
    gr = types.SimpleNamespace(read=lambda r: ([1.0], types.SimpleNamespace(residual=[2.0], injection=None)))
    layer = types.SimpleNamespace(attention_gr=gr, attention=None, _route_through_gr_and_moe=lambda h, s, **k: ([3.0], None))
    undo = ml.wrap_layer(layer, rec)
    layer.attention_gr.read([0.0])
    layer._route_through_gr_and_moe([4.0], None)
    assert sorted(rec.cur) == ["attention.out", "gr_read.attention_input", "gr_read.residual", "route.out"]
    undo()
    assert layer.attention_gr.read([0.0])[0] == [1.0] and sorted(rec.cur) == ["attention.out", "gr_read.attention_input", "gr_read.residual", "route.out"]


def test_d1b_runs_after_the_install_and_the_priming_in_source_order():
    import inspect

    src = inspect.getsource(ml.diagnose)
    assert src.index("undo()") < src.index("install(backend, check=probe") < src.index("prime(backend, greedy)") < src.index('rec.run = "launch"')


def test_the_launch_is_refreshed_after_the_eager_programs_and_before_it():
    """The route hub's region range is free on every core but the route hub's, so the attention GR read overwrites hub 2's and the streamers'
    constants; the hook writes them again between the copy of the input and the launch."""

    import types

    order = []
    block = types.SimpleNamespace(name="block")
    one = types.SimpleNamespace(block=block)
    layer = types.SimpleNamespace(attention=types.SimpleNamespace(forward_decode=lambda h, s, **k: order.append("launch") or "launch"))
    ml.feed_block(layer, one, copy=lambda src, dst: order.append("copy"), refresh=lambda: order.append("refresh"))
    assert layer.attention.forward_decode(types.SimpleNamespace(name="gr read"), None) == "launch"
    assert order == ["copy", "refresh", "launch"]
    import inspect

    assert "refresh=lambda: refresh(backend, step)" in inspect.getsource(ml.install)


def test_reset_keeps_the_rings_when_asked_and_clobbered_sees_overwritten_constants(monkeypatch):
    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import bench, qstep

    monkeypatch.setattr(bench, "MOCK", False)
    geo = types.SimpleNamespace(device_ids=[0], ctrl_noc=(1, 1), streamers=[(2, 2)], noc={(2, 2): (3, 3)})
    step = types.SimpleNamespace(geo=geo, base=1000, sem_addrs=[7])
    for name in ("hub_ones", "unit_tile", "streamer_ones"):
        setattr(step, name, getattr(qstep.QsaStep, name))
    writes = []
    qstep.QsaStep.reset(step, writer=lambda d, noc, address, data: writes.append((noc, address, len(data))), keep_rings=True)
    assert writes[0] == ((1, 1), 1000, qstep.QH["RING"]), "the second hub's zeros end where the rings begin"
    writes.clear()
    qstep.QsaStep.reset(step, writer=lambda d, noc, address, data: writes.append((noc, address, len(data))))
    assert writes[0] == ((1, 1), 1000, qstep.QH["REGION"])
    memory = {}
    monkeypatch.setattr(qstep, "write", lambda d, noc, address, data: memory.__setitem__((noc, address), bytes(data)))
    monkeypatch.setattr(qstep, "read", lambda d, noc, address, n: memory.get((noc, address), bytes(n))[:n])
    step.clobbered = types.MethodType(qstep.QsaStep.clobbered, step)
    qstep.QsaStep.reset(step)
    assert step.clobbered() == (0, 2)
    memory[((3, 3), 1000 + qstep.QC["ONES"])] = bytes(2048)
    assert step.clobbered() == (1, 2)


def test_bad_pattern_names_chips_runs_and_groups():
    a = np.zeros(2560, np.float32)
    a[640:672] = np.inf
    a[1300] = np.nan
    lines = ml.bad_pattern("x", a)
    assert "per chip [0, 32, 1, 0]" in lines[0]
    assert "640-671" in lines[1] and "1300" in lines[1]
    assert any("groups of 32" in l and "1 groups entirely" in l or "groups of 32" in l and "20:32" in l for l in lines)
    assert "all 8 values finite" in ml.bad_pattern("y", np.zeros(8))[0]


def test_audit_hub2_reports_the_slabs_and_regions_not_finite():
    qh = {"XIN": 0, "XQ": 100, "SS": 200, "GATEF": 300, "W": 400, "CS": 500, "GATE": 600, "RES": 700, "XG": 800, "OUTP": 900, "OUT": 1000, "RING": 1100,
          "SLOT": 2000, "PART": 100000}
    size = 200000
    memory = [np.zeros(size, np.uint8) for _ in range(2)]
    bad = np.array([np.inf], np.float32).view(np.uint8)
    memory[1][qh["PART"] + 3 * 8192 : qh["PART"] + 3 * 8192 + 4] = bad
    memory[0][qh["RES"] : qh["RES"] + 4] = bad
    lines = [l for l in ml.audit_hub2(lambda d, off, n: bytes(memory[d][off : off + n]), [0, 1], qh, 12) if "AUDIT chip" in l]
    assert "RES(gated)" in lines[0] and "partial slabs not finite (0 of 40): none" in lines[0]
    assert "3:f32 1" in lines[1] and "regions not finite: none" in lines[1]


def test_arg_diff_groups_words_and_names_them():
    import types

    def pieces(q, cache):
        reader = [(None, [j, 1, cache, 4, j, 5, 0, 0, 0, 0, 1000 * q + j, 80, 240]) for j in range(3)]
        writer = [(None, [4, 1, 1, 5, j, 0, 0, 0, 0, 0, 9, 548864 + 4096 * (q - 11)]) for j in range(3)]
        return types.SimpleNamespace(ranks=[types.SimpleNamespace(reader=reader, writer=writer, compute=[], hub_rt=[0] * 30 + [7, 8, 9, 10, 11, 12, q % 8, 0, 13, 14])])

    lines = ml.arg_diff_lines(pieces(11, 50), pieces(12, 50), 11, 12)
    text = "\n".join(lines)
    assert "reader[10] (strip address + the streamer's offset): 3 words, 3 distinct" in text
    assert "hub_rt[36] (strip bank (q % 8)): 1 words, 1 distinct; 3->4" in text
    assert "writer[11]" in text and "K|V cache address" not in text


def test_gate_lines_relate_the_gate_to_the_gated_values_that_are_not_finite():
    gate = np.zeros(2048, np.float32)
    gate[5], gate[1030] = 90.0, -3.0
    gated = np.zeros(1536, np.float32)
    gated[5] = np.inf
    res = (gated.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    lines = ml.gate_lines(2, gate.tobytes(), res, [np.ones(1024, np.float32).tobytes()] * 9, bytes(40 * 8192))
    assert "chip 2: gate min -3 max 90" in lines[0] and "gated not finite 1 of 1536" in lines[0] and "over 80: (1, 1)" in lines[0]
    assert "0:1" in lines[1]


def test_hub_2_regions_do_not_overlap_at_thirteen_rings_and_match_the_kernels_constants():
    from pathlib import Path

    import types
    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep

    here = Path(qstep.__file__).parent
    c = ml.cpp_constants(here / "kernels/qc_common.h", here / "b1/unified_kernels/qsa_rows.hpp")
    qh = dict(qstep.QH)
    for py, cpp in (("PART", "QH_PART"), ("GATE", "QH_GATE"), ("RES", "QH_RES"), ("XG", "QH_XG"), ("OUTP", "QH_OUTP"), ("OUT", "QH_OUT"), ("XIN", "QH_XIN"), ("XQ", "QH_XQ"),
                    ("SLOT", "QS_SLOT"), ("SS", "QS_SS"), ("GATEF", "QS_GATEF"), ("ONES", "QS_ONES"), ("W", "QS_W"), ("CS", "QS_CS"), ("TMP", "QS_TMP"), ("RING", "QS_RING")):
        assert qh[py] == c[cpp], f"{py}: the Python layout {qh[py]} against the kernels' {cpp} {c[cpp]}"
    assert c["U_RING"] == qh["RING"]
    for n in (12, 13):
        regions = ml.region_map(qh, n)
        assert ml.overlaps(regions) == [], regions
        assert regions[-1][2] == qh["RING"] + n * 4096 <= osh.HUB_BYTES == c["U_RANGE"]
    assert ml.overlaps([("a", 0, 10), ("b", 5, 20)]) == [("a", "b")]
    text = "\n".join(ml.layout_lines(qh, c))
    assert "12 rings: region" in text and "13 rings: region" in text and "raw-key area (H_RAW)" in text


def test_streamer_lines_name_each_item_and_the_hybrids_choose_the_strip_by_slot():
    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep

    qc = {"Q": 0, "ONES": 4096, "MASK": 8192, "SCORES": 12288, "ACT": 16384}
    memory = np.zeros(32768, np.uint8)
    bad = np.array([np.inf], np.float32).view(np.uint8)
    partial = bytes(np.concatenate([bad, np.zeros(8188, np.uint8)]))
    lines = ml.streamer_lines(1, 20, lambda off, n: bytes(memory[off : off + n]), partial, qc)
    assert len(lines) == 1 and "chip 1 core 20" in lines[0]
    for name in ("Q finite", "ONES finite", "MASK finite", "SCORES finite", "ACT finite", "partial sent to the hub NOT FINITE (1 of 2048)"):
        assert name in lines[0], name
    assert "self.strip_for.get(q, self.layers[q])" in inspect.getsource(qstep.QsaStep.pieces)
    src = inspect.getsource(ml.install)
    assert 'control_q, step.strip_for = 11, {11: MTP_LAYER}' in src and "step.strip_for = {q: step.layers[11]}" in src


def test_act_line_names_the_bad_rank_and_the_slot_and_strip_lines_read_back():
    import types

    x = np.zeros(2560, np.float32)
    x[640:1280] = np.inf
    raw = (x.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    assert "not finite per rank slice [0, 640, 0, 0]" in ml.act_line(raw)
    memory = {}
    step = types.SimpleNamespace(geo=types.SimpleNamespace(device_ids=[0, 1]), peek=lambda d, off, n, dtype: np.frombuffer(bytes(n), dtype))
    lines = ml.ring_lines(step, 12, "x")
    assert len(lines) == 2 and "nonzero bytes 0 of 4096" in lines[0]


def test_the_maximum_subtracted_order_is_the_softmax_where_the_plain_exp_overflows():
    from models.demos.blackhole.qwen38_flash_next.persistent import qsa_maxsub as qm

    rng = np.random.default_rng(3)
    rows, heads = 61, 6
    q = rng.standard_normal((heads, 256)).astype(np.float32)
    k = rng.standard_normal((rows, 256)).astype(np.float32)
    v = rng.standard_normal((rows, 256)).astype(np.float32)
    k[::7] *= 3.0  # a spread of hundreds in the logits, as the MTP layer's (160 .. 767)
    q *= 12.0
    streamers = [list(range(i, rows, 5)) for i in range(5)] + [[]]
    s = (q.astype(np.float64) @ k.astype(np.float64).T)
    assert s.max() - s.min() > 100 and s.max() > 88, "the case must overflow fp32's exp"
    plain, x_plain = qm.attention(q, k, v, streamers, maxsub=False)
    assert not np.isfinite(plain).all()
    got, x = qm.attention(q, k, v, streamers)
    assert x.max() <= 0.0, "the exponents the device takes are at most zero"
    e = np.exp(s - s.max(1, keepdims=True))
    want = (e / e.sum(1, keepdims=True)) @ v.astype(np.float64)
    assert np.isfinite(got).all() and ml.rms_rel(got, want) < 1e-4
    one, _ = qm.attention(q, k[:1], v[:1], [[0]])
    assert ml.rms_rel(one, v[:1].repeat(heads, 0)) < 1e-6, "one row: the softmax is one whatever the score"


def _strip_maxsub(text: str) -> str:
    """The text as the preprocessor gives it with PD_QSA_MAXSUB undefined: its blocks (nested conditionals counted) removed."""

    import re
    # The optional vision branch has a plain-text else arm.
    text = re.sub(r"(?ms)^#ifdef PD_ROPE_SHIFT\n(?:(?!^#else|^#endif).)*(?:^#else\n(.*?))?^#endif\n", r"\1", text)
    out, depth = [], 0
    for line in text.splitlines(keepends=True):
        word = line.strip()
        if depth:
            depth += word.startswith(("#if", "#ifdef", "#ifndef")) - word.startswith("#endif")
            continue
        if word == "#ifdef PD_QSA_MAXSUB":
            depth = 1
            continue
        out.append(line)
    assert depth == 0
    return "".join(out)


def test_the_backbone_kernels_are_unchanged_without_pd_qsa_maxsub():
    """Match the verified backbone sources without requiring the development repository."""
    import hashlib
    from pathlib import Path

    expected = {
        "b1/unified_kernels/qsa_streamer.hpp": "b5b467548491ed87c8cb241b973155a4306e9c473c9d72ddb11216157cb0746e",
        "b1/unified_kernels/qsa_hub.hpp": "b7b5bd1923cd0623c2e2c152538ac1796458fc5680b1e065c73e2b818144493c",
        "kernels/qc_hub_dm.cpp": "6e49f343b188d06c8f2f040760e85c311ae0b310cd0e271dd57ee45674780447",
        "kernels/qc_common.h": "a6e71e5dce8bd3c16622adfcaacd5be5d038e09a2c90981554eed1a527f83c59",
    }
    for name, digest in expected.items():
        text = (Path(ml.__file__).parent / name).read_text()
        assert "PD_QSA_MAXSUB" in text, name
        assert hashlib.sha256(_strip_maxsub(text).encode()).hexdigest() == digest, name


def test_the_draft_program_is_a_union_of_its_own_and_the_backbones_is_untouched(monkeypatch):
    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import layer_route as lr

    built = []
    monkeypatch.setattr(lr.op, "Union", lambda templates, **kw: built.append(kw) or types.SimpleNamespace(relay=[], **kw))
    gdn = types.SimpleNamespace(union="backbone", hold="", out_hub=False)
    att = types.SimpleNamespace(union="backbone", hold="")
    route = lr.LayerRoute.__new__(lr.LayerRoute)
    route.gdn, route.attention, route.split_links, route.templates = gdn, att, False, ["t"]
    route.union, route.union_maxsub = types.SimpleNamespace(relay=[("PD_QSA_RELAY", "1")]), None
    with route.draft():
        assert gdn.union is att.union is route.union_maxsub and route.union_maxsub.relay == [("PD_QSA_RELAY", "1")]
    assert gdn.union == att.union == "backbone"
    assert built[0]["qsa_defines"] == (("PD_QSA_MAXSUB", "1"),) and built[0]["donor"] is route.union
    with route.draft():
        pass
    assert len(built) == 1, "one program, built the first time"
    with pytest.raises(RuntimeError):
        with route.draft():
            raise RuntimeError("x")
    assert att.union == "backbone"


def test_the_mtp_layer_forward_runs_in_the_draft_program_and_maxsub_lines_name_what_they_see():
    import types

    entered = []

    class Route:
        def draft(self):
            import contextlib

            @contextlib.contextmanager
            def ctx():
                entered.append("in")
                yield
                entered.append("out")

            return ctx()

    layer = types.SimpleNamespace(forward_decode=lambda *a, **k: entered.append("forward") or "result")
    ml.draft_program(layer, Route())
    assert layer.forward_decode(1) == "result" and entered == ["in", "forward", "out"]

    qh = {"RING": 503808, "STAMP": 256}
    size = 600000
    memory = [np.zeros(size, np.uint8) for _ in range(2)]
    maxs = qh["RING"] + 13 * 4096
    for d, top in enumerate(([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [10.0, 20.0, 30.0, 40.0, 50.0, 60.0])):
        slots = np.full((40, 16), -3.0e38, np.float32)
        slots[3, :6] = top
        memory[d][maxs : maxs + 2560] = np.frombuffer(slots.tobytes(), np.uint8)
        tiles = np.zeros((6, 32), np.uint16)
        up = np.array(top, np.float32) + (0.0 if d == 0 else 5.0)
        tiles[:, 0] = ((-up).view(np.uint32) >> 16).astype(np.uint16)
        memory[d][maxs + 2560 : maxs + 2560 + 384] = np.frombuffer(tiles.tobytes(), np.uint8)
        memory[d][256 + 4 * 27 : 256 + 4 * 31] = np.frombuffer(np.array([1, 80, 40, 1], np.uint32).tobytes(), np.uint8)
    rec = {"logit_head_max": [[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]] * 2}
    lines = ml.maxsub_lines(lambda d, off, n: bytes(memory[d][off : off + n]), [0, 1], rec, qh)
    text = "\n".join(lines)
    assert "phase entered 1, DONE 0 last seen 80 of 40, shift sent 1; 1 of 40 cores reported" in text
    assert lines[1].count("FIRST DIVERGENCE") == 0 and "largest exponent after the subtraction 0" in lines[1]
    assert "FIRST DIVERGENCE at maxsub.M" in lines[3], "a shift 5 above the maximum is flagged only past the allowed gap"


def test_the_mtp_launch_hook_waits_for_the_device_under_the_timeout_before_the_check(monkeypatch, capsys):
    """A launch that never finishes must stop the run: the hook synchronizes under ``backend.timeout`` (oneshot.guarded exits 3) before any check reads the chips."""

    from models.demos.blackhole.qwen38_flash_next.persistent import mtp_launch as ml
    import types
    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    order = []
    import ttnn

    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: order.append(("wait", mesh)))
    backend = types.SimpleNamespace(mesh="mesh", timeout=20.0)
    hook = ml.watched(backend, lambda q, p, state: order.append(("check", q, p)))
    hook(12, 3, None)
    assert [o[0] for o in order] == ["wait", "check"] and order[0][1] == "mesh"
    assert "launch 1 queued" in capsys.readouterr().out
    ml.watched(backend)(12, 4, None)  # no check: the wait alone
    assert [o[0] for o in order] == ["wait", "check", "wait"]
    src = Path(ml.__file__).read_text()
    assert "check=watched(backend, check)" in src
    streamer = (Path(ml.__file__).parent / "b1/unified_kernels/qsa_streamer.hpp").read_text()
    assert "R_SHIFT_FLAG) = 0" not in streamer, "the compute kernel runs on three threads: none of them may clear the shift flag the others wait on"


def test_the_hang_lines_name_the_last_stamp_and_the_cores_that_stopped():
    from models.demos.blackhole.qwen38_flash_next.persistent import mtp_launch as ml

    hub = np.zeros(31, np.uint32)
    hub[:11] = 1000 + 10 * np.arange(11)  # w0..w10 written: GO_ATTN is out, the hub waits for the maxima
    hub[11:17] = 500  # left from an earlier launch
    hub[27:31] = (1, 39, 40, 0)
    cores = {}
    for j in range(40):
        s = np.zeros(1300, np.uint32)
        s[0], s[64], s[65], s[69] = 6, 1005, 1050, 3
        cores[("s", j)] = s
    stuck = cores[("s", 7)]
    stuck[96], stuck[68], stuck[69] = 0x80000101, 1, 1 | (1 << 8)

    def read(d, noc, addr, n):
        src = hub if noc == "ctrl" else cores[noc]
        off = addr - 4096 - (256 if noc == "ctrl" else 0)
        return src.tobytes()[off : off + n]

    lines = ml.hang_lines(read, [0], "ctrl", [("s", j) for j in range(40)], 4096, route=lambda d: np.arange(1, 33, dtype=np.uint32), route_names=["a"] * 28)
    assert len(lines) == 4 and all(l.startswith("HANG ") for l in lines)
    assert "last stamp w10" in lines[0] and "the maxima" in lines[0] and "DONE 0 seen 39 of 40" in lines[0]
    assert "core 7: flag 0x80000101, compute 1, writer 1" in lines[3] and "writer progress {1: 1, 3: 39}" in lines[2]


def test_the_maxsub_transfers_keep_the_offset_within_64_bytes():
    """A NoC write whose source and destination differ in their offset within 64 bytes does not land where it is sent (the shift flag at 232 from the
    hub's scratch word at 64 never arrived): every PD_QSA_MAXSUB transfer is 64-byte aligned at both ends."""

    from models.demos.blackhole.qwen38_flash_next.persistent import mtp_launch as ml

    from pathlib import Path

    k = ml.cpp_constants(Path(ml.__file__).parent / "kernels/qc_common.h")
    for name in ("QH_SCRATCH", "QC_SHIFT_FLAG", "QC_MAXOUT", "QH_MAXS", "QH_SHIFT"):
        assert k[name] % 64 == 0, name
    assert k["QC_Q"] + 55 * 64 == k["QC_SHIFT_FLAG"] and k["QC_MAXOUT"] + 64 <= k["QC_ONES"] and k["QH_SHIFT"] == k["QH_MAXS"] + 40 * 64
    for rel in ("b1/unified_kernels/qsa_hub.hpp", "kernels/qc_hub_dm.cpp", "b1/unified_kernels/qsa_streamer.hpp"):
        assert "QH_MAXS + j * 64" in (Path(ml.__file__).parent / rel).read_text(), rel


def test_bf16_scores_form_of_the_attention():
    """The eager form (scores rounded to BF16 before the maximum) equals the exact softmax on one row and on small logits to the rounding,
    and moves the result by several percent at the draft layer's logits (hundreds), where a BF16 step is 2 to 4."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qsa_ref as ref

    rng = np.random.default_rng(0)
    kv = rng.standard_normal((24, 512))
    q = rng.standard_normal((6, 256))
    one = np.array([3])
    assert np.allclose(ref.attention_bf16_scores(q, kv, one), ref.attention(q, kv, one))
    rows = np.arange(24)
    small = ref.compare(ref.attention_bf16_scores(q, kv, rows), ref.attention(q, kv, rows))
    assert small < 2e-2, small
    # logits of several hundred with near-ties: every key near the query's direction, as the draft layer's gains of 3.7 give
    k = 6.2 * q[0] / np.linalg.norm(q[0]) * 16.0 + 0.6 * rng.standard_normal((24, 256))
    kv[:, 256:] = k
    qq = np.tile(q[0] / np.linalg.norm(q[0]) * 16.0 * 6.2, (6, 1))
    logits = qq @ k.T / 16.0
    assert 256 < logits.min() and logits.max() < 1024, (logits.min(), logits.max())
    big = ref.compare(ref.attention_bf16_scores(qq, kv, rows), ref.attention(qq, kv, rows))
    assert big > 0.05, big


# ---- stage D2: the launch's time alone, the input fusion's reference lines
def test_timed_repeats_takes_the_median_batch_and_compares_every_read():
    log, now = [], [0.0]
    outputs = iter([b"a"] * 100)

    def launch():
        log.append("launch")
        now[0] += 100e-6  # a launch costs 100 us on this clock

    def guard_of(what):
        log.append("arm")
        return lambda: log.append("off")

    r = ml.timed_repeats(launch, lambda: next(outputs), lambda: log.append("sync"), guard_of, repeats=10, batches=3, warm=2, checks=2, clock=lambda: now[0])
    assert r["us"] == pytest.approx(100.0) and r["eq"] and r["differing"] == 0
    assert r["launches"] == 1 + 2 + 2 + 10 and r["compared"] == 1 + 2 + 3 and r["batches"] == 3 and len(r["per"]) == 3
    assert log.count("launch") == 14 and log.count("arm") == log.count("off") == 1 + 2 + 1 + 3
    # a timed batch is armed before its first launch and has one wait, at its end: nothing of the watchdog's is inside the timed span
    assert log[-6:] == ["arm", "launch", "launch", "launch", "sync", "off"]
    assert ml.kt_line("mtp_launch", r["us"], r["eq"]) == "KT part=mtp_launch us=100.0 eq=yes"


def test_timed_repeats_says_no_when_a_repeat_differs_and_refuses_no_repeats():
    outs = iter([b"a", b"a", b"b", b"a", b"a"])
    r = ml.timed_repeats(lambda: None, lambda: next(outs), lambda: None, lambda what: (lambda: None), repeats=4, batches=2, warm=0, checks=2)
    assert not r["eq"] and r["differing"] == 1
    assert ml.kt_line("mtp_launch", 12.34, False) == "KT part=mtp_launch us=12.3 eq=no"
    with pytest.raises(ValueError):
        ml.timed_repeats(lambda: None, lambda: b"", lambda: None, lambda what: (lambda: None), repeats=0)
    many = ml.timed_repeats(lambda: None, lambda: b"", lambda: None, lambda what: (lambda: None), repeats=3, batches=10, warm=0, checks=0)
    assert many["batches"] == 3  # never an empty batch


def test_the_guard_disarms_and_a_wait_past_the_timeout_prints_watchdog_and_exits_3(monkeypatch, capsys):
    import os
    import threading
    import types

    backend = types.SimpleNamespace(mesh="mesh", timeout=30.0)
    off = ml.guard(backend, "a batch")
    off()  # in time: nothing printed, no exit
    assert "WATCHDOG" not in capsys.readouterr().out
    gone = threading.Event()
    codes = []
    monkeypatch.setattr(ml, "hang_dump", lambda b: ["HANG qsa hub chip 0: a line"])
    monkeypatch.setattr(os, "_exit", lambda code: (codes.append(code), gone.set()))
    backend.timeout = 0.05
    off = ml.guard(backend, "timed batch 1 of 10 (20 launches)")
    assert gone.wait(5.0)
    off()
    out = capsys.readouterr().out
    assert codes == [3] and out.startswith("WATCHDOG: mtp_launch: timed batch 1 of 10 (20 launches) did not finish in 0 s") and "HANG qsa hub chip 0" in out


def test_time_launch_repeats_the_last_rows_launch_on_the_same_pending_arguments(monkeypatch):
    import types

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.layer import MTP_LAYER

    calls = []

    class Route:
        pending = None

        def launch(self, layer, attention_hidden, injection, rin):
            calls.append((layer, self.pending, attention_hidden, injection, rin))
            self.pending = None
            return "residual"

    ar = Route()
    backend = types.SimpleNamespace(mesh="mesh", timeout=5.0, installed=types.SimpleNamespace(one=types.SimpleNamespace(residual="res"), step=types.SimpleNamespace(reset=lambda: None),
                                                                                              layer_route=types.SimpleNamespace(attention=ar)))
    monkeypatch.setattr(ml, "install", lambda b: 12)
    monkeypatch.setattr(ml, "prime", lambda b, g: None)
    monkeypatch.setattr(ml, "ProbeMtp", lambda b, launch: "ops")
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(osh, "download_sharded", lambda t: np.zeros(4, np.float32))

    class Drafter:
        def __init__(self, ops, rows):
            pass

        def start(self, prompt, finals, first):
            ar.pending = None
            ar.launch(3, "h", None, None)  # a backbone layer's route: passed through
            for p in range(len(prompt)):
                ar.pending = (12, p, "cache", "keys", "block")
                assert ar.launch(MTP_LAYER, "out", "inj", "rin") == "residual"

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(ml.mtp_drafts, "MtpDrafter", Drafter)
    greedy = types.SimpleNamespace(prompt=list(range(10)), finals=[None] * 10)
    lines = ml.time_launch(backend, greedy, rows=3, repeats=6, batches=2, warm=1, checks=1, parts=False)
    assert lines[1].startswith("KT part=mtp_launch us=") and lines[1].endswith("eq=yes") and "position 2" in lines[0] and "6 repeats in 2 batches" in lines[0]
    assert "UNTRACED" in lines[0] and len(lines) == 2
    mtp = [c for c in calls if c != "closed" and c[0] == MTP_LAYER]
    assert len(mtp) == 3 + 1 + 1 + 6 and all(c == (MTP_LAYER, (12, 2, "cache", "keys", "block"), "out", "inj", "rin") for c in mtp[2:])
    assert calls[-1] == "closed" and "launch" not in vars(ar)  # the hook is taken off again
    assert "closes a block" not in lines[0] and "closes a block" in ml.time_launch(backend, greedy, rows=4, repeats=2, batches=1, warm=0, checks=0, parts=False)[0]
    with pytest.raises(ValueError):
        ml.time_launch(backend, greedy, rows=10)


def test_fuse_summary_prints_the_kt_lines_and_names_the_device_ops_lines():
    rows = [{"position": 0, "token": 7, "us": [900.0, 1100.0], "same": True, "rms": {"chain": 1e-3, "exact": 3e-3}, "bits": {"chain": (10000, 10240), "exact": (9000, 10240)},
             "rms_exact": 2e-3},
            {"position": 1, "token": 8, "us": [1000.0, 1000.0], "same": True, "rms": {"chain": 4e-3, "exact": 5e-3}, "bits": {"chain": (10240, 10240), "exact": (9000, 10240)},
             "rms_exact": 5e-3}]
    lines = ml.fuse_summary(rows)
    assert any("the device op's own lines are KT part=mtp_norm and KT part=mtp_fuse" in line for line in lines) and "exact scaler rms_rel 0.003, 9000/10240" in lines[0]
    assert lines[-2].startswith("KT part=mtp_fuse_eager us=1000.0 eq=yes pairs=2")
    assert lines[-1].startswith("KT part=mtp_fuse_model scaler=chain rms_rel_max=0.004 at_position=1 bit_equal=20240/20480 eq=no exact_rms_rel_max=0.005")
    rows[0]["same"] = False
    assert " eq=no " in ml.fuse_summary(rows)[-2]
    for r in rows:
        r["rms"]["exact"] = 1e-4  # the model nearer the eager mixer is the one reported
    assert ml.fuse_summary(rows)[-1].startswith("KT part=mtp_fuse_model scaler=exact rms_rel_max=0.0001")
    assert "nothing compared" in ml.fuse_summary([])[0]
    assert not any(line.startswith("KT part=mtp_fuse ") for line in lines)  # no line claims a device op that does not exist


def test_fuse_check_runs_the_eager_mixer_in_the_room_and_compares_the_host_model(monkeypatch):
    import contextlib
    import types

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import reference as fr

    g = np.random.default_rng(3)
    w = fr.weights(1.0 + fr.bf16(g.normal(0, 0.1, fr.HIDDEN).astype(np.float32)), 1.0 + fr.bf16(g.normal(0, 0.1, (4, fr.HIDDEN)).astype(np.float32)),
                   fr.bf16(g.normal(0, 0.02, (fr.HIDDEN, fr.HIDDEN)).astype(np.float32)), fr.bf16(g.normal(0, 0.02, (fr.HIDDEN, fr.HIDDEN)).astype(np.float32)))
    embeddings = fr.bf16(g.normal(0, 0.05, (8, fr.HIDDEN)).astype(np.float32))
    finals = fr.bf16(g.normal(0, 3.0, (8, 4, fr.HIDDEN)).astype(np.float32))
    events = []

    class Ops:
        input_mixer = staticmethod(lambda e, h: (events.append("mix"), fr.fuse(e, h, w))[1])  # the "device" is the chain-scaler model itself

        def root(self, final):
            return np.asarray(final)

        def _embed(self, token):
            return embeddings[token]

        def _host(self, t):
            return np.asarray(t, np.float32).reshape(-1)

        @contextlib.contextmanager
        def _room(self):
            events.append("room in")
            yield
            events.append("room out")

        def release(self, *t):
            events.append("release")

    monkeypatch.setattr(ml, "ProbeMtp", lambda backend, launch: Ops())
    monkeypatch.setattr(ml, "mixer_weights", lambda mixer: w)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)
    greedy = types.SimpleNamespace(prompt=[0, 1, 2, 3], finals=list(finals))
    lines = ml.fuse_check(types.SimpleNamespace(mesh="mesh"), greedy, pairs=8, repeats=3)
    assert sum(line.startswith("mtp_launch: D2 pair") for line in lines) == 3  # a prompt of four tokens has three (next token, residual) pairs
    assert events[:6] == ["room in", "mix", "mix", "mix", "room out", "release"]
    assert f"KT part=mtp_fuse_model scaler=chain rms_rel_max=0 at_position=0 bit_equal={3 * 10240}/{3 * 10240} eq=yes" in lines[-1]
    assert lines[-2].startswith("KT part=mtp_fuse_eager us=") and " eq=yes pairs=3" in lines[-2]


def test_the_d2_modes_refuse_without_the_opt_in_and_time_after_the_eager_check(tmp_path):
    from pathlib import Path

    for mode in ("d1t", "d2"):
        with pytest.raises(SystemExit):
            ml.main([mode, "--greedy", str(tmp_path / "g.npz"), "--out", str(tmp_path)])
    src = Path(ml.__file__).read_text()
    body = src[src.index('if a.mode in ("d1t", "d2"):') : src.index('if a.mode == "d1b":')]
    assert body.index("fuse_check(") < body.index("time_launch(")  # the eager programs run on the build as served, before the install


def test_proj_summary_says_eq_only_when_every_element_is_the_eager_linears_and_the_repeats_agree():
    row = lambda name, e, h, same=True: {"position": 0, "row": name, "us": 50.0, "same": same, "bits": {"fc_embedding": (e, 2560), "fc_hidden": (h, 2560)},  # noqa: E731
                                         "rms": {"fc_embedding": 0.0 if e == 2560 else 1e-3, "fc_hidden": 0.0 if h == 2560 else 2e-3},
                                         "model": {"fc_embedding": 1e-3, "fc_hidden": 1e-3}}
    lines = ml.proj_summary([row("embedding", 2560, 2560), row("branch 0", 2560, 2560)])
    assert lines[-1].startswith("KT part=mtp_fuse_proj us=50.0 eq=yes rows=2 bit_equal=10240/10240 rms_rel_max=0 ") and "not the whole fusion" in lines[-1]
    assert "row branch 0: fc_embedding 2560/2560 elements bit-equal" in lines[1]
    assert ml.proj_summary([row("embedding", 2560, 2500)])[-1].startswith("KT part=mtp_fuse_proj us=50.0 eq=no rows=1 bit_equal=5060/5120 rms_rel_max=0.002")
    assert " eq=no " in ml.proj_summary([row("embedding", 2560, 2560, same=False)])[-1]
    assert "nothing compared" in ml.proj_summary([])[0]


def test_the_projection_launch_is_d2s_last_step_and_its_failure_is_a_line_not_the_runs_end():
    from pathlib import Path

    src = Path(ml.__file__).read_text()
    body = src[src.index('if a.mode in ("d1t", "d2"):') : src.index('if a.mode == "d1b":')]
    assert body.index("fuse_check(") < body.index("time_launch(") < body.index("proj_check(") and "D2 PROJ failed" in body
    check = src[src.index("def proj_check(") : src.index("def main(")]
    assert check.index("f.launch(t)") < check.index("with ops._room():")  # the launches outside the room, the eager linears inside it
    assert check.count("guard(backend") == 3  # every device wait after a launch is under the watchdog


def test_the_kernel_lines_take_the_slowest_chips_route_hub_span_from_the_stamps():
    mhz = [1.0, 2.0]  # ticks a microsecond
    qsa = [np.array([100, 130, 160, 0, 0], np.uint32), np.array([50, 90, 170, 0, 0], np.uint32)]
    route = [np.array([90, 150, 290, 0], np.uint32), np.array([40, 100, 300, 20], np.uint32)]  # chip 1's word 3 is an older launch's
    lines = ml.kernel_lines(qsa, route, mhz, ["start", "u out", "residual", "x"])
    assert lines[-1].startswith("KT part=mtp_launch_kernel us=200.0 qsa_us=60.0 chip=0 last=residual")
    assert "chip 0 200.0 us (w2)" in lines[0] and "chip 1 130.0 us (w2)" in lines[0] and "chip 1 60.0 us (w2)" in lines[0]
    assert lines[1].endswith("u out 60.0, residual 140.0") and lines[2].endswith("w1 30.0, w2 30.0")
    assert ml.span_us(np.array([0xFFFFFFF0, 0x10], np.uint32), 1.0) == (32.0, 1)  # the clock word wraps


def test_launch_parts_times_the_build_without_queueing_then_the_recorded_launch_then_a_trace(monkeypatch):
    import types

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent import bench, oneshot as osh, qstep

    log = []
    monkeypatch.setattr(ttnn, "generic_op", lambda tensors, program: log.append(("launch", program)), raising=False)
    monkeypatch.setattr(ttnn, "begin_trace_capture", lambda mesh, cq_id=0: log.append("capture") or 7, raising=False)
    monkeypatch.setattr(ttnn, "end_trace_capture", lambda mesh, t, cq_id=0: log.append("captured"), raising=False)
    monkeypatch.setattr(ttnn, "execute_trace", lambda mesh, t, cq_id=0, blocking=False: log.append(("replay", t, blocking)), raising=False)
    monkeypatch.setattr(ttnn, "release_trace", lambda mesh, t: log.append("released"), raising=False)
    monkeypatch.setattr(qstep, "read", lambda dev, noc, addr, n: np.array([10, 20, 30] + [0] * 21, np.uint32).tobytes())
    monkeypatch.setattr(bench, "wall_clock_mhz", lambda dev, x, y: 1.0)
    one = types.SimpleNamespace(peek=lambda dev, off, n, dtype: np.array([5, 15, 45] + [0] * 29, np.uint32))
    step = types.SimpleNamespace(geo=types.SimpleNamespace(ctrl_noc=(1, 2), device_ids=[0, 1]), base=4096, reset=lambda keep_rings: log.append("reset"))
    backend = types.SimpleNamespace(mesh="mesh", installed=types.SimpleNamespace(one=one, step=step))

    def again():  # the walk's launch: builds, then generic_op
        log.append("build")
        ttnn.generic_op(["t"], "program")

    lines = ml.launch_parts(backend, again, lambda: log.append("sync"), lambda: b"x", lambda what: (lambda: None), repeats=4, batches=2, builds=3, refreshes=2)
    kt = [line.split(" us=")[0] for line in lines if line.startswith("KT ")]
    assert kt == ["KT part=mtp_launch_build", "KT part=mtp_launch_dispatch", "KT part=mtp_launch_kernel", "KT part=mtp_launch_refresh", "KT part=mtp_launch_bare"]
    first_launch = log.index(("launch", "program"))
    assert log[:4] == ["build"] * 4 and first_launch > 4  # the builds queue nothing
    assert log.count(("launch", "program")) == 5 + 4 + 1 and log.count(("replay", 7, False)) == 5 + 4 and log[-1] == "released"
    assert "mode=traced" in lines[-1] and "KT part=mtp_launch_kernel us=40.0 qsa_us=20.0" in "\n".join(lines) and log.count("reset") == 2
    assert ttnn.generic_op(["t"], "p") is None and log[-1] == ("launch", "p")  # generic_op is put back
    monkeypatch.setattr(ttnn, "begin_trace_capture", lambda mesh, cq_id=0: (_ for _ in ()).throw(RuntimeError("no trace region")), raising=False)
    lines = ml.launch_parts(backend, again, lambda: None, lambda: b"x", lambda what: (lambda: None), repeats=2, batches=1, builds=1, refreshes=1)
    assert "trace failed" in lines[-2] and lines[-1].startswith("KT part=mtp_launch_bare us=") and lines[-1].endswith("mode=untraced")


# ---- the device op mtp_fuse in d2 (fuse_op_check) and the kernel timer's stale stamps
def test_the_kernel_lines_read_only_the_stamps_this_launch_kind_writes():
    names = ["start", "u out", "residual"]
    # words 3 and 4 are another launch kind's, written 3e9 ticks ago (more than half the clock word's period): they read as LATER than word 2
    old = (1300 - 3_000_000_000) % (1 << 32)
    route = [np.array([1000, 1100, 1300, old, old + 100], np.uint32)]
    qsa = [np.array([900, 950, 0], np.uint32)]
    lines = ml.kernel_lines(qsa, route, [1.0], names)
    assert lines[-1].startswith("KT part=mtp_launch_kernel us=300.0 qsa_us=50.0 chip=0 last=residual")
    assert lines[1].endswith("u out 100.0, residual 200.0")
    assert ml.kernel_lines(qsa, route, [1.0])[-1].startswith("KT part=mtp_launch_kernel us=1294967696.0")  # without the names every word is taken


def test_the_guard_prints_the_dump_it_is_given(monkeypatch, capsys):
    import os
    import threading
    import types

    gone, codes = threading.Event(), []
    monkeypatch.setattr(ml, "hang_dump", lambda b: ["HANG qsa hub chip 0: not this one"])
    monkeypatch.setattr(os, "_exit", lambda code: (codes.append(code), gone.set()))
    off = ml.guard(types.SimpleNamespace(mesh="mesh", timeout=0.05), "mtp_fuse (norm), the first launch of pair 0", dump=lambda: ["HANG mtp_fuse hub chip 0: a line"])
    assert gone.wait(5.0)
    off()
    out = capsys.readouterr().out
    assert codes == [3] and "HANG mtp_fuse hub chip 0: a line" in out and "qsa hub" not in out


def test_fuse_op_summary_prints_the_norm_and_the_fuse_lines_with_the_gate():
    rec = lambda part, rms, bits, same=True, level=5e-3: {"part": part, "position": 0, "us": 80.0, "same": same, "bits": bits, "rms": rms,  # noqa: E731
                                                         "model": {"chain/op": 1e-4, "exact/op": 2e-3}, "model_ref": level, "eager_us": 670.0}
    lines = ml.fuse_op_summary([rec("norm", 0.0, (12800, 12800)), rec("fuse", 2e-3, (9000, 10240))], {"traced_us": 60.0, "traced_same": True, "build_us": 900.0})
    norm, fuse = [line for line in lines if line.startswith("KT part=")]
    assert norm.startswith("KT part=mtp_norm us=80.0 eq=yes pairs=1 rms_rel=0 bit_equal=12800/12800 same=yes gate=pass model=chain/op")
    assert fuse.startswith("KT part=mtp_fuse us=80.0 eq=no pairs=1 rms_rel=0.002 bit_equal=9000/10240 same=yes gate=pass model=chain/op model_rms_rel=0.0001 model_vs_eager=0.005 "
                           "eager_us=670.0 traced_us=60.0 traced_same=yes build_us=900.0")
    assert " gate=FAIL " in ml.fuse_op_summary([rec("fuse", 7e-3, (0, 10240))])[-1]  # past 1.1 x 0.005 + 0.001
    assert " gate=FAIL " in ml.fuse_op_summary([rec("fuse", 1e-3, (0, 10240), same=False)])[-1]  # repeats that differ
    assert " gate=FAIL " in ml.fuse_op_summary([rec("fuse", float("nan"), (0, 10240))])[-1]
    only = ml.fuse_op_summary([rec("norm", 0.0, (1, 1))], {"traced_error": "RuntimeError: no"})
    assert any("no mtp_fuse launches" in line for line in only) and only[-1].endswith("no traced figure")


def test_the_device_op_is_d2s_last_step_under_its_own_watchdog_dump():
    from pathlib import Path

    src = Path(ml.__file__).read_text()
    body = src[src.index('if a.mode in ("d1t", "d2"):') : src.index('if a.mode == "d1b":')]
    assert body.index("fuse_check(") < body.index("time_launch(") < body.index("proj_check(") < body.index("fuse_op_check(") and "D2 FUSE failed" in body
    assert "keep=kept, keep_pairs=a.fuse" in body
    check = src[src.index("def fuse_op_check(") : src.index("def proj_summary(")]
    assert check.count("guard(backend") == 3 and check.count("dump=f.hang_lines") == 3  # every wait after a launch, with the op's own HANG lines
    assert "_room()" not in check  # the op needs no L1 loan: the eager references are taken by fuse_check, before
    assert check.index('("norm", True), ("fuse", False)') < check.index("ttnn.generic_op(tensors, program)")  # the norms alone on every pair first
    assert check.index("the first launch is queued") < check.index("ttnn.generic_op(tensors, program)") < check.index("the first launch came back")
    assert check.index("begin_trace_capture") > check.index("build_us")  # the trace is the last thing a run does
    keep = src[src.index("def fuse_check(") : src.index("def eager_norms(")]
    assert keep.index("with ops._room():") < keep.index("eager_norms(ops.input_mixer")  # the eager norms run inside the room too


def test_fuse_check_keeps_the_references_of_the_first_pairs(monkeypatch):
    import contextlib
    import types

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import reference as fr

    g = np.random.default_rng(4)
    w = fr.weights(1.0 + fr.bf16(g.normal(0, 0.1, fr.HIDDEN).astype(np.float32)), 1.0 + fr.bf16(g.normal(0, 0.1, (4, fr.HIDDEN)).astype(np.float32)),
                   fr.bf16(g.normal(0, 0.02, (fr.HIDDEN, fr.HIDDEN)).astype(np.float32)), fr.bf16(g.normal(0, 0.02, (fr.HIDDEN, fr.HIDDEN)).astype(np.float32)))
    embeddings = fr.bf16(g.normal(0, 0.05, (4, fr.HIDDEN)).astype(np.float32))
    finals = fr.bf16(g.normal(0, 3.0, (4, 4, fr.HIDDEN)).astype(np.float32))

    class Ops:
        input_mixer = staticmethod(lambda e, h: fr.fuse(e, h, w))
        root = staticmethod(np.asarray)
        _embed = staticmethod(lambda token: embeddings[token])
        _host = staticmethod(lambda t: np.asarray(t, np.float32).reshape(-1))
        _room = staticmethod(contextlib.nullcontext)
        release = staticmethod(lambda *t: None)

    monkeypatch.setattr(ml, "ProbeMtp", lambda backend, launch: Ops())
    monkeypatch.setattr(ml, "mixer_weights", lambda mixer: w)
    monkeypatch.setattr(ml, "eager_norms", lambda mixer, e, h, host: {"norm_e": fr.normalize(e, w["embedding_norm_scale"]), "norm_h": fr.normalize(h, w["hidden_norm_scale"])})
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)
    kept = []
    ml.fuse_check(types.SimpleNamespace(mesh="mesh"), types.SimpleNamespace(prompt=[0, 1, 2, 3], finals=list(finals)), pairs=8, repeats=3, keep=kept, keep_pairs=2)
    assert [k["position"] for k in kept] == [0, 1] and [k["token"] for k in kept] == [1, 2]
    assert np.array_equal(kept[1]["mixed"].reshape(4, -1), fr.fuse(embeddings[2], finals[1], w)) and kept[0]["norm_h"].shape == (4, fr.HIDDEN)
    assert np.array_equal(kept[0]["e"], embeddings[1]) and kept[0]["us"] >= 0.0
