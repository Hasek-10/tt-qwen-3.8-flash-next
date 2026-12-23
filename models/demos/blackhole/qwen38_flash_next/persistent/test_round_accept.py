# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Stage D4, S3: the device accept's host model, its kernel's text and its place in the round engine.  No device:
bin/offchip draft98 py -m pytest -q .../persistent/test_round_accept.py"""

import re
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import mtp5, round_accept as ra, rounds as rd
from models.demos.blackhole.qwen38_flash_next.persistent import test_rounds as tr

ROOT = Path(ra.__file__).resolve().parents[5]


def kt(line):
    assert line.startswith("KT ") and "part=" in line
    return dict(re.findall(r"(\w+)=(\"[^\"]*\"|\S+)", line[3:]))


def kernel_model(verify_lane0: list[int], draft_lanes: list[int], rows: int, fill: int = 0):
    """draft_accept.cpp's loop, word for word, on fp32 words (ids as their float bits)."""

    canonical = lambda bits: 0 if (bits << 1) & 0xFFFFFFFF == 0 else bits  # noqa: E731
    g, d = [ra.fp32_bits(v) for v in verify_lane0], [ra.fp32_bits(v) for v in draft_lanes]
    a = 0
    while a < rows - 1 and canonical(d[a]) == canonical(g[a]):
        a += 1
    token = g[a]
    nxt = [token if w == 0 else 0 for w in range(16)]
    emit = [d[w] if w < a else (token if w == a else ra.fp32_bits(fill)) for w in range(16)]
    as_id = lambda bits: int(np.array([bits], np.uint32).view(np.float32)[0])  # noqa: E731
    return a + 1, as_id(nxt[0]), [as_id(w) for w in emit]


def test_the_kernels_rule_is_accept_greedy_for_every_kept_count_and_every_wrong_draft():
    rng = np.random.default_rng(0)
    for rows in (2, 3, 5, 16):
        for _ in range(300):
            g = [int(v) for v in rng.integers(0, 248320, rows)]
            d = list(g[: rows - 1])
            for j in range(rows - 1):  # wrong drafts at random places: every a from 0 to rows - 1 comes up
                if rng.random() < 0.3:
                    d[j] = (d[j] + 1 + int(rng.integers(0, 1000))) % 248320
            a, nxt = mtp5.accept_greedy(d, g)
            lanes = d + [0] * (16 - len(d))
            assert kernel_model(g, lanes, rows)[:2] == (a + 1, nxt)
            assert kernel_model(g, lanes, rows)[2][: a + 1] == d[:a] + [nxt]
            assert ra.host_accept(d, g) == (a + 1, nxt, d[:a] + [nxt] + [0] * (15 - a))
    assert kernel_model([0, 7], [0] + [0] * 15, 2)[0] == 2, "token 0 is a token: +0.0 equals +0.0"
    with pytest.raises(ValueError):
        ra.host_accept([1, 2], [1, 2])


def test_the_accept_kernel_keeps_to_the_calls_it_copies():
    code = lambda p: "\n".join(line for line in (ROOT / p).read_text().splitlines() if not line.lstrip().startswith("//"))  # noqa: E731
    acc, lanes, adv = code(ra.ACCEPT_KERNEL), code(ra.LANES_KERNEL), code("models/demos/blackhole/qwen38_flash_next/ttnn/fused/position_derive/kernels/advance.cpp")
    read = "noc.async_read(row, stage, GRAIN, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = GRAIN * j});"
    assert read in acc and read.replace("(row,", "(token,") in lanes
    for out, at in (("next", "STAGE_NEXT"), ("emitted", "STAGE_EMIT")):
        assert f"noc.async_write(stage, {out}, GRAIN, {{.offset_bytes = {at}}}, {{.page_id = 0, .offset_bytes = 0}});" in acc
    # the scalar: advance.cpp's 4-byte write of word 0 from a 64-byte-aligned stage offset
    assert "noc.async_write(stage, n, SCALAR_BYTES, {.offset_bytes = STAGE_N}, {.page_id = 0, .offset_bytes = 0});" in acc
    assert "noc.async_write(stage, position, SCALAR_BYTES, {.offset_bytes = 0}, {.page_id = 0, .offset_bytes = 0});" in adv
    assert acc.index("noc.async_read_barrier();") < acc.index("while (a < ROWS - 1") < acc.index("noc.async_write(") < acc.index("noc.async_write_barrier();")
    assert acc.count("while (") == 2 and "semaphore" not in acc and "noc_async" not in acc, "two bounded loops (the drafts, a count's top bit); no wait, no flag"
    assert "STAGE_N = GRAIN * (ROWS + 3)" in acc and ra.STAGE_BYTES >= 64 * (ra.LANES_MAX + 4), "the stage holds 16 rows, the draft row and three outputs"
    assert "o_n[0] = a + 1;" in acc and "const uint32_t token = in[(GRAIN / 4) * a];" in acc


class HostFed:
    """DeviceAccept's round() from the host model (what the device must give), or a broken one."""

    def __init__(self, broken_at=None):
        self.calls, self.broken_at = 0, broken_at

    def round(self, drafts, argmaxes):
        self.calls += 1
        n, nxt, row = ra.host_accept(drafts, argmaxes)
        if self.calls == self.broken_at:
            return n, nxt + 1, row[:n]
        return n, nxt, row[:n]


def _engine(rows, greedy, accept, corrupt="4,0,2,1x,3,r"):
    toy = tr.Toy()
    return toy, rd.RoundEngine(toy, rows, rd.Oracle(greedy, rd.parse_corruption(corrupt), seed=3), greedy, rd.parse_mix("g"), log=lambda line: None, accept=accept)


@pytest.fixture(scope="module")
def greedy():
    return rd.one_row_greedy(tr.Toy(), tr.PROMPT, 120, log=lambda line: None)


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_the_engine_checks_the_device_accept_on_every_round_and_wrong_drafts_still_emit_the_decode(rows, greedy):
    accept = HostFed()
    _, e = _engine(rows, greedy, accept)
    result = e.run(96)
    groups = [r for r in result.rounds if r.kind == "group"]
    assert result.emitted == greedy.tokens[: len(result.emitted)] and accept.calls == len(groups) == e.accept_rounds
    lines = rd.gate_lines(result, rows, e)
    assert "D4 GATE PASS wrong drafts" in lines[0] and "D4 S3 GATE PASS device accept" in lines[1]
    d = kt(lines[2])
    wrong = sum(1 for r in groups if r.accepted < len(r.drafts))
    assert wrong > 0 and d == {"part": "d4_accept", "rows": str(rows), "rounds_checked": f"{len(groups)}/{len(groups)}", "wrong_rounds": str(wrong),
                               "tokens": str(len(result.emitted)), "committed_rows_equal": str(result.checked_logits),
                               "device_n_commits": f"0/{len(groups)}", "gate": "pass"}


def test_a_device_accept_that_differs_from_the_hosts_stops_the_run(greedy):
    _, e = _engine(5, greedy, HostFed(broken_at=3))
    with pytest.raises(rd.Mismatch, match="the device accept gave"):
        e.run(96)
    assert e.accept_rounds == 2


def test_the_wrong_drafts_gate_fails_when_no_round_had_one(greedy):
    _, e = _engine(3, greedy, None, corrupt="2")  # every draft right
    result = e.run(60)
    lines = rd.gate_lines(result, 3, e)
    assert len(lines) == 1 and "D4 GATE FAIL wrong drafts: 0 of" in lines[0] and "did not test them" in lines[0]


class NToy(tr.Toy):
    """Toy whose commit takes the device's n scalar and commits what IT holds (a wrong scalar commits the wrong rows)."""

    def commit(self, position, n, n_tensor=None, accepted=None, conv=False):
        self.seen = getattr(self, "seen", []) + [None if n_tensor is None else n_tensor.value]
        self.counts = getattr(self, "counts", {"layers": 0, "sliced": 0, "failed": ""})
        self.convs = getattr(self, "convs", {"layers": 0, "host": 0, "failed": ""})
        if accepted is not None:
            assert accepted.value == n - 1, "the count scalar is a = n - 1"
            self.counts["layers"] += 36
            self.convs["layers" if conv else "host"] += 36
        super().commit(position, n if n_tensor is None else n_tensor.value)

    def pick_counts(self):
        return dict(getattr(self, "counts", {"layers": 0, "sliced": 0, "failed": ""}))

    def conv_counts(self):
        return dict(getattr(self, "convs", {"layers": 0, "host": 0, "failed": ""}))


class NFed(HostFed):
    def __init__(self, off_at=None):
        super().__init__()
        self.n, self.off_at = type("Scalar", (), {"value": 0})(), off_at

    def round(self, drafts, argmaxes):
        out = super().round(drafts, argmaxes)
        self.n.value = out[0] if self.calls != self.off_at else max(1, out[0] - 1) if out[0] > 1 else 2
        self.accepted = type("Scalar", (), {"value": out[0] - 1})()
        return out


def test_the_commit_takes_the_device_accepts_scalar_and_a_wrong_one_is_caught_by_the_rows_after(greedy):
    toy, accept = NToy(), NFed()
    e = rd.RoundEngine(toy, 5, rd.Oracle(greedy, rd.parse_corruption("4,0,2,1x,3,r"), seed=3), greedy, rd.parse_mix("g"), log=lambda line: None,
                       accept=accept, device_n=True)
    result = e.run(96)
    groups = [r for r in result.rounds if r.kind == "group"]
    assert toy.seen == [r.accepted + 1 for r in groups] and e.device_commits == len(groups)
    lines = rd.gate_lines(result, 5, e)
    assert "D4 S4 GATE PASS commit with the device's n, QSA layers" in lines[2]
    assert kt(lines[3])["device_n_commits"] == f"{len(groups)}/{len(groups)}" and kt(lines[3])["gate"] == "pass"
    toy, accept = NToy(), NFed(off_at=2)  # the scalar one off on the second round: the commit keeps the wrong rows
    e = rd.RoundEngine(toy, 5, rd.Oracle(greedy, rd.parse_corruption("4,0,2,1x,3,r"), seed=3), greedy, rd.parse_mix("g"), log=lambda line: None,
                       accept=accept, device_n=True)
    with pytest.raises((rd.Mismatch, AssertionError)):
        e.run(96)
    with pytest.raises(ValueError):
        rd.RoundEngine(tr.Toy(), 5, None, greedy, device_n=True)


def test_the_gdn_states_follow_the_device_count_and_a_refused_pick_fails_the_gate(greedy):
    toy, accept = NToy(), NFed()
    e = rd.RoundEngine(toy, 5, rd.Oracle(greedy, rd.parse_corruption("4,0,2,1x,3,r"), seed=3), greedy, rd.parse_mix("g"), log=lambda line: None,
                       accept=accept, device_n=True, device_gdn=True)
    result = e.run(96)
    groups = [r for r in result.rounds if r.kind == "group"]
    lines = rd.gate_lines(result, 5, e)
    assert f"D4 S4 GATE PASS GDN states by the device's count: {36 * len(groups)} layer commits" in lines[3] and "NOT yet by the device's count: the conv slots" in lines[3]
    d = kt(lines[4])
    assert d["gdn_picked"] == str(36 * len(groups)) and d["gdn_sliced"] == "0" and d["gate"] == "pass"
    toy.counts.update(sliced=36, failed="layer 0 at position 51: RuntimeError: clash")
    lines = rd.gate_lines(result, 5, e)
    assert "D4 S4 GATE FAIL GDN states" in lines[3] and "the pick was refused: layer 0" in lines[3] and kt(lines[4])["gate"] == "fail"
    with pytest.raises(ValueError):
        rd.RoundEngine(tr.Toy(), 5, None, greedy, device_gdn=True)


def test_the_count_scalars_float_word_is_the_float_of_the_count():
    def word(v):  # draft_accept.cpp fp32_of_count
        if v == 0:
            return 0
        e = 0
        while (v >> (e + 1)) != 0:
            e += 1
        return ((127 + e) << 23) | ((v - (1 << e)) << (23 - e))

    for v in range(16):
        assert word(v) == ra.fp32_bits(float(v))
    acc = "\n".join(line for line in (ROOT / ra.ACCEPT_KERNEL).read_text().splitlines() if not line.lstrip().startswith("//"))
    assert "return ((127u + e) << 23) | ((v - (1u << e)) << (23 - e));" in acc and "o_acc[w] = w == 0 ? fp32_of_count(a) : 0u;" in acc
    assert "noc.async_write(stage, accepted, GRAIN, {.offset_bytes = STAGE_ACC}, {.page_id = 0, .offset_bytes = 0});" in acc
    pick = (ROOT / "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_rows_scan/kernels/pick.cpp").read_text()
    assert "const float value = *reinterpret_cast<volatile tt_l1_ptr float*>(l1);" in pick and "noc_async_read_page(0, accept, l1);" in pick
    assert ra.STAGE_BYTES >= 64 * (ra.LANES_MAX + 5)


def test_the_launch_drafters_lines_and_its_need_of_p1(greedy, tmp_path):
    from models.demos.blackhole.qwen38_flash_next.persistent import mtp_drafts, mtp_replay, mtp_row as mr
    from models.demos.blackhole.qwen38_flash_next.persistent import test_mtp_row as tm

    ops = mr.DeviceMtp(tm.FakeKit(), needs_p1=True)
    assert ops.needs_p1 and mtp_drafts.MtpDrafter(ops, 5, log=lambda *a, **k: None).needs_p1, "the engine restores P_1 before the drafter's hooks"
    assert not mr.DeviceMtp(tm.FakeKit()).needs_p1
    _, e = _engine(5, greedy, None)
    result = e.run(96)
    n = len(greedy.prompt)
    table = mtp_replay.DraftTable(n, {n + m - 1: [greedy.tokens[m + j] for j in range(4)] for m in range(1, len(greedy.tokens) - 4)})
    table.save(tmp_path / "t.npz")
    lines = rd.launch_lines(result, 5, greedy, 96, str(tmp_path / "t.npz"), {"device": 77, "host": 5}, "kit")
    assert "D4 S5 GATE PASS the MTP launch and the rows program in one process" in lines[0] and "(the eager table's replay: 5.00)" in lines[0]
    d = kt(lines[1])
    assert d["part"] == "d4_launch_rounds" and d["ref_tokens_round"] == "5.00" and d["fed_device"] == "77" and d["gate"] == "pass" and d["rows"] == "5"
    none = rd.Result(result.emitted, [rd.dataclasses.replace(r, accepted=0) for r in result.rounds], result.checked_logits)
    assert "D4 S5 GATE FAIL" in rd.launch_lines(none, 5, greedy, 96, "", {}, "kit")[0]


class TimedToy(tr.Toy):
    """Toy with the round timer's hooks: sync counts the waits, a group reports a switch into P_R when P_1 ran last."""

    def __init__(self):
        super().__init__()
        self.syncs, self.entered = 0, 0.0

    def sync(self):
        self.syncs += 1

    def group(self, tokens, position, observe):
        self.entered = 0.0 if self.on_rows else 0.004
        return super().group(tokens, position, observe)

    def enter_seconds(self):
        return self.entered


def test_the_round_timer_marks_every_phase_and_the_lines_add_up(greedy):
    toy = TimedToy()
    drafter = rd.Oracle(greedy, rd.parse_corruption("4,0,2,1x,3,r"), seed=3)
    drafter.needs_p1 = True  # the launch drafter's: the engine restores P_1 after every round
    e = rd.RoundEngine(toy, 5, drafter, greedy, rd.parse_mix("g"), log=lambda line: None, timed=True)
    result = e.run(96)
    groups = [r for r in result.rounds if r.kind == "group"]
    assert result.emitted == greedy.tokens[: len(result.emitted)] and toy.syncs >= 6 * len(groups)
    for r in groups:
        assert set(r.phases) == {"drafts", "verify", "switch_in", "accept", "check", "commit", "switch_out", "align"} and r.phases["switch_in"] == 0.004
        assert all(v >= 0 for v in r.phases.values())
    lines = rd.time_lines(result, 5)
    d, p = kt(lines[1]), kt(lines[2])
    assert d["part"] == "round_time" and d["mode"] == "untraced_host" and int(d["warm"]) == len(groups) - 2 and d["rows"] == "5"
    parts = sum(float(d[f"{name}_ms"]) for name in rd.TIME_PHASES)
    assert abs(parts - float(d["total_ms"])) < 0.05 and abs(float(d["switch_in_ms"]) - 4.0) < 0.01 and "check_ms" not in d
    assert abs(float(d["one_row_tok_s"]) - 182.0) < 0.05 and abs(float(d["ratio"]) - float(d["tok_s"]) / 182.0) < 0.01
    assert "UNTRACED" in lines[1] and "READ BACK" in lines[1] and "UPLOADED" in lines[1]
    kept = float(d["kept_round"])
    assert p["part"] == "round_time_projected" and float(p["verify_ms"]) == 15.4 and abs(float(p["drafts_ms"]) - 3 * 0.8014) < 0.01
    assert abs(float(p["align_ms"]) - ((kept + 1) * 394.4 + 473.4) / 1000) < 0.02 and "NOT measured as a round" in lines[2]
    assert abs(float(p["traced_part_ms"]) - (float(p["verify_ms"]) + float(p["drafts_ms"]) + float(p["align_ms"]))) < 0.02
    for i, group in enumerate(groups):
        group.trace_hit = i % 2 == 0
    moving = rd.time_lines(result, 5, fused=True)
    assert kt(moving[1])["mode"] == "moving_host"
    assert int(kt(moving[2])["captures"]) == len(groups) // 2
    assert int(kt(moving[1])["warm"]) == (len(groups) + 1) // 2
    assert kt(moving[3])["reference"] == "outer80"
    for group in groups:
        group.trace_hit = False
    assert "no moving trace hits" in rd.time_lines(result, 5)[0]
    for group in groups:
        group.trace_hit = None
    # untimed: no waits, no phases, and the line says so
    toy2 = TimedToy()
    e2 = rd.RoundEngine(toy2, 5, rd.Oracle(greedy, rd.parse_corruption("4,0,2,1x,3,r"), seed=3), greedy, rd.parse_mix("g"), log=lambda line: None)
    r2 = e2.run(96)
    assert toy2.syncs == 0 and all(not r.phases for r in r2.rounds) and "no timed group rounds" in rd.time_lines(r2, 5)[0]
    assert rd.time_lines(result, 4)[-1].startswith("KT part=round_time "), "no traced verify figure at 4 rows: no projected line"


def test_the_conv_slots_follow_the_device_count_and_the_kernels_rule_is_the_hosts_order_of_copies(greedy):
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    toy, accept = NToy(), NFed()
    e = rd.RoundEngine(toy, 5, rd.Oracle(greedy, rd.parse_corruption("4,0,2,1x,3,r"), seed=3), greedy, rd.parse_mix("g"), log=lambda line: None,
                       accept=accept, device_n=True, device_conv=True)
    assert e.device_gdn, "the commit is handed the count scalar: the states are picked by it too"
    result = e.run(96)
    groups = [r for r in result.rounds if r.kind == "group"]
    lines = rd.gate_lines(result, 5, e)
    text = "\n".join(lines)
    assert f"D4 S4 GATE PASS conv slots by the device's count: {36 * len(groups)} layer commits" in text and "NOT yet by the device's count: the PLE's rollback" in text
    assert text.count("NOT yet by the device's count") == 1
    d = kt(lines[-1])
    assert d["conv_device"] == str(36 * len(groups)) and d["conv_host"] == "0" and d["gate"] == "pass"
    with pytest.raises(ValueError):
        rd.RoundEngine(tr.Toy(), 5, None, greedy, device_conv=True)

    # conv_commit.cpp's choice of rows, word for word, against the host's copies in order (rows_served.committed_slots)
    def kernel_slots(position, a, rows):
        addr = [rs.conv_slot(position + r) for r in range(rows)]  # row r's slot (the runtime arguments)
        final = {}
        for r in range(rows):
            writes = r <= a and not any(addr[later] == addr[r] for later in range(r + 1, a + 1))
            if writes:
                assert addr[r] not in final, "a slot is written once"
                final[addr[r]] = r
        return final

    for rows in (2, 3, 5):
        for position in range(8):
            for n in range(1, rows + 1):
                want = {}
                for r, slot in rs.committed_slots(position, n):
                    want[slot] = r
                assert kernel_slots(position, n - 1, rows) == want
    conv = "\n".join(line for line in (ROOT / ra.CONV_KERNEL).read_text().splitlines() if not line.lstrip().startswith("//"))
    assert "writes[r] = r <= accepted;" in conv and "for (uint32_t later = r + 1; later <= accepted; ++later)" in conv
    assert "noc_async_write(stage + 2 * SLOT * r, slot.get_noc_addr(t, 0), HALF);" in conv
    assert "noc_async_write(stage + 2 * SLOT * r + SLOT, slot.get_noc_addr(t, FACE1), HALF);" in conv
    assert conv.index("noc_async_read_page(t, qkv, tile);") < conv.index("noc_async_read_barrier();", conv.index("noc_async_read_page(t, qkv, tile);")) < conv.index("noc_async_write(")
    assert conv.count("noc_async_write_barrier();") == 1 and "semaphore" not in conv and "while" not in conv
    pick = (ROOT / "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_rows_scan/kernels/pick.cpp").read_text()
    for line in ("noc_async_read_page(0, accept, l1);", "accepted = value <= 0.0f ? 0u : static_cast<uint32_t>(value);"):
        assert line in conv and line in pick, "the count is read as production's pick reads it"


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_direct_conv_tiles(rows):
    assert ra.conv_tiles((1, 1, rows, 2560), rows) == 80
    assert ra.conv_tiles((1, 1, 32, 2560), rows, 2560) == 80
    for height, width, launch in [(32, 2560, None), (rows, 2560, 2560), (32, 10240, 2560),
                                  (31, 2560, 2560), (rows, 0, None), (rows, 2559, None)]:
        with pytest.raises(ValueError):
            ra.conv_tiles((1, 1, height, width), rows, launch)
    for invalid in (0, 17):
        with pytest.raises(ValueError):
            ra.conv_tiles((1, 1, 32, 2560), invalid, 2560)
