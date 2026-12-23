# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Stage D3's host side: the lines, the stall read-back, the position scalars' swap and the walk's adapter.  No device:
bin/offchip draft98 py -m pytest -q .../test_mtp_row.py"""

import re
import struct
import types

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import mtp_drafts as md
from models.demos.blackhole.qwen38_flash_next.persistent import mtp_launch as ml
from models.demos.blackhole.qwen38_flash_next.persistent import mtp_row as mr


def kt(line):
    """bin/kt's reading of a KT line."""

    assert line.startswith("KT ") and "part=" in line
    return dict(re.findall(r"(\w+)=(\"[^\"]*\"|\S+)", line[3:]))


def test_a_chain_must_not_close_a_block():
    assert mr.chain_fits(4, 3) and mr.chain_fits(4, 1) and mr.chain_fits(0, 3) and mr.chain_fits(5, 2)
    assert not mr.chain_fits(4, 4), "the row at 7 commits block 1"
    assert not mr.chain_fits(5, 3) and not mr.chain_fits(3, 1) and not mr.chain_fits(6, 2)
    assert not mr.chain_fits(4, 0) and not mr.chain_fits(-1, 1)


def test_align64_rounds_up_to_a_grain():
    assert [mr.align64(a) for a in (0, 1, 63, 64, 65, 1545216, 1545220)] == [0, 64, 64, 64, 128, 1545216, 1545280]


def stamps_reader(words_by_device, xsem_by_device=None):
    def read(d, noc, address, n):
        if n == 4:
            return struct.pack("<I", xsem_by_device[d])
        return struct.pack("<8I", *words_by_device[d])

    return read


def test_the_head_hang_lines_name_the_last_stamp_of_this_launch():
    done = [1000, 1010, 1400, 1420, 1430, 1440, 1450, 1460]
    stalled = [5000, 5010, 5400, 5420, 5430, 1440, 1450, 1460]  # this launch reached stamp 4; 5..7 are the launch before's
    lines = mr.head_hang_lines(stamps_reader({7: done, 9: stalled}, {7: 0, 9: 2}), [7, 9], (1, 2), 4096, xsem=8192)
    assert "chip 0: last stamp 7 (end)" in lines[0] and "finished, or it never started" in lines[0] and lines[0].endswith("exchange semaphore now 0")
    assert "chip 1: last stamp 4 (the list sent to the peers)" in lines[1] and "the peers' lists" in lines[1] and lines[1].endswith("now 2")
    assert all(line.startswith("HANG lm_head hub chip ") for line in lines)
    assert len(mr.HEAD_STAMPS) == len(mr.HEAD_NEXT) == 8


def test_the_head_span_lines_are_microseconds_from_the_start():
    words = [100 + 10 * v for v in (0, 2, 30, 31, 32, 35, 36, 37)]
    (line,) = mr.head_span_lines(stamps_reader({0: words}), [0], (1, 2), 4096, [10.0])
    assert "start to end 37.0 us" in line and "every DONE 30.0" in line and "token written 36.0" in line


def fig(us, eq=True, same=True):
    return {"us": us, "min": us - 1, "max": us + 1, "eq": eq, "same": same}


def test_piece_lines_are_in_the_rows_order_and_say_what_is_eager():
    pieces = {"head": fig(372.0), "embed": fig(25.0, same=None), "read": fig(130.0, same=None), "layer": fig(340.0), "fuse": {"error": "TT_THROW clash"}}
    lines = mr.piece_lines(pieces, 4, "topk")
    assert [line.split()[1] if line.startswith("KT") else "plain" for line in lines] == ["part=draft_row_embed", "plain", "part=draft_row_read",
                                                                                           "part=draft_row_layer", "part=draft_row_head"]
    assert "piece fuse failed: TT_THROW clash" in lines[1]
    read, head, embed = kt(lines[2]), kt(lines[4]), kt(lines[0])
    assert read["form"] == "eager" and float(read["us"]) == 130.0 and "eq" not in read and "EAGER" in lines[2]
    assert head["head"] == "topk" and head["eq"] == "yes" and head["same"] == "yes" and head["position"] == "4"
    assert "eq" not in embed and "no eq" in lines[0]
    assert not any(k in ("rows", "ctx", "rc") for line in lines if line.startswith("KT") for k in kt(line)), "bin/kt reads those as integers"


def test_the_row_line_sums_the_pieces_and_takes_the_read_out_of_the_layer():
    pieces = {"embed": fig(25.0), "fuse": fig(110.0), "read": fig(130.0), "layer": fig(340.0), "mixer": fig(72.0), "head": fig(372.0)}
    line = mr.row_line(pieces, {"us": 930.0, "min": 929.0, "max": 931.0, "eq": True, "same": False, "token": 151645}, 4, "topk")
    d = kt(line)
    assert d["part"] == "draft_row" and float(d["us"]) == 930.0 and d["eq"] == "yes" and d["same"] == "no" and d["token"] == "151645"
    assert float(d["launch_us"]) == 210.0 and float(d["sum_us"]) == 25 + 110 + 340 + 72 + 372 and d["read"] == "eager"
    short = kt(mr.row_line({"embed": fig(25.0), "fuse": {"error": "x"}}, {"us": 9.0, "min": 9.0, "max": 9.0, "eq": True, "same": True, "token": 1}, 4, "eager"))
    assert "sum_us" not in short and "launch_us" not in short and "fuse_us" not in short and short["head"] == "eager"


def test_the_chain_line_names_its_rows():
    line = mr.chain_line({"us": 2700.0, "min": 2690.0, "max": 2710.0, "eq": True, "same": True, "rows": 3, "tokens": [11, 22, 33]}, 4, "topk")
    d = kt(line)
    assert d["part"] == "draft_chain3" and float(d["row_us"]) == 900.0 and d["tokens"] == "11,22,33" and "positions 4 .. 6" in line


def test_the_agreement_lines_gate_d1_the_tokens_a_round_and_the_two_walks():
    agree = {"positions": 127, "per_draft": [(123, 127), (110, 127), (100, 127), (95, 127)], "joint": (90, 127)}
    lines, ok = mr.agree_lines(agree, {3: 2.65, 5: 3.76}, {3: 2.60, 5: 3.71}, True, {"device": 381, "host": 178}, [])
    assert ok and sum("GATE PASS" in line for line in lines) == 4 and not any("rms_rel" in line for line in lines)
    d = kt(next(line for line in lines if line.startswith("KT ")))
    assert d["part"] == "draft_agree" and d["d1"] == "96.9" and d["d3"] == "78.7" and d["tokens_r3"] == "2.60" and d["ref_r5"] == "3.76"
    assert d["gate"] == "pass" and d["same"] == "yes" and d["fed_device"] == "381"
    low = {"positions": 127, "per_draft": [(100, 127)] * 4, "joint": (90, 127)}
    items = [{"position": 60 + j, "draft": 1, "eager": 5, "launch": 6, "launch_row": None, "eager_row": None} for j in range(45)]
    lines, ok = mr.agree_lines(low, {3: 2.65, 5: 3.76}, {3: 2.50, 5: 3.71}, False, {"device": 381, "host": 178}, items)
    failed = [line for line in lines if "GATE FAIL" in line]
    assert not ok and len(failed) == 3 and "two device walks identical" in failed[-1]
    assert sum(" DIFF p " in line for line in lines) == 40 and "5 more" in lines[-1]


def bare_kit(source="device"):
    kit = object.__new__(mr.Kit)
    kit.step = types.SimpleNamespace(position_source=source, position_tensor="the step's", _position_written=17)
    kit.pos = ["s0", "s1", "s2"]
    return kit


def test_a_row_of_a_chain_reads_its_own_position_scalar_and_queues_no_write():
    kit = bare_kit()
    with kit.at(2, 6):
        assert kit.step.position_tensor == "s2" and kit.step._position_written == 6, "QsaStep.pieces writes only when the position differs"
    assert kit.step.position_tensor == "the step's" and kit.step._position_written == 17
    with pytest.raises(RuntimeError):
        with kit.at(0, 4):
            raise RuntimeError("the launch failed")
    assert kit.step.position_tensor == "the step's" and kit.step._position_written == 17
    args = bare_kit("args")
    with args.at(1, 5):
        assert args.step.position_tensor == "the step's"


class FakeBase:
    def __init__(self):
        self.released, self.states = [], 0

    def new_state(self):
        self.states += 1
        return {"position": 0}

    def root(self, final):
        return ("root", float(np.asarray(final).reshape(-1)[0]))

    def release(self, *handles):
        self.released += list(handles)

    def snapshot(self, state):
        return dict(state)

    def restore(self, state, snapshot):
        return dict(snapshot)

    def close(self, state):
        pass


class FakeKit:
    """Token rows are dicts; a row's prediction is a function of its token, its root and its position."""

    def __init__(self, n=4):
        self.tokens, self.ops = [{"v": None, "slot": i} for i in range(n)], FakeBase()
        self.uploaded, self.rows, self.freed, self.syncs = [], [], [], 0

    def upload_token(self, token):
        self.uploaded.append(token)
        return {"v": token, "slot": None}

    def row(self, token_row, root, state, position, retain, k, predict):
        assert token_row is not self.tokens[k], "a row never writes the token row it reads"
        assert state["position"] == position
        if predict:
            self.tokens[k]["v"] = (7 * token_row["v"] + 3 * position + int(root[1])) % 1000
        self.rows.append({"slot": token_row["slot"], "position": position, "k": k, "predict": predict, "retain": retain})
        return {"position": position + 1}, ("residual", position + token_row["v"] / 1000.0)

    def read_token(self, k):
        return self.tokens[k]["v"]

    def host(self, residual):
        return np.array([residual[1]], np.float32)

    def sync(self):
        self.syncs += 1

    def release(self, *handles):
        self.freed += list(handles)


def test_extension_rows_take_the_device_token_and_alignment_rows_an_upload():
    kit = FakeKit()
    ops = mr.DeviceMtp(kit)
    d = md.MtpDrafter(ops, 5, log=lambda s: None)
    prompt, finals = [5, 6, 7], [np.full(4, 1.0), np.full(4, 2.0), np.full(4, 3.0)]
    ops.kind = "prefill"
    d.start(prompt, finals, 8)
    assert kit.uploaded == [6, 7, 8] and ops.fed == {"device": 0, "host": 3} and [r["predict"] for r in kit.rows] == [False, False, True]
    q1 = kit.tokens[kit.rows[-1]["k"]]["v"]
    assert d.q1 == q1 and ops.last == (q1, kit.rows[-1]["k"])
    ops.kind = "extension"
    drafts = d.propose([8], 4)
    ext = kit.rows[3:]
    assert len(ext) == 3 and ops.fed == {"device": 3, "host": 3} and kit.uploaded == [6, 7, 8], "no token was uploaded for an extension row"
    assert [r["slot"] for r in ext] == [0, 1, 2] and [r["k"] for r in ext] == [1, 2, 3] and [r["position"] for r in ext] == [3, 4, 5]
    assert [r["retain"] for r in ext] == [True, False, False]
    want = [q1]
    root = ("residual", 2 + 8 / 1000.0)
    for e in range(3):
        want.append((7 * want[-1] + 3 * (3 + e) + int(root[1])) % 1000)
        root = ("residual", 3 + e + want[-2] / 1000.0)
    assert drafts == want
    assert [r["fed"] for r in ops.records] == ["host"] * 3 + ["device"] * 3 and all("residual" in r for r in ops.records[:3])
    assert all("residual" not in r for r in ops.records[3:]) and len(kit.freed) == 3, "only the uploaded token rows are freed"
    # the next alignment row uploads the decode's token even when it equals the device draft, and the slots go round
    ops.kind = "align"
    d.observe(types.SimpleNamespace(emitted=[drafts[0]], position=3), [types.SimpleNamespace(final=np.full(4, 4.0))])
    assert kit.rows[-1]["slot"] is None and kit.rows[-1]["k"] == 0 and ops.fed["host"] == 4
    d.close()


def test_a_guard_is_armed_around_each_rows_read_back():
    kit, armed = FakeKit(), []

    def guard_of(what):
        armed.append(what)
        return lambda: armed.append("off")

    ops = mr.DeviceMtp(kit, guard_of)
    ops.kind = "align"
    ops.row(9, ("root", 1.0), {"position": 0}, 0, False, True)
    assert armed == ["the draft row at position 0 (align)", "off"]
    ops.kind = "extension"
    ops.row(123456, ("root", 1.0), {"position": 1}, 1, False, False)  # not the device token: uploaded; no prediction: a device wait
    assert kit.syncs == 1 and ops.fed == {"device": 0, "host": 2}


def test_the_refresh_and_the_watch_stand_down_for_a_trace():
    quiet = types.SimpleNamespace(mtp_refresh=False, mtp_unwatched=True)  # no mesh: a device wait here would raise
    assert ml.refresh(quiet, None) is None
    called = []
    hook = ml.watched(quiet, check=lambda *a: called.append(a))
    assert hook(12, 4, None) is None and called == [], "inside a capture the hook neither waits nor checks"


def test_a_kit_refuses_an_unknown_head_and_a_single_token_row():
    with pytest.raises(ValueError):
        mr.Kit(None, head="subset")
    with pytest.raises(ValueError):
        mr.Kit(None, tokens=1)


def test_the_fuse_form_is_named_on_the_lines_that_depend_on_it():
    pieces = {"embed": fig(25.0), "fuse": fig(110.0), "read": fig(130.0), "layer": fig(340.0), "mixer": fig(72.0), "head": fig(372.0)}
    lines = mr.piece_lines(pieces, 4, "topk", "eager")
    assert [("form=eager" in line) for line in lines] == [True, True, True, False, False, False]  # the embed's default, the fuse piece, the read's own
    assert " form=once " in mr.piece_lines({"fuse": fig(110.0)}, 4, "topk")[0]
    row = {"us": 930.0, "min": 929.0, "max": 931.0, "eq": True, "same": True, "token": 5}
    assert kt(mr.row_line(pieces, row, 4, "topk", "eager"))["fuse"] == "eager" and kt(mr.row_line(pieces, row, 4, "topk"))["fuse"] == "once"
    chain = {"us": 2700.0, "min": 2690.0, "max": 2710.0, "eq": True, "same": True, "rows": 3, "tokens": [11, 22, 33]}
    assert kt(mr.chain_line(chain, 4, "topk", "eager"))["fuse"] == "eager"
    agree = {"per_draft": [(123, 127)] * 4, "joint": (106, 127), "positions": 127}
    lines, _ = mr.agree_lines(agree, {3: 2.65, 5: 3.76}, {3: 2.60, 5: 3.71}, True, {"device": 381, "host": 178}, [], fuse="eager")
    assert "(mtp_fuse form eager)" in lines[0] and kt(next(line for line in lines if line.startswith("KT ")))["fuse"] == "eager"
    lines, _ = mr.agree_lines(agree, {3: 2.65, 5: 3.76}, {3: 2.60, 5: 3.71}, True, {"device": 381, "host": 178}, [])
    assert "mtp_fuse form" not in lines[0] and "fuse" not in kt(next(line for line in lines if line.startswith("KT ")))
    with pytest.raises(ValueError):
        mr.Kit(None, fuse_form="twice")


def test_the_fuse_form_line_counts_the_eager_mixers_bits():
    eager = np.linspace(-2.0, 2.0, 10240, dtype=np.float32)
    assert kt(mr.fuse_form_line("eager", eager.copy(), eager, 4)) == {"part": "draft_fuse_form", "form": "eager", "eq": "yes", "bit_equal": "10240/10240",
                                                                      "rms_rel": "0", "position": "4"}
    off = eager.copy()
    off[:3] *= np.float32(1.01)
    line = kt(mr.fuse_form_line("once", off, eager, 4))
    assert line["eq"] == "no" and line["bit_equal"] == "10237/10240" and float(line["rms_rel"]) > 0


def test_the_gather_is_a_piece_of_its_own_and_comes_out_of_the_head():
    pieces = {"embed": fig(25.0), "fuse": fig(110.0), "read": fig(70.0), "layer": fig(270.0), "mixer": fig(72.0), "gather": fig(28.0, same=None),
              "head": fig(400.0)}
    lines = mr.piece_lines(pieces, 4, "topk", "eager", 8)
    names = [kt(line)["part"] for line in lines]
    assert names.index("draft_row_gather") == names.index("draft_row_head") - 1 and kt(lines[names.index("draft_row_gather")])["form"] == "eager"
    assert kt(lines[-1])["head_k"] == "8" and "head_k" not in kt(mr.piece_lines({"head": fig(400.0)}, 4, "eager", "eager", 8)[0])
    row = kt(mr.row_line(pieces, {"us": 850.0, "min": 849.0, "max": 851.0, "eq": True, "same": True, "token": 5}, 4, "topk", "eager"))
    assert float(row["head_launch_us"]) == 372.0 and float(row["gather_us"]) == 28.0
    assert float(row["sum_us"]) == 25.0 + 110.0 + 270.0 + 72.0 + 400.0, "the gather is inside the head: not added again"
    for k in (1, 12, 64):
        with pytest.raises(ValueError):
            mr.Kit(None, head_k=k)
    assert all(8 * k % 64 == 0 for k in mr.HEAD_K), "a list is whole 64-byte grains: the streamers write it into the hub's L1"


def test_the_embed_form_is_named_and_a_fused_embedding_is_not_freed():
    lines = mr.piece_lines({"embed": fig(14.0, same=None)}, 4, "topk", "eager", 8, "fused")
    assert kt(lines[0])["form"] == "fused" and kt(mr.piece_lines({"embed": fig(63.0, same=None)}, 4, "topk")[0])["form"] == "eager"
    row = {"us": 800.0, "min": 799.0, "max": 801.0, "eq": True, "same": True, "token": 5}
    assert kt(mr.row_line({}, row, 4, "topk", "eager", "fused"))["embed"] == "fused" and kt(mr.row_line({}, row, 4, "topk"))["embed"] == "eager"
    chain = {"us": 2400.0, "min": 2390.0, "max": 2410.0, "eq": True, "same": True, "rows": 3, "tokens": [1, 2, 3]}
    assert kt(mr.chain_line(chain, 4, "topk", "eager", "fused"))["embed"] == "fused"
    assert kt(mr.embed_form_line(True, 0, 2560, 4)) == {"part": "draft_embed_form", "form": "fused", "eq": "yes", "differing": "0/2560", "position": "4"}
    assert kt(mr.embed_form_line(False, 3, 2560, 4))["eq"] == "no"
    with pytest.raises(ValueError):
        mr.Kit(None, embed="table")
    # the resident row is the kit's: embedding_done leaves it, and frees the chain's tensor
    kit = mr.Kit.__new__(mr.Kit)
    kit.embedded = object()
    kit.embedding_done(kit.embedded)  # no ttnn call: nothing to free
    # the one-branch form passes the kernel its own branch count, and the kernel takes it as a named argument
    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.persistent import embed_row as er

    source = Path(mr.__file__).read_text()
    assert '"branches": 1' in source and "er.KERNEL" in source
    kernel = (Path(mr.__file__).resolve().parents[5] / er.KERNEL).read_text()
    assert 'BRANCHES = get_named_compile_time_arg_val("branches")' in kernel and "for (uint32_t b = 0; b < BRANCHES; ++b)" in kernel
    assert "const uint32_t page = b * TILES + t;" in kernel  # branch 0's pages are 0 to 19: the [1, 1, 1, 640] row's twenty tiles


def _decode(tokens, prompt=3):
    return types.SimpleNamespace(tokens=list(tokens), prompt=list(range(prompt)))


def test_the_kept_mean_counts_every_position_and_the_replay_only_its_own_round_starts():
    from models.demos.blackhole.qwen38_flash_next.persistent import mtp_replay

    S = list(range(100, 120))  # the decode's tokens; a round after m emitted tokens starts at p = n + m - 1 and its d_j stands for S[m + j - 1]
    n = 3
    right = {n + m - 1: [S[m + j] if m + j < len(S) else -1 for j in range(4)] for m in range(1, 16)}
    table = mtp_replay.DraftTable(n, {p: list(d) for p, d in right.items()})
    g = _decode(S, n)
    assert mr.kept_mean(table, g, 5) == 4.0 and mr.kept_mean(table, g, 3) == 2.0
    # one wrong d_4 at one position: the path-free figure loses 1 kept draft of 15 positions' 60; the replay may gain a whole round
    worse = mtp_replay.DraftTable(n, {p: list(d) for p, d in right.items()})
    worse.drafts[n][3] = -5
    assert abs(mr.kept_mean(worse, g, 5) - (4.0 - 1 / 15)) < 1e-9
    a, b = mr.round_figures(table, g, 12), mr.round_figures(worse, g, 12)
    assert a[5]["rounds"] == 3 and a[5]["emitted"] == 15 and a[5]["tokens"] == 5.0
    assert b[5]["rounds"] == 3 and b[5]["emitted"] == 14 and abs(b[5]["tokens"] - 14 / 3) < 1e-9, "the wrong draft shifts every later round's start"
    assert mr.differing(table, worse) == (1, 1) and mr.differing(table, table) == (0, 0)
    lines, fields = mr.round_lines(b, a, 15)
    assert "R=5: 14 tokens in 3 rounds = 4.67 (the eager table: 15 in 3 = 5.00)" in lines[1] and " rounds_r5=3 ref_rounds_r5=3 kept_r5=3.933 ref_kept_r5=4.000" in fields
    agree = {"positions": 15, "per_draft": [(15, 15)] * 4, "joint": (15, 15)}
    out, _ = mr.agree_lines(agree, {3: 3.0, 5: 5.0}, {3: 3.0, 5: 4.67}, True, {"device": 1, "host": 1}, [], fuse="eager", extra=fields + " differ_d1=2", before=lines)
    d = kt(next(line for line in out if line.startswith("KT ")))
    assert d["rounds_r5"] == "3" and d["kept_r5"] == "3.933" and d["differ_d1"] == "2" and d["gate"] == "fail"
    assert [i for i, line in enumerate(out) if " ROUNDS R=" in line] and out.index(lines[0]) < next(i for i, line in enumerate(out) if line.startswith("KT "))
    v = kt(mr.variant_line("refresh", worse, g, table, table, worse, 12))
    assert v["part"] == "draft_agree_variant" and v["variant"] == "refresh" and v["differ_main"] == "1" and v["differ_d1"] == "0" and v["rounds_r5"] == "3"
    assert "differ_d1" not in kt(mr.variant_line("d1", worse, g, table, table, None, 12))
    assert set(mr.VARIANTS) == set(mr.VARIANT_TEXT) and mr.VARIANTS["d1"] == {"refresh": True, "head": "eager", "embed": "eager"}


def test_a_variant_walk_swaps_the_pieces_and_puts_them_back_even_when_it_fails(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent import mtp_replay

    S, n = list(range(100, 120)), 3
    table = mtp_replay.DraftTable(n, {n + m - 1: [S[m + j] if m + j < len(S) else -1 for j in range(4)] for m in range(1, 16)})
    backend = types.SimpleNamespace(mtp_refresh=False, timeout=1.0)
    kit = types.SimpleNamespace(head_mode="topk", embed_mode="fused", hang_lines=lambda: [])
    seen = []

    def walk(b, k, greedy, kk, log, guard_of):
        seen.append((b.mtp_refresh, k.head_mode, k.embed_mode))
        if len(seen) == 2:
            raise RuntimeError("clash")
        return None, table, 1.0

    monkeypatch.setattr(mr, "one_walk", walk)
    lines = mr.variant_walks(backend, kit, _decode(S, n), table, table, ["d1", "head-eager", "refresh"], log=lambda *a, **k: None)
    assert seen == [(True, "eager", "eager"), (False, "eager", "fused"), (True, "topk", "fused")]
    assert (backend.mtp_refresh, kit.head_mode, kit.embed_mode) == (False, "topk", "fused")
    assert [line.split()[1] if line.startswith("KT") else "plain" for line in lines] == ["part=draft_agree_variant", "plain", "part=draft_agree_variant"]
    assert "VARIANT head-eager failed: RuntimeError: clash" in lines[1] and kt(lines[0])["differ_main"] == "0"


def test_the_long_reference_is_loaded_from_its_cache_only_for_the_same_prompt_and_length(tmp_path, monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent import mtp_replay, rounds

    prompt = [5, 6, 7]

    def decode(n):
        toks = list(range(100, 100 + n))
        return rounds.Greedy(prompt, toks, {p: "h" for p in range(2, 2 + n)}, {p: np.zeros(4, np.float32) for p in range(3 + n - 1)})

    stored = decode(8)
    made = []

    def one_row_greedy(backend, p, new, log=print):
        made.append(new)
        return decode(new)

    class FakeDrafter:
        def __init__(self, ops, rows, log=print):
            pass

        def close(self):
            pass

    monkeypatch.setattr(mr.rounds, "one_row_greedy", one_row_greedy)
    monkeypatch.setattr(mr.ml, "ProbeMtp", lambda backend, launch: ("eager", launch))
    monkeypatch.setattr(mr.mtp_drafts, "MtpDrafter", FakeDrafter)
    monkeypatch.setattr(mr.ml, "walk", lambda drafter, ops, g, log=print: (mtp_replay.DraftTable(3, {3 + m - 1: [1, 2, 3, 4] for m in range(1, len(g.tokens))}), {}))
    long, table, lines = mr.long_reference(None, stored, 20, tmp_path / "c", log=lambda *a, **k: None)
    assert made == [20] and len(long.tokens) == 20 and len(table.drafts) == 19 and all((tmp_path / "c" / f).exists() for f in mr.WALK_FILES)
    assert "20 tokens after the 3-token prompt" in lines[0] and "equal the stored decode's at 8" in lines[0] and "19 positions" in lines[1]
    long2, table2, lines = mr.long_reference(None, stored, 20, tmp_path / "c", log=lambda *a, **k: None)
    assert made == [20] and long2.tokens == long.tokens and table2.drafts == table.drafts and "made by an earlier run" in lines[0]
    mr.long_reference(None, stored, 24, tmp_path / "c", log=lambda *a, **k: None)  # another length: made again
    assert made == [20, 24]
    agree = {"positions": 15, "per_draft": [(15, 15)] * 4, "joint": (15, 15)}
    out, _ = mr.agree_lines(agree, {3: 3.0, 5: 5.0}, {3: 3.0, 5: 5.0}, True, {"device": 1, "host": 1}, [], extra=" walk_tokens=1110")
    assert kt(next(line for line in out if line.startswith("KT ")))["walk_tokens"] == "1110"


class StateKit(FakeKit):
    """FakeKit with the D4 device state: a position scalar the rows advance, a ring the extension rows scribble on, a draft row."""

    def __init__(self, restore_ring=True, n=4):
        super().__init__(n)
        self.positions, self.ring_mode, self.ring_addr = "device", "device" if restore_ring else "none", 4096
        self.pm, self.pm_kept, self.ring, self.ring_kept, self.draft = None, None, b"committed", None, []
        self.calls = []

    def pm_write(self, position):
        self.pm = position
        self.calls.append(("pm_write", position))

    def pm_value(self):
        return self.pm

    def row(self, token_row, root, state, position, retain, k, predict):
        assert self.pm == position, "the launch reads P_m: it must stand at the row's position"
        out = super().row(token_row, root, state, position, retain, k, predict)
        self.pm += 1
        if retain or token_row["slot"] is not None:  # an extension row writes its key into the ring
            self.ring = b"draft %d" % position
        return out

    def ring_bytes(self):
        return self.ring

    def checkpoint(self):
        self.pm_kept, self.ring_kept = self.pm, self.ring

    def rollback(self):
        self.pm = self.pm_kept
        if self.ring_mode == "device":
            self.ring = self.ring_kept

    def lanes(self, ks):
        self.draft = [self.tokens[k]["v"] for k in ks]

    def lane_values(self, n):
        return self.draft[:n]


def _walked(kit):
    ops = mr.DeviceMtp(kit)
    d = md.MtpDrafter(ops, 5, log=lambda *a, **k: None)
    d.start([5, 6, 7], [np.full(4, float(i), np.float32) for i in range(3)], 8)
    ops.kind = "extension"  # as mtp_launch.walk tags the rows of a proposal
    drafts = d.propose([8], 4)
    return ops, d, drafts


def test_the_walk_writes_the_position_once_and_the_device_state_is_rolled_back_after_the_extension_rows():
    kit = StateKit()
    ops, d, drafts = _walked(kit)
    assert kit.calls == [("pm_write", 0)], "the host writes P_m once; the rows and the rollback move it"
    assert kit.pm == 3 and ops.d4["pm"] == [3, 3], "after the rollback P_m stands at the drafter's position again"
    assert kit.draft == drafts and ops.d4["lanes"] == [1, 1], "lanes 0 .. 3 are d_1 .. d_4 in order"
    assert ops.d4["ring_changed"] == 1 and ops.d4["ring_restored"] == [1, 1] and kit.ring == b"committed"
    lines, ok = mr.d4_lines(kit, ops.d4, 0, 3, differ_prev=0)
    assert ok and sum("GATE PASS" in line for line in lines) == 4
    assert kt(lines[-1]) == {"part": "d4_state", "positions": "device", "ring": "device", "pm_right": "3/3", "lanes_right": "1/1", "ring_changed": "1",
                             "ring_restored": "1/1", "align_differ": "0/3", "differ_prev": "0", "errors": "0", "gate": "pass"}
    d.close()


def test_without_the_ring_restore_the_check_says_what_the_extension_rows_left():
    kit = StateKit(restore_ring=False)
    ops, d, _ = _walked(kit)
    assert ops.d4["ring_changed"] == 1 and ops.d4["ring_restored"] == [0, 1] and kit.ring != b"committed"
    lines, ok = mr.d4_lines(kit, ops.d4, 2, 3)
    assert ok, "ring = none: the ring lines are notes, not gates"
    assert sum(" D4 S2 NOTE " in line for line in lines) == 2 and "0 of 1" in lines[-3] and "1 of 3 residuals bit-equal" in lines[-2]
    kit.ring_mode = "device"
    lines, ok = mr.d4_lines(kit, ops.d4, 2, 3)
    assert not ok and sum("GATE FAIL" in line for line in lines) == 2 and kt(lines[-1])["gate"] == "fail"
    d.close()


def test_a_failed_read_back_is_a_line_and_a_failed_gate_not_a_stopped_walk():
    kit = StateKit()
    kit.lane_values = lambda n: (_ for _ in ()).throw(RuntimeError("the chips' draft rows differ"))
    ops, d, drafts = _walked(kit)
    assert len(drafts) == 4 and ops.d4["lanes"] == [0, 1] and "the draft row: RuntimeError" in ops.d4["errors"][0]
    lines, ok = mr.d4_lines(kit, ops.d4, 0, 3)
    assert not ok and "D4 CHECK failed: the draft row" in lines[0]
    d.close()


def test_rows_differing_compares_the_alignment_rows_residual_bits():
    a = types.SimpleNamespace(records=[{"kind": "prefill", "residual": np.ones(3)}, {"kind": "extension"}, {"kind": "align", "residual": np.zeros(3)}])
    b = types.SimpleNamespace(records=[{"kind": "prefill", "residual": np.ones(3)}, {"kind": "align", "residual": np.full(3, 2.0)}])
    assert mr.rows_differing(a, a) == (0, 2) and mr.rows_differing(a, b) == (1, 2)
    assert mr.rows_differing(a, types.SimpleNamespace(records=[])) == (2, 2)


def test_the_d4_kernels_keep_to_the_patterns_they_copy():
    from pathlib import Path

    root = Path(mr.__file__).resolve().parents[5]
    lanes, ring, embed = ((root / p).read_text() for p in (mr.LANES_KERNEL, mr.RING_KERNEL, mr.KDIR + "embed_row.cpp"))
    code = lambda text: "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("//"))  # noqa: E731
    lanes, ring = code(lanes), code(ring)
    # the draft row's program: embed_row's calls (a grain read of a token row at page 0, a write from the stage), every offset a 64-byte multiple
    assert "noc.async_read(token, stage, GRAIN, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = GRAIN * j});" in lanes
    assert "noc.async_read(token, stage, GRAIN, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = STAGE_TOKEN});" in embed
    assert "noc.async_write(stage, out, GRAIN, {.offset_bytes = STAGE_OUT}, {.page_id = 0, .offset_bytes = 0});" in lanes
    assert lanes.index("noc.async_read_barrier();") < lanes.index("lanes[w] =") < lanes.index("noc.async_write(") < lanes.index("noc.async_write_barrier();")
    assert "semaphore" not in lanes and "while" not in lanes and "GRAIN = 64" in lanes
    # the ring's program: one transfer and its barrier a direction, the L1 end local, no L1-to-L1 write, no wait loop
    assert ring.count("noc_async_write(l1, save.get_noc_addr(0, 0), BYTES);") == 1 and ring.count("noc_async_read(save.get_noc_addr(0, 0), l1, BYTES);") == 1
    assert ring.index("noc_async_write(") < ring.index("noc_async_write_barrier();") < ring.index("noc_async_read(") < ring.index("noc_async_read_barrier();")
    assert "get_noc_addr(my_x" not in ring and "semaphore" not in ring and "while" not in ring and "for (" not in ring
    assert mr.RING_BYTES % 64 == 0 and mr.LANES_MAX == 16
    for bad in ({"positions": "scalar"}, {"ring": "host"}):
        with pytest.raises(ValueError):
            mr.Kit(None, **bad)
