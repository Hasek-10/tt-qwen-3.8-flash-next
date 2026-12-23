# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""mtp_drafts.MtpDrafter's bookkeeping over a fake adapter: which MTP rows run at which positions with which tokens and roots, where the
LM head runs, when the state is checkpointed and restored, that every device handle is released, and that the engine's output does not
depend on the drafts.  No device: bin/offchip loop py -m pytest -q .../persistent/test_mtp_drafts.py"""

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import mtp_drafts as md
from models.demos.blackhole.qwen38_flash_next.persistent import rounds as rd
from models.demos.blackhole.qwen38_flash_next.persistent.test_rounds import PROMPT, Toy


def final_of(k: int) -> np.ndarray:
    return np.full(md.BRANCHES * md.HIDDEN, float(k), np.float32)


class State:
    def __init__(self, position: int):
        self.position = position


class FakeOps:
    """A fake MTP layer: its prediction is a function of the token, the root's identity and the position, so a wrong root, token or
    position changes the drafts; handles are integers whose release is tracked."""

    def __init__(self, vocab: int = 50):
        self.vocab, self.rows, self.live, self.log, self.snapshots, self.next = vocab, [], set(), [], 0, 1
        self.states = 0

    def handle(self, tag):
        h = (self.next, tag)
        self.next += 1
        self.live.add(h)
        return h

    def session(self):
        import contextlib

        return contextlib.nullcontext()

    def new_state(self):
        self.states += 1
        return State(0)

    def close(self, state):
        self.states -= 1

    def root(self, final):
        return self.handle(("root", int(final[0])))

    def row(self, token, root, state, position, retain, predict):
        assert root in self.live, "a root that was released"
        assert state.position == position, f"a row at {position} on a state at {state.position}"
        self.rows.append(dict(token=token, root=root, position=position, retain=retain, predict=predict, snapshots=self.snapshots))
        residual = self.handle(("residual", hash((token, root[1], position)) % 997))
        prediction = None
        if predict:
            prediction = (token * 7 + hash(root[1]) % 11 + position * 3) % self.vocab
        return State(position + 1), residual, prediction

    def snapshot(self, state):
        self.snapshots += 1
        self.log.append(("snapshot", state.position))
        return State(state.position)

    def restore(self, state, snapshot):
        self.log.append(("restore", state.position, snapshot.position))
        return State(snapshot.position)

    def release(self, *handles):
        for h in handles:
            assert h in self.live, f"{h} released twice or never made"
            self.live.remove(h)


def drafter(rows=5, check=False):
    ops = FakeOps()
    return ops, md.MtpDrafter(ops, rows, log=lambda line: None, check_prefill=check)


def test_start_aligns_the_prompt_with_the_next_tokens_and_the_targets_residuals():
    ops, d = drafter()
    prompt = [10, 11, 12, 13, 14]
    d.start(prompt, [final_of(100 + m) for m in range(5)], 15)
    assert [r["token"] for r in ops.rows] == [11, 12, 13, 14, 15], "row m takes the token at m + 1, the last the target's token after the prompt"
    assert [r["root"][1][1] for r in ops.rows] == [100, 101, 102, 103, 104] and [r["position"] for r in ops.rows] == [0, 1, 2, 3, 4]
    assert [r["predict"] for r in ops.rows] == [False] * 4 + [True], "the LM head runs on the last row only"
    assert d.position == 5 and d.q1 is not None and d.state.position == 5
    assert len(ops.live) == 1, "only the last row's residual is kept (the first extension's root)"


def test_propose_extends_on_the_previous_draft_and_its_own_residual_then_restores():
    ops, d = drafter(5)
    d.start([1, 2, 3], [final_of(m) for m in range(3)], 4)
    before = len(ops.rows)
    drafts = d.propose([], 4)
    ext = ops.rows[before:]
    assert len(drafts) == 4 and drafts[0] == d.q1 and len(ext) == 3, "R - 2 extension rows give d_2 .. d_4"
    assert [r["token"] for r in ext] == drafts[:3] and [r["position"] for r in ext] == [3, 4, 5]
    assert [r["retain"] for r in ext] == [True, False, False] and all(r["predict"] for r in ext)
    assert [r["root"][1][0] for r in ext] == ["residual"] * 3 and ext[0]["root"] != ext[1]["root"], "each extension row takes the row before's own residual"
    assert ops.log == [("snapshot", 3), ("restore", 6, 3)] and d.state.position == 3, "the state is checkpointed before and restored after"
    assert [r["token"] for r in ext[1:]] == drafts[1:3]
    assert len(ops.live) == 1, "the extension rows' residuals are released; the alignment's stays until the next round"


def test_two_rows_need_no_extension_and_no_checkpoint():
    ops, d = drafter(2)
    d.start([1, 2, 3], [final_of(m) for m in range(3)], 4)
    assert d.propose([], 1) == [d.q1] and ops.log == []


def test_observe_aligns_the_rows_the_round_kept_with_their_verify_residuals():
    ops, d = drafter(5)
    d.start([1, 2, 3], [final_of(m) for m in range(3)], 4)
    d.propose([], 4)
    n = len(ops.rows)
    record = rd.RoundRecord("group", 3, 4, [9, 8, 7, 6], [9, 8, 0, 0, 0], 2, [9, 8, 33])
    d.observe(record, [type("R", (), {"final": final_of(200 + i)})() for i in range(5)])
    rows = ops.rows[n:]
    assert [r["token"] for r in rows] == [9, 8, 33] and [r["root"][1][1] for r in rows] == [200, 201, 202] and [r["position"] for r in rows] == [3, 4, 5]
    assert [r["predict"] for r in rows] == [False, False, True] and d.position == 6 and all(not r["retain"] for r in rows)
    assert len(ops.live) == 1


def test_a_round_that_is_a_one_row_step_aligns_one_row():
    ops, d = drafter(3)
    d.start([1, 2], [final_of(0), final_of(1)], 3)
    n = len(ops.rows)
    d.observe(rd.RoundRecord("one", 2, 3, [], [5], 0, [5]), [type("R", (), {"final": final_of(7)})()])
    assert [(r["token"], r["root"][1][1], r["position"]) for r in ops.rows[n:]] == [(5, 7, 2)]


def test_a_round_at_the_wrong_position_is_refused():
    ops, d = drafter(3)
    d.start([1, 2], [final_of(0), final_of(1)], 3)
    with pytest.raises(RuntimeError, match="MTP layer is at position 2"):
        d.observe(rd.RoundRecord("group", 5, 3, [1, 2], [1, 2, 3], 2, [1, 2, 3]), [type("R", (), {"final": final_of(i)})() for i in range(3)])
    with pytest.raises(RuntimeError, match="verify rows"):
        d.observe(rd.RoundRecord("group", 2, 3, [1, 2], [1, 2, 3], 2, [1, 2, 3]), [type("R", (), {"final": final_of(0)})()])
    with pytest.raises(ValueError, match="residuals"):
        d.start([1, 2], [final_of(0)], 3)


def test_the_prompts_prediction_accuracy_is_counted_when_asked():
    ops, d = drafter(3, check=True)
    prompt = list(range(20, 30))
    d.start(prompt, [final_of(m) for m in range(10)], 99)
    assert all(r["predict"] for r in ops.rows) and d.stats["prefill_checked"] == 9
    expected = (prompt[1:] + [99])[1:]
    # the fake's prediction for row m is (token * 7 + hash(root) % 11 + position * 3) % 50
    right = sum((((prompt[1:] + [99])[m]) * 7 + hash(("root", m)) % 11 + m * 3) % 50 == expected[m] for m in range(9))
    assert d.stats["prefill_right"] == right


def test_every_handle_is_released_at_the_end():
    ops, d = drafter(5)
    d.start([1, 2, 3], [final_of(m) for m in range(3)], 4)
    for r in range(4):
        d.propose([], 4)
        d.observe(rd.RoundRecord("group", d.position, 0, [0] * 4, [0] * 5, 0, [3]), [type("X", (), {"final": final_of(r)})() for _ in range(5)])
    d.close()
    assert ops.live == set() and ops.states == 0


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_the_engines_output_does_not_depend_on_the_drafts(rows):
    greedy = rd.one_row_greedy(Toy(), PROMPT, 120, log=lambda line: None)
    for mix in ("g", "g,g,o"):
        toy, ops = Toy(), FakeOps(vocab=11)
        d = md.MtpDrafter(ops, rows, log=lambda line: None)
        eng = rd.RoundEngine(toy, rows, d, greedy, rd.parse_mix(mix), log=lambda line: None)
        res = eng.run(80)
        assert res.emitted == greedy.tokens[: len(res.emitted)]
        # every round's alignment ran at the engine's position
        assert d.position == len(PROMPT) + len(res.emitted) - 1
        d.close()
        assert ops.live == set()


def test_report_lines_name_the_costs():
    ops, d = drafter(3, check=True)
    d.start([1, 2, 3], [final_of(m) for m in range(3)], 4)
    d.propose([], 2)
    text = "\n".join(d.report())
    assert "prefill 3 rows" in text and "extension 1 rows" in text and "prediction equals the prompt's next token" in text


def test_mkprompt_writes_prompts_the_engine_can_load(tmp_path):
    from models.demos.blackhole.qwen38_flash_next.persistent import mkprompt

    class Tok:
        def __call__(self, text):
            return {"input_ids": [ord(c) for c in text]}

    src = tmp_path / "a.txt"
    src.write_text("x" * 40)
    made = mkprompt.build(tmp_path / "p", 30, {"a": src}, Tok())
    import argparse

    ids = rd.load_prompt(argparse.Namespace(prompt_ids=str(tmp_path / "p" / "a.json"), reference=None, prompt_tokens=51))
    assert ids == made["a"] == [ord("x")] * 30
    with pytest.raises(SystemExit):
        mkprompt.build(tmp_path / "q", 50, {"a": src}, Tok())


def test_main_modes_parse(tmp_path):
    with pytest.raises(SystemExit):
        rd.main(["mtp", "--rows", "3", "--greedy", str(tmp_path / "none.npz"), "--new", "10", "--out", str(tmp_path), "--mix", "x"])
    with pytest.raises(SystemExit):
        rd.main(["greedy", "--new", "10", "--out", str(tmp_path)])


def test_extension_timer_fences_and_excludes_cold_sample():
    from models.demos.blackhole.qwen38_flash_next.persistent.mtp_drafts import ExtensionTimer

    ticks = iter([0, 1, 2, 3, 3.004, 3.006])
    fences = []
    timer = ExtensionTimer(lambda: fences.append(1), lambda: next(ticks))
    for _ in range(2):
        timer.start()
        timer.mark("input")
        timer.mark("decoder")
    assert len(fences) == 6
    assert list(timer.report()) == ["extension input: median 4.000 ms (1 warm, fenced)",
                                    "extension decoder: median 2.000 ms (1 warm, fenced)"]


def test_reduced_head_refuses_a_custom_sampler():
    with pytest.raises(ValueError, match="greedy argmax"):
        md.ChipMtp(None, None, None, argmax=lambda logits: 42, candidates=True)


@pytest.mark.parametrize("failure", ["preload", "decode", None])
def test_resident_draft_lifetime(failure):
    from types import SimpleNamespace

    events = []
    original = SimpleNamespace(mesh_device="mesh", cache="validated")
    layer = SimpleNamespace(expert_streamer=original)

    class Owner:
        def __init__(self, cache, mesh):
            assert (cache, mesh) == ("validated", "mesh")

        def preload_mtp(self):
            events.append("load")
            if failure == "preload":
                raise ValueError(failure)

        def close(self):
            assert layer.expert_streamer is original
            events.append("close")

    try:
        with md.resident_experts(layer, owner_type=Owner, sync=events.append):
            assert isinstance(layer.expert_streamer, Owner)
            if failure == "decode":
                raise ValueError(failure)
    except ValueError as error:
        assert failure and error.args == (failure,)
    assert layer.expert_streamer is original
    assert events == (["load", "close"] if failure == "preload" else ["load", "mesh", "mesh", "close"])
