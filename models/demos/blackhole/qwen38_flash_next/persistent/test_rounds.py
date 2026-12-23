# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""rounds.py's engine on a toy backend: a hash-chain model whose one-row step and R-row verify pass compute the same numbers from the
committed state, so the engine's emitted tokens equal the one-row decode's exactly when it accepts, commits and emits as it should.
No device: bin/offchip loop py -m pytest -q .../persistent/test_rounds.py"""

import hashlib

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import rounds as rd
from models.demos.blackhole.qwen38_flash_next.persistent import rows_full as rf

VOCAB = 11
PROMPT = list(range(100, 151))  # 51 tokens, the served prompt's length


def _row(state: bytes, token: int, position: int):
    h = hashlib.sha256(state + token.to_bytes(4, "little") + position.to_bytes(4, "little")).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
    logits = rng.standard_normal(VOCAB).astype(np.float32)
    return rf.Row(logits=logits, hidden=logits * 2, final=logits * 3), h


class Toy(rf.Backend):
    """The committed state is a hash chain of (token, position); a verify pass computes R rows from it and leaves it alone."""

    def __init__(self, leak: bool = False, drop_restore: bool = False):
        self.state, self.position, self.slots, self.on_rows, self.calls = b"", 0, None, False, []
        self.leak, self.drop_restore = leak, drop_restore

    def step(self, token, position, observe):
        assert position == self.position, f"a one-row step at {position} on a state at {self.position}"
        if self.on_rows and not self.drop_restore:
            raise AssertionError("P_1 after P_R without the restore program")
        row, self.state = _row(self.state, token, position)
        self.position += 1
        self.calls.append(("step", position))
        return row

    def group(self, tokens, position, observe):
        assert position == self.position, f"a group at {position} on a state at {self.position}"
        state, rows, self.slots = self.state, [], []
        for r, token in enumerate(tokens):
            row, state = _row(state, token, position + r)
            rows.append(row)
            self.slots.append(state)
        self.on_rows = True
        self.calls.append(("group", position, len(tokens)))
        return rows

    def commit(self, position, n):
        self.state = self.slots[-1 if self.leak else n - 1]
        self.position += n
        self.calls.append(("commit", position, n))

    def restore(self):
        self.on_rows = False
        self.calls.append(("restore",))


@pytest.fixture(scope="module")
def greedy():
    return rd.one_row_greedy(Toy(), PROMPT, 120, log=lambda line: None)


def engine(rows, greedy, corrupt="4,0,2,1x,3,r", mix="g", toy=None, check=True):
    toy = toy or Toy()
    drafter = rd.Oracle(greedy, rd.parse_corruption(corrupt), seed=3)
    return toy, rd.RoundEngine(toy, rows, drafter, greedy, rd.parse_mix(mix), log=lambda line: None, check_logits=check)


def test_the_one_row_decode_is_free_running_and_hashed(greedy):
    assert len(greedy.tokens) == 120 and greedy.prompt == PROMPT
    assert sorted(greedy.hashes) == list(range(50, 50 + 120)), "the prompt's last position and the position of every step that gave a token"
    again = rd.one_row_greedy(Toy(), PROMPT, 120, log=lambda line: None)
    assert again.tokens == greedy.tokens and again.hashes == greedy.hashes


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("corrupt", ["4,0,2,1x,3,r", "0", "0x", "9", "r", "1,2,3,4", "2x,3x"])
def test_the_emitted_tokens_are_the_one_row_decodes(rows, corrupt, greedy):
    toy, eng = engine(rows, greedy, corrupt)
    result = eng.run(96)
    assert result.emitted == greedy.tokens[: len(result.emitted)] and len(result.emitted) >= 96
    assert result.checked_logits > 0
    # the state the engine leaves is the one-row decode's at the same position
    ref = Toy()
    for t, token in enumerate(PROMPT + greedy.tokens[: len(result.emitted) - 1]):
        ref.step(token, t, False)
    assert toy.state == ref.state and toy.position == ref.position


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_every_number_of_kept_drafts_and_every_rejection_position_is_exercised(rows, greedy):
    spec = ",".join(str(a) for a in range(rows)) + "," + ",".join(f"{a}x" for a in range(rows))
    toy, eng = engine(rows, greedy, spec)
    result = eng.run(110)
    kept = [r.accepted for r in result.rounds if r.kind == "group"]
    assert set(kept) == set(range(rows)), kept
    for r, spec_entry in zip([r for r in result.rounds if r.kind == "group"], spec.split(",") * 20):
        want = int(spec_entry.rstrip("x"))
        assert r.accepted == min(want, rows - 1), (r, spec_entry)
        assert len(r.emitted) == r.accepted + 1 and r.emitted[-1] == r.argmaxes[r.accepted]
    assert {c[2] for c in toy.calls if c[0] == "commit"} == set(range(1, rows + 1))


def test_all_kept_gives_the_bonus_token_and_none_kept_one_token(greedy):
    _, eng = engine(5, greedy, "9")
    res = eng.run(60)
    assert all(r.accepted == 4 and len(r.emitted) == 5 for r in res.rounds if r.kind == "group" and r.position < 51 + 50)
    _, eng = engine(5, greedy, "0")
    res = eng.run(40)
    assert all(r.accepted == 0 and len(r.emitted) == 1 for r in res.rounds)


@pytest.mark.parametrize("mix", ["g,o", "g,g,o", "o,g", "o,o,g,g,g", "o"])
def test_one_row_steps_between_rounds_run_the_restore_program_first(mix, greedy):
    toy, eng = engine(3, greedy, "1,0,2,r", mix)
    result = eng.run(80)
    assert result.emitted == greedy.tokens[: len(result.emitted)]
    kinds = [c[0] for c in toy.calls]
    for i, k in enumerate(kinds):
        if k == "step" and i and kinds[i - 1] == "commit":
            raise AssertionError("a one-row step straight after a commit without the restore program")
    if "g" in mix:
        assert any(kinds[i] == "restore" for i in range(len(kinds)))


def test_a_commit_that_keeps_a_rejected_row_is_caught_in_the_round_after(greedy):
    _, eng = engine(3, greedy, "0,1,2", toy=Toy(leak=True))
    with pytest.raises(rd.Mismatch, match="logits of the row at position|emitted"):
        eng.run(60)


def test_wrong_drafts_that_would_be_accepted_by_a_buggy_accept_are_caught(greedy, monkeypatch):
    monkeypatch.setattr(rd.mtp5, "accept_greedy", lambda drafts, argmaxes: (len(drafts), argmaxes[-1]))
    _, eng = engine(4, greedy, "0")
    with pytest.raises(rd.Mismatch):
        eng.run(40)


def test_an_engine_that_forgets_the_restore_is_caught_by_the_backend(greedy):
    toy = Toy()
    toy.on_rows = False
    _, eng = engine(3, greedy, "2", "g,o", toy=toy)
    eng.backend.restore = lambda: None  # the engine's restore does nothing: P_1 after P_R
    with pytest.raises(AssertionError, match="restore"):
        eng.run(40)


def test_the_logit_check_is_off_when_asked(greedy):
    _, eng = engine(3, greedy, "r", check=False)
    assert eng.run(50).checked_logits == 1


def test_too_few_of_the_one_row_decodes_tokens_is_refused(greedy):
    _, eng = engine(5, greedy)
    with pytest.raises(ValueError, match="need"):
        eng.run(118)


def test_parse_corruption_and_mix():
    assert rd.parse_corruption("4,0,2x, r") == [("one", 4), ("one", 0), ("rest", 2), ("r", None)]
    assert rd.parse_mix("g, o,g") == ["g", "o", "g"]
    for bad in ("", "x", "1y", "-1"):
        with pytest.raises(ValueError):
            rd.parse_corruption(bad)
    for bad in ("", "g,x"):
        with pytest.raises(ValueError):
            rd.parse_mix(bad)


def test_the_oracle_drafts_are_the_next_tokens_and_a_wrong_one_differs(greedy):
    o = rd.Oracle(greedy, rd.parse_corruption("9,1,0x"))
    m = 20
    emitted = greedy.tokens[:m]
    assert o.propose(emitted, 4) == greedy.tokens[m : m + 4]
    d = o.propose(emitted, 4)
    assert d[:1] == greedy.tokens[m : m + 1] and d[1] != greedy.tokens[m + 1] and d[2:] == greedy.tokens[m + 2 : m + 4]
    d = o.propose(emitted, 4)
    assert all(x != y for x, y in zip(d, greedy.tokens[m : m + 4]))
    assert all(t in greedy.prompt for t in d), "a wrong draft is a valid token of the prompt"


def test_greedy_round_trips_through_npz(tmp_path, greedy):
    greedy.save(tmp_path / "g.npz")
    back = rd.Greedy.load(tmp_path / "g.npz")
    assert back.prompt == greedy.prompt and back.tokens == greedy.tokens and back.hashes == greedy.hashes


def test_argmax_takes_the_first_of_equal_logits_and_hashes_are_of_float32():
    assert rd.argmax_token(np.array([1, 3, 3, 2], np.float32)) == 1
    assert rd.logits_hash(np.array([1.0, 2.0])) == rd.logits_hash(np.array([1.0, 2.0], np.float32))
    assert rd.logits_hash(np.array([1.0, 2.0])) != rd.logits_hash(np.array([1.0, 2.5]))


def test_summary_counts(greedy):
    _, eng = engine(3, greedy, "0,2,1")
    res = eng.run(40)
    text = rd.summary(res, 3)[0]
    assert f"{len(res.emitted)} tokens in" in text and "drafts kept per round (0 to 2)" in text


def test_main_refuses_a_bad_schedule(tmp_path):
    with pytest.raises(SystemExit):
        rd.main(["oracle", "--rows", "3", "--greedy", str(tmp_path / "none.npz"), "--new", "10", "--out", str(tmp_path), "--corrupt", "z"])


def test_the_chip_entry_points_pass_what_the_backends_builder_takes():
    """rounds.py and mtp_replay.py build the chips' objects, which no off-chip test runs: every keyword they pass to ChipBackend.served,
    ChipMtp, DraftRoom and TtnnRoomOps exists in the callee's signature, and every attribute of the backend they read is one it sets."""

    import ast
    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import draft_room, mtp_drafts, mtp_replay

    targets = {"served": rf.ChipBackend.served, "ChipMtp": mtp_drafts.ChipMtp, "MtpDrafter": mtp_drafts.MtpDrafter,
               "TtnnRoomOps": draft_room.TtnnRoomOps, "DraftRoom": draft_room.DraftRoom}
    for module in (rd, mtp_replay, rf):
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                if name in targets:
                    params = inspect.signature(targets[name]).parameters
                    for kw in node.keywords:
                        assert kw.arg in params, f"{module.__name__}: {name}({kw.arg}=...) is not a parameter of {name}"
    backend = rf.ChipBackend()
    for attr in ("room", "mtp_components", "builder", "model", "harness", "timeout", "ple_rollback"):
        assert hasattr(backend, attr), attr


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_invalid_cost(bad):
    with pytest.raises(ValueError):
        rd.stop_drafting(bad, 5, 30, 0, 0)


def test_fallback_never_runs_an_unwinnable_drafter(greedy, monkeypatch):
    toy, eng = engine(3, greedy)
    for hook in ("start", "observe", "propose"):
        monkeypatch.setattr(eng.drafter, hook, lambda *args: pytest.fail("drafting was disabled"))
    result = eng.run(32, cost_steps=3)
    assert result.emitted == greedy.tokens[:32]
    assert all(r.kind == "one" for r in result.rounds)


@pytest.mark.parametrize("corrupt,groups", [("0", 8), ("4", 6)])
def test_fallback_uses_completed_groups_and_remaining_budget(greedy, corrupt, groups):
    toy, eng = engine(5, greedy, corrupt)
    result = eng.run(33, cost_steps=2.5)
    assert result.emitted == greedy.tokens[:33]
    assert [r.kind for r in result.rounds[:groups]] == ["group"] * groups
    assert result.rounds[groups:] and all(r.kind == "one" for r in result.rounds[groups:])
    assert not eng.on_rows


def test_cumulative_gate_retains_early_gains():
    assert not rd.stop_drafting(2.5, 5, 60, 16, 48)
    assert rd.stop_drafting(2.5, 5, 60, 16, 40)
    assert not rd.stop_drafting(2.5, 5, 60, 7, 7)


def test_cost_model_charges_tail_and_clips_tokens(greedy):
    from models.demos.blackhole.qwen38_flash_next.persistent import round_cost as rc

    _, eng = engine(5, greedy, "4")
    records = eng.run(8).rounds
    n, spare, fixed, fallback = rc.budget(records, 5, 7, 1)
    assert n == 2 and spare == pytest.approx(7 * rc.STEP / 2 - rc.VERIFY[5])
    assert fixed == 2 * (rc.VERIFY[5] + 1)
    assert fallback == pytest.approx(rc.VERIFY[5] + 1 + 2 * rc.STEP)
    with pytest.raises(ValueError):
        rc.budget(records[:1], 5, 7, 1)
