# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The replay's equivalence with the in-loop engine (mtp_replay.py's doc): on the toy backend, a drafter whose cache keeps stale rows past
a rollback gives the same drafts, kept counts and emitted tokens in the engine's rounds as in the table's walk and the host replay.
No device: bin/offchip loop py -m pytest -q .../persistent/test_mtp_replay.py"""

import contextlib

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import mtp_drafts as md
from models.demos.blackhole.qwen38_flash_next.persistent import mtp_replay as rp
from models.demos.blackhole.qwen38_flash_next.persistent import rounds as rd
from models.demos.blackhole.qwen38_flash_next.persistent.test_rounds import PROMPT, Toy


class CacheOps:
    """A fake MTP layer with a K|V cache that is appended by position and rolled back by its length alone, as the QSA module's is: a row
    writes cache[position] from its token, its root and the rows before it, and predicts from the cache below its position.  A rollback
    puts the length back and leaves the stale rows, which the next alignment overwrites.  The prediction is right (the true token two
    ahead) on a hash of the whole cache below it, so a stale row that were read, or a wrong root, token or position, would change it."""

    def __init__(self, truth, right_in: int = 3):
        self.truth, self.right_in = truth, right_in  # truth[i]: the true token at position i
        self.cache, self.live, self.n = {}, set(), 0

    def session(self):
        return contextlib.nullcontext()

    def new_state(self):
        return {"position": 0}

    def close(self, state):
        pass

    def root(self, final):
        h = (self.n, ("root", hash(np.asarray(final, np.float32).tobytes())))
        self.n += 1
        self.live.add(h)
        return h

    def release(self, *handles):
        for h in handles:
            self.live.remove(h)

    def row(self, token, root, state, position, retain, predict):
        assert state["position"] == position
        below = tuple(self.cache[i] for i in range(position))  # only rows below the position are read
        self.cache[position] = hash((below, token, root[1], position))
        h = (self.n, ("residual", self.cache[position]))
        self.n += 1
        self.live.add(h)
        prediction = None
        if predict:
            j = hash(tuple(self.cache[i] for i in range(position + 1)))
            right = j % self.right_in != 0
            prediction = self.truth[position + 2] if right and position + 2 < len(self.truth) else (self.truth[position % len(self.truth)] + 1) % 11
        return {"position": position + 1}, h, prediction

    def snapshot(self, state):
        return dict(state)

    def restore(self, state, snapshot):
        return dict(snapshot)


@pytest.fixture(scope="module")
def greedy():
    return rd.one_row_greedy(Toy(), PROMPT, 130, log=lambda line: None)


def engine_run(greedy, rows, mix="g", new=100, right_in=3):
    truth = PROMPT + greedy.tokens
    ops = CacheOps(truth, right_in)
    drafter = md.MtpDrafter(ops, rows, log=lambda line: None)
    toy = Toy()
    eng = rd.RoundEngine(toy, rows, drafter, greedy, rd.parse_mix(mix), log=lambda line: None)
    return eng.run(new), ops, drafter


def table_for(greedy, right_in=3, k=4):
    truth = PROMPT + greedy.tokens
    ops = CacheOps(truth, right_in)
    drafter = md.MtpDrafter(ops, k + 1, log=lambda line: None)
    return rp.build_table(drafter, greedy, k, log=lambda line: None), ops, drafter


def sig(result):
    return [(r.position, r.drafts, r.accepted, r.emitted) for r in result.rounds if r.kind == "group"]


@pytest.mark.parametrize("rows", [2, 3, 4, 5])
def test_the_replay_plays_the_engines_rounds(rows, greedy):
    table, _, _ = table_for(greedy)
    live, _, _ = engine_run(greedy, rows)
    played = rp.replay(table, greedy, rows, 100)
    assert sig(live) == sig(played) and live.emitted == played.emitted == greedy.tokens[: len(live.emitted)]
    assert live.histogram(rows) == played.histogram(rows) and live.tokens_per_round() == played.tokens_per_round()


@pytest.mark.parametrize("mix", ["g,g,o", "o,g,g,g", "g,o"])
def test_the_drafts_at_a_position_do_not_depend_on_the_rounds_before_it(mix, greedy):
    table, _, _ = table_for(greedy)
    live, _, _ = engine_run(greedy, 5, mix)
    groups = [r for r in live.rounds if r.kind == "group"]
    assert groups and all(r.drafts == table.drafts[r.position][:4] for r in groups)
    for r in groups:
        assert r.accepted == mtp5_accept(r.drafts, [greedy.tokens[len(r.emitted) * 0 + (r.position - len(PROMPT) + 1) + i] for i in range(5)])


def mtp5_accept(drafts, argmaxes):
    from models.demos.blackhole.qwen38_flash_next.persistent import mtp5

    return mtp5.accept_greedy(drafts, argmaxes)[0]


def test_the_cache_the_layer_reads_after_the_engine_run_is_the_walks_below_the_position(greedy):
    table, walk_ops, _ = table_for(greedy)
    live, ops, drafter = engine_run(greedy, 5, "g")
    p = drafter.position
    assert all(ops.cache[i] == walk_ops.cache[i] for i in range(p)), "the committed rows are the same cache rows, rollbacks or not"
    drafter.propose(live.emitted, 4)  # extension rows past the position: stale after the rollback, and nothing below the position changes
    assert [i for i in ops.cache if i >= p] and drafter.position == p
    assert all(ops.cache[i] == walk_ops.cache[i] for i in range(p))


def test_fewer_rows_make_the_same_first_drafts(greedy):
    t4, _, _ = table_for(greedy, k=4)
    t2, _, _ = table_for(greedy, k=2)
    assert all(t4.drafts[p][:2] == t2.drafts[p] for p in t2.drafts)


def test_a_wrong_root_or_a_missing_residual_changes_the_drafts_and_is_refused(greedy):
    table, _, _ = table_for(greedy)
    broken = rounds_copy(greedy)
    broken.finals = dict(greedy.finals)
    broken.finals[len(PROMPT) + 5] = greedy.finals[len(PROMPT) + 5] + 1.0
    other, _, _ = table_for(broken)
    assert other.drafts != table.drafts
    short = rounds_copy(greedy)
    short.finals = {p: v for p, v in greedy.finals.items() if p < len(PROMPT)}
    with pytest.raises(ValueError, match="residuals"):
        table_for(short)


def rounds_copy(g):
    return rd.Greedy(list(g.prompt), list(g.tokens), dict(g.hashes), g.finals)


def test_the_hit_rates_and_stats_lines(greedy):
    table, _, drafter = table_for(greedy)
    hits = rp.hit_rates(table, greedy, 100)
    assert len(hits) == 4 and all(0 <= r <= t and t > 90 for r, t in hits)
    text = "\n".join(rp.stats_lines(table, greedy, 100))
    for rows in (2, 3, 5):
        assert f"R={rows}:" in text
    assert "tokens a round" in text and "d_1" in text


def test_the_table_and_greedy_round_trip_through_npz(tmp_path, greedy):
    table, _, _ = table_for(greedy)
    table.save(tmp_path / "t.npz")
    back = rp.DraftTable.load(tmp_path / "t.npz")
    assert back.drafts == table.drafts and back.prompt_len == table.prompt_len
    greedy.save(tmp_path / "g.npz")
    g = rd.Greedy.load(tmp_path / "g.npz")
    assert g.tokens == greedy.tokens and set(g.finals) == set(greedy.finals) and all(np.array_equal(g.finals[p], greedy.finals[p]) for p in g.finals)
    assert rp.replay(back, g, 3, 80).emitted == rp.replay(table, greedy, 3, 80).emitted


def test_the_greedy_decode_saves_the_targets_residual_at_every_position(greedy):
    assert sorted(greedy.finals) == list(range(len(PROMPT) + len(greedy.tokens) - 1))


def test_replay_refuses_more_tokens_than_the_decode_has(greedy):
    table, _, _ = table_for(greedy)
    with pytest.raises(ValueError, match="need"):
        rp.replay(table, greedy, 5, 128)
    with pytest.raises(ValueError):
        rp.replay(table, greedy, 1, 10)


def test_main_replay_prints_the_stats(tmp_path, greedy, capsys):
    table, _, _ = table_for(greedy)
    table.save(tmp_path / "t.npz")
    greedy.save(tmp_path / "g.npz")
    assert rp.main(["replay", "--greedy", str(tmp_path / "g.npz"), "--table", str(tmp_path / "t.npz"), "--new", "100"]) == 0
    out = capsys.readouterr().out
    assert "R=2:" in out and "R=5:" in out
