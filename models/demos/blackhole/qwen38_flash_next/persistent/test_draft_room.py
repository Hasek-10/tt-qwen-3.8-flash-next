# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""DraftRoom's control flow over a fake adapter, and the engine's switch back to P_1 for a drafter that needs the room.
No device: bin/offchip loop py -m pytest -q .../persistent/test_draft_room.py"""

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import draft_room as dr
from models.demos.blackhole.qwen38_flash_next.persistent import rounds as rd
from models.demos.blackhole.qwen38_flash_next.persistent.test_rounds import PROMPT, Toy

HUB, SIZE = 1000, 500


class FakeOps:
    size = SIZE

    def __init__(self, rows=None, fail_alloc=False):
        self.rows = rows if rows is not None else [(HUB, SIZE), (HUB + SIZE, 64), (HUB + SIZE + 64, 256)]
        self.calls, self.fail_alloc = [], fail_alloc

    def address(self):
        return HUB

    def l1_map(self):
        return list(self.rows)

    def save(self):
        self.calls.append("save")
        return "saved"

    def read_rings(self):
        self.calls.append("read_rings")
        return "rings"

    def free(self):
        self.calls.append("free")

    def alloc(self, saved):
        if self.fail_alloc:
            raise RuntimeError("the hub range came back elsewhere")
        self.calls.append(("alloc", saved))

    def reset(self):
        self.calls.append("reset")

    def write_rings(self, rings):
        self.calls.append(("write_rings", rings))


def test_the_hub_range_is_saved_freed_and_put_back_with_its_state():
    ops = FakeOps()
    room = dr.DraftRoom(ops)
    with room.freed():
        ops.calls.append("body")
    assert ops.calls == ["save", "read_rings", "free", "body", ("alloc", "saved"), "reset", ("write_rings", "rings")]
    assert room.frees == 1 and not room.released


def test_nested_hooks_pass_through():
    ops = FakeOps()
    room = dr.DraftRoom(ops)
    with room.freed():
        with room.freed():
            ops.calls.append("inner")
    assert ops.calls.count("free") == 1 and ops.calls.count("save") == 1 and "inner" in ops.calls


def test_a_layout_with_a_buffer_below_the_hub_range_is_refused_before_anything_is_freed():
    ops = FakeOps(rows=[(900, 64), (HUB, SIZE), (HUB + SIZE, 64)])
    room = dr.DraftRoom(ops)
    assert "not the lowest L1 buffer" in room.layout()
    with pytest.raises(RuntimeError, match="cannot be freed alone"):
        with room.freed():
            pass
    assert ops.calls == []


def test_a_gap_above_the_hub_range_is_refused_too():
    room = dr.DraftRoom(FakeOps(rows=[(HUB, SIZE), (HUB + SIZE + 128, 64)]))
    assert "free bytes lie between" in room.layout()


def test_the_lowest_buffer_above_is_what_the_programs_may_use():
    assert dr.DraftRoom(FakeOps()).lowest_above() == HUB + SIZE


def test_a_failed_hook_still_puts_everything_back_and_raises_its_own_error():
    ops = FakeOps()
    room = dr.DraftRoom(ops)
    with pytest.raises(ValueError, match="the hook"):
        with room.freed():
            raise ValueError("the hook failed")
    assert ops.calls[-3:] == [("alloc", "saved"), "reset", ("write_rings", "rings")] and not room.released


def test_a_restore_that_fails_is_logged_and_the_hooks_error_wins():
    logs = []
    ops = FakeOps(fail_alloc=True)
    room = dr.DraftRoom(ops, log=logs.append)
    with pytest.raises(ValueError, match="the hook"):
        with room.freed():
            raise ValueError("the hook failed")
    assert any("not restored" in line for line in logs)
    ops = FakeOps(fail_alloc=True)
    with pytest.raises(RuntimeError, match="came back elsewhere"):
        with dr.DraftRoom(ops).freed():
            pass


class NeedsP1(rd.Drafter):
    """A drafter whose hooks need the one-row program in: the engine must have restored P_1 before each."""

    needs_p1 = True

    def __init__(self, toy):
        self.toy, self.seen = toy, []

    def start(self, prompt, finals, first):
        self.seen.append(("start", self.toy.on_rows))

    def propose(self, emitted, k):
        self.seen.append(("propose", self.toy.on_rows))
        return [0] * k

    def observe(self, record, rows):
        self.seen.append(("observe", self.toy.on_rows))


@pytest.mark.parametrize("mix", ["g", "g,g,o"])
def test_the_engine_switches_back_to_p1_before_a_drafters_hooks(mix):
    greedy = rd.one_row_greedy(Toy(), PROMPT, 60, log=lambda line: None)
    toy = Toy()
    drafter = NeedsP1(toy)
    res = rd.RoundEngine(toy, 3, drafter, greedy, rd.parse_mix(mix), log=lambda line: None).run(40)
    assert res.emitted == greedy.tokens[: len(res.emitted)]
    assert drafter.seen and all(not on_rows for _, on_rows in drafter.seen), "P_R was in during a hook"
    kinds = [c[0] for c in toy.calls]
    for i, k in enumerate(kinds):
        if k == "commit":
            assert kinds[i + 1] == "restore", "a commit is followed by the restore program when the drafter needs P_1"


def test_a_drafter_that_does_not_need_p1_leaves_p_r_in():
    greedy = rd.one_row_greedy(Toy(), PROMPT, 60, log=lambda line: None)
    toy = Toy()
    rd.RoundEngine(toy, 3, rd.Oracle(greedy, rd.parse_corruption("9")), greedy, ["g"], log=lambda line: None).run(30)
    kinds = [c[0] for c in toy.calls]
    assert "restore" not in kinds


def test_grouped_room_restores_after_failed_proposal():
    from types import SimpleNamespace as NS

    room = dr.DraftRoom(FakeOps())
    calls = []
    rig = NS(pause_group=lambda: ["ring"], resume_group=calls.append, extra={"proj_in": 123})
    rows = NS(rig=rig, inside=True, pending=None)
    with pytest.raises(ValueError, match="failed proposal"):
        with room.grouped(rows), room.freed():
            assert room.released
            raise ValueError("failed proposal")
    assert not room.released and calls == [["ring"]] and rows.proj_in == 123
    rows.pending = (51, {})
    with pytest.raises(RuntimeError, match="committed"):
        with room.grouped(rows):
            pytest.fail("loan before commit")


@pytest.mark.parametrize("handoff", ["shared", "direct"])
@pytest.mark.parametrize("mix,cost", [("g", 0), ("g,g,o", 0), ("g", 2.5)])
def test_adjacent_hooks_share_only_until_next_group(handoff, mix, cost):
    from types import SimpleNamespace as NS

    greedy = rd.one_row_greedy(Toy(), PROMPT, 64, log=lambda line: None)
    toy = Toy()
    toy.room = dr.DraftRoom(FakeOps())
    calls = []
    rig = NS(pause_group=lambda: [1], resume_group=calls.append, extra={})
    toy.rows = NS(rig=rig, inside=True, pending=None)
    drafter = NeedsP1(toy)
    result = rd.RoundEngine(toy, 3, drafter, greedy, rd.parse_mix(mix), log=lambda line: None).run(
        40, cost_steps=cost, handoff=handoff)
    assert result.emitted == greedy.tokens[:len(result.emitted)]
    assert not toy.on_rows and not toy.room.released
    pairs = sum(a.kind == b.kind == "group" for a, b in zip(result.rounds, result.rounds[1:]))
    assert toy.room.frees == pairs and pairs > 0
    assert len(calls) == (pairs if handoff == "direct" else 0)
