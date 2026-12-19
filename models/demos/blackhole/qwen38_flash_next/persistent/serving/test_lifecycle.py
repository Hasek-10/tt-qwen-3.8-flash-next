# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the request lifecycle, the step watchdog and the failure policy (serving/lifecycle.py)."""

from __future__ import annotations

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent.serving import lifecycle as lc
from models.demos.blackhole.qwen38_flash_next.persistent.serving import position as pos


def ready_life(allocated=256, **tracker):
    life = lc.RequestLifecycle(pos.PositionTracker(allocated, **tracker))
    life.preparing()
    life.ready()
    return life


def test_teacher_forced_request():
    life = ready_life()
    assert life.health() == (200, {"status": "ready", "phase": "ready", "position": 0, "persistent_from": None})
    assert life.begin(10) is lc.Phase.PREFILLING
    life.persistent_prefill_start()
    for _ in range(9):
        life.stepped()
    life.prefilled(9, by="persistent")
    assert life.phase is lc.Phase.DECODING
    life.stepped()  # the prompt's last token: the first decode step
    life.stepped(5)
    life.finished("length")
    assert life.phase is lc.Phase.READY and life.tracker.position == 15 and life.tracker.persistent_from == 0


def test_follow_up_turn_continues_on_the_persistent_path():
    life = ready_life()
    life.begin(4)
    life.persistent_prefill_start()
    life.stepped(3)
    life.prefilled(3, by="persistent")
    life.stepped(2)
    life.finished("stop")
    # the next prompt extends the committed 5 tokens: no reset, no new takeover
    assert life.begin(9, reused=5) is lc.Phase.PREFILLING
    life.persistent_prefill_start()
    assert life.tracker.persistent_from == 0
    life.stepped(3)
    life.prefilled(8, by="persistent")


def test_production_prefill_then_handover():
    life = ready_life(block_boundary_takeover=False)
    life.begin(42)
    life.prefilled(41, by="production")
    assert life.phase is lc.Phase.HANDOFF
    life.handed_over()
    assert life.tracker.persistent_from == 41
    life.stepped()
    life.hand_back()
    assert life.tracker.persistent_from is None
    life.finished("length")


def test_illegal_transitions():
    life = ready_life()
    with pytest.raises(lc.LifecycleError):
        life.handed_over()
    with pytest.raises(lc.LifecycleError):
        life.stepped()
    life.begin(3)
    with pytest.raises(lc.LifecycleError):
        life.begin(3)
    with pytest.raises(lc.LifecycleError):
        life.prefilled(5, by="persistent")  # no persistent steps were taken


def test_hang_marks_unhealthy_and_exits_for_a_recorded_reset():
    life = ready_life()
    life.begin(3)
    life.persistent_prefill_start()
    decision = life.fail(lc.FailureKind.HANG, "layer 7 launch at position 1")
    assert life.phase is lc.Phase.UNHEALTHY
    assert decision.poison and decision.unhealthy and decision.exit_status == 1
    assert decision.bounded_close_seconds == lc.HANG_CLOSE_SECONDS and decision.board_reset == "supervisor"
    status, body = life.health()
    assert status == 503 and "layer 7" in body["reason"]
    with pytest.raises(lc.LifecycleError):
        life.recover()
    with pytest.raises(lc.LifecycleError):
        life.begin(3)
    life.stop()


def test_device_error_poisons_like_production():
    life = ready_life()
    life.begin(2)
    decision = life.fail(lc.FailureKind.DEVICE_ERROR, "generic_op raised")
    assert decision.poison and decision.exit_status == 1 and decision.bounded_close_seconds is None


def test_request_error_and_refused_handover_recover():
    life = ready_life()
    decision = life.fail(lc.FailureKind.REQUEST_ERROR, "prompt too long")
    assert decision.http_status == 400 and not decision.poison and life.phase is lc.Phase.FAILED
    life.recover()
    assert life.accepting
    life.begin(10)
    life.prefilled(9, by="production")
    decision = life.fail(lc.FailureKind.HOST_BEFORE_ENQUEUE, "handover at 9: block boundary")
    assert not decision.poison and decision.exit_status is None
    life.recover()
    assert life.accepting


def test_second_failure_is_refused():
    life = ready_life()
    life.fail(lc.FailureKind.REQUEST_ERROR, "first")
    with pytest.raises(lc.LifecycleError):
        life.fail(lc.FailureKind.DEVICE_ERROR, "second")


def test_watchdog_deadlines():
    w = lc.StepWatchdog(factor=50, floor_seconds=2, ceiling_seconds=300)
    assert w.deadline_for(0.0102) == 2.0  # a 10 ms step: the floor
    assert w.deadline_for(0.1) == 5.0
    assert w.deadline_for(10.0) == 300.0  # the server's --stall-seconds
    deadline = w.arm(100.0, 0.0102, "step at 5")
    assert deadline == 102.0
    with pytest.raises(lc.LifecycleError):
        w.arm(100.5, 0.0102, "again")
    assert w.overdue(101.9) is None
    assert "step at 5" in w.overdue(102.5)
    assert w.done(100.25) == 0.25 and w.completed == 1
    assert w.overdue(1e9) is None


def test_allowed_table_is_closed():
    for source, targets in lc.ALLOWED.items():
        assert isinstance(source, lc.Phase) and all(isinstance(t, lc.Phase) for t in targets)
    assert set(lc.ALLOWED) == set(lc.Phase)
    assert lc.ALLOWED[lc.Phase.STOPPED] == frozenset()
