"""The trace checks after the captures: one garbage collection for every trace (resident_decode and ttnn's tracker)."""

from __future__ import annotations

import gc
import pathlib

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import resident_decode

TOOLS = pathlib.Path(__file__).resolve().parents[1] / "tools"


class Tracker:
    def __init__(self, *, several: bool = True):
        self.calls = []
        if not several:
            self.verify_all_before_replay = None

    def verify_before_replay(self, trace_id, **kwargs):
        self.calls.append(("one", trace_id, kwargs))

    def verify_all_before_replay(self, trace_ids):
        self.calls.append(("all", tuple(trace_ids)))


def test_the_helper_checks_every_trace_after_one_collection(monkeypatch):
    monkeypatch.delenv(resident_decode.TRACE_VERIFY_GC_EACH_VARIABLE, raising=False)
    tracker = Tracker()
    resident_decode.verify_traces_before_replay(tracker, iter((3, 1, 2)))
    assert tracker.calls == [("all", (3, 1, 2))]


def test_the_switch_restores_one_collection_per_trace(monkeypatch):
    monkeypatch.setenv(resident_decode.TRACE_VERIFY_GC_EACH_VARIABLE, "1")
    tracker = Tracker()
    resident_decode.verify_traces_before_replay(tracker, (3, 1))
    assert tracker.calls == [("one", 3, {}), ("one", 1, {})]


def test_a_tracker_without_the_several_trace_check_is_called_per_trace(monkeypatch):
    monkeypatch.delenv(resident_decode.TRACE_VERIFY_GC_EACH_VARIABLE, raising=False)
    tracker = Tracker(several=False)
    resident_decode.verify_traces_before_replay(tracker, (5,))
    assert tracker.calls == [("one", 5, {})]


@pytest.fixture
def ttnn_tracker(monkeypatch):
    import ttnn._ttnn.operations.trace as trace_ops
    from ttnn.unsafe_allocation_tracker import UnsafeAllocationTracker

    collections, queried, unsafe = [], [], {}
    monkeypatch.setattr(gc, "collect", lambda *args: collections.append(args) or 0)
    monkeypatch.setattr(
        trace_ops,
        "get_unsafe_tracked_ids",
        lambda mesh, trace_id: queried.append(trace_id) or dict(unsafe.get(trace_id, {})),
    )
    monkeypatch.setattr(trace_ops, "drain_retired_traceback_ids", lambda: [], raising=False)
    return UnsafeAllocationTracker(object()), collections, queried, unsafe


def test_ttnn_checks_several_traces_after_one_collection(ttnn_tracker):
    tracker, collections, queried, _ = ttnn_tracker
    tracker.verify_all_before_replay(iter((7, 8, 9)))
    assert (len(collections), queried) == (1, [7, 8, 9])


def test_ttnn_single_trace_check_still_collects_first(ttnn_tracker):
    tracker, collections, queried, _ = ttnn_tracker
    tracker.verify_before_replay(4)
    tracker.verify_before_replay(5, collect=False)
    assert (len(collections), queried) == (1, [4, 5])


def test_ttnn_several_trace_check_still_refuses_a_live_unsafe_buffer(ttnn_tracker, expect_error):
    tracker, collections, queried, unsafe = ttnn_tracker
    unsafe[8] = {1234: "ttnn.add"}
    with expect_error(RuntimeError, "Buffer 1234"):
        tracker.verify_all_before_replay((7, 8, 9))
    assert (len(collections), queried) == (1, [7, 8])


@pytest.mark.parametrize("name", ("qwen38_chat_session.py", "qwen38_lanes_session.py"))
def test_the_chain_and_the_lanes_check_their_traces_through_the_helper(name):
    source = (TOOLS / name).read_text()
    assert "resident_decode.verify_traces_before_replay(" in source
    assert ".verify_before_replay(trace_id)" not in source
