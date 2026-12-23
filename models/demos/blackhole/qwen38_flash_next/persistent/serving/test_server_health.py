# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Health, the step watchdog and the bounded close in the persistent mode (SERVING.md section 4.3), without a device.

The watchdog's logic runs on fake clocks; its threads run on short real deadlines. ``/health`` is asked over HTTP from
a real ``Qwen38ChatHTTPServer`` with a stand-in session.
"""

from __future__ import annotations

import ast
import http.client
import inspect
import json
import textwrap
import threading
import time
import types

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.qwen38_flash_next.persistent.serving import lifecycle as lc  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.serving import server_mode  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as server  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session  # noqa: E402


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def watch(clock, *, expected=0.2, ceiling=300.0):
    return lc.DeviceWaitWatch(lc.StepWatchdog(ceiling_seconds=ceiling), expected, clock=clock)


# ------------------------------------------------------------------------------------------------ the watch
def test_the_deadline_is_the_policys_and_the_units_are_counted():
    clock = Clock()
    w = watch(clock)
    assert w.deadline_seconds == 10.0  # 50 times 0.2 s
    assert watch(clock, expected=0.01).deadline_seconds == 2.0  # never under the floor
    assert watch(clock, expected=10.0, ceiling=120.0).deadline_seconds == 120.0  # never over --stall-seconds
    w.begin("event_synchronize")
    clock.now += 0.5
    assert w.overdue() is None and w.status()["in_flight"] == {"what": "event_synchronize", "seconds": 0.5}
    w.end()
    assert w.status() == {"deadline_seconds": 10.0, "expected_seconds": 0.2, "completed": 1, "longest_seconds": 0.5, "in_flight": None}


def test_a_unit_past_its_deadline_is_overdue_and_says_what_and_how_long():
    clock = Clock()
    w = watch(clock)
    w.begin("execute_tail (57 tokens committed)")
    clock.now += 10.5
    assert w.overdue() == "execute_tail (57 tokens committed) not done 10.5 s after it was enqueued"


def test_nested_calls_are_one_unit():
    clock = Clock()
    w = watch(clock)
    w.begin("reset_and_seed")
    w.begin("write_token_row")  # the chain's reset writes the token row itself
    w.end()
    clock.now += 11.0
    assert "reset_and_seed" in w.overdue()  # still the outer unit, timed from its start
    w.end()
    assert w.status()["completed"] == 1 and w.overdue() is None


# ------------------------------------------------------------------------------------------------ the chain's calls
class Chain:
    """The shape of ``Qwen38TracedChain``'s per-step primitives: methods, two static ones, one that calls another."""

    def __init__(self, log):
        self.log = log

    def write_token_row(self, token_id):
        self.log.append(("write_token_row", token_id))

    def execute_head(self, residue):
        self.log.append(("execute_head", residue))

    def execute_tail(self, residue):
        raise RuntimeError("a device error")

    @staticmethod
    def event_synchronize(event):
        return f"synchronized {event}"

    @staticmethod
    def pending_value(pending):
        return pending + 1

    def read_token_row(self):
        return 7

    def reset_and_seed(self, token_id):
        self.write_token_row(token_id)
        return "reset"

    def close(self):
        return "closed"


def test_the_chains_device_calls_are_bracketed_and_nothing_else_is():
    clock, log, seen = Clock(), [], []
    w = watch(clock)
    begin, end = w.begin, w.end
    w.begin = lambda what: seen.append(("begin", what)) or begin(what)
    w.end = lambda: seen.append(("end",)) or end()
    chain = Chain(log)
    wrapped = lc.watch_chain(chain, w, where=lambda: f"{len(log)} tokens committed")
    assert wrapped == ["write_token_row", "execute_head", "execute_tail", "event_synchronize", "pending_value", "read_token_row", "reset_and_seed"]
    assert set(wrapped) <= set(lc.WATCHED_CHAIN_CALLS) and "close" not in chain.__dict__
    assert chain.event_synchronize("e1") == "synchronized e1" and chain.pending_value(4) == 5 and chain.read_token_row() == 7
    assert seen[:2] == [("begin", "event_synchronize (0 tokens committed)"), ("end",)]
    assert chain.reset_and_seed(3) == "reset" and log == [("write_token_row", 3)]
    assert w.status()["completed"] == 4  # the reset and the row write inside it are one unit
    with pytest.raises(RuntimeError, match="a device error"):
        chain.execute_tail(1)
    assert w.status()["in_flight"] is None and w.status()["completed"] == 5  # an error ends its unit: it came back


def test_the_watched_calls_are_the_chains_own_per_step_primitives():
    for name in lc.WATCHED_CHAIN_CALLS:
        assert callable(getattr(session.Qwen38TracedChain, name)), name
    # every call the greedy loop and the forced step make on the chain is a watched one
    for function in (session.Qwen38ChatSession._generate, session.Qwen38ChatSession._forced_step, session.Qwen38ChatSession._prefill):
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        used = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and ast.unparse(node.func.value) == "self.chain"}
        assert used and used - {"write_mtp_next_token"} <= set(lc.WATCHED_CHAIN_CALLS), (function.__name__, used)


def test_the_watchdogs_unit_is_the_longest_run_between_two_device_waits():
    assert server_mode.WATCHED_STEPS == session.PREFILL_EVENT_INTERVAL
    w = lc.DeviceWaitWatch(lc.StepWatchdog(), server_mode.WATCHED_STEPS * server_mode.EXPECTED_STEP_SECONDS)
    assert 2.0 < w.deadline_seconds < 10.0  # seconds, against the stall watchdog's 300


# ------------------------------------------------------------------------------------------------ the monitor
def test_the_monitor_decides_once_and_the_decision_is_the_policys_for_a_hang():
    clock, decisions = Clock(), []
    w = watch(clock)
    monitor = lc.HangMonitor(w, decisions.append)
    w.begin("event_synchronize (12 tokens committed)")
    assert monitor.check() is None and not decisions
    clock.now += 11.0
    decision = monitor.check()
    assert decisions == [decision] and monitor.check() is decision and len(decisions) == 1
    assert decision == lc.decide(lc.FailureKind.HANG, "event_synchronize (12 tokens committed) not done 11.0 s after it was enqueued", phase=lc.Phase.DECODING)
    assert (decision.http_status, decision.poison, decision.unhealthy, decision.exit_status) == (500, True, True, 1)
    assert decision.bounded_close_seconds == lc.HANG_CLOSE_SECONDS == 30.0 and decision.board_reset == "supervisor"
    assert decision.reason.startswith("device hang: event_synchronize")


def test_the_monitors_thread_sees_a_call_that_never_comes_back():
    w = lc.DeviceWaitWatch(lc.StepWatchdog(factor=1.0, floor_seconds=0.05), 0.05)
    seen = threading.Event()
    decisions = []
    monitor = lc.HangMonitor(w, lambda decision: decisions.append(decision) or seen.set(), poll_seconds=0.01).start()
    try:
        w.begin("event_synchronize")
        assert seen.wait(5.0), "the monitor did not report the hang"
        assert decisions[0].reason.startswith("device hang: event_synchronize not done")
    finally:
        monitor.stop()


def test_a_healthy_run_is_never_called_a_hang():
    w = lc.DeviceWaitWatch(lc.StepWatchdog(factor=1.0, floor_seconds=0.5), 0.5)
    decisions = []
    monitor = lc.HangMonitor(w, decisions.append, poll_seconds=0.005).start()
    try:
        for _ in range(50):
            w.begin("step")
            time.sleep(0.001)
            w.end()
    finally:
        monitor.stop()
    assert not decisions and w.status()["completed"] == 50


def test_the_mode_starts_the_watchdog_around_the_chain():
    mode = server_mode.PersistentDecodeMode()
    chain = Chain([])
    status = mode.start_watchdog(chain, lambda decision: None, stall_seconds=120.0, where=lambda: "0 tokens committed")
    try:
        assert status["watched_calls"] == ["write_token_row", "execute_head", "execute_tail", "event_synchronize", "pending_value", "read_token_row", "reset_and_seed"]
        assert status["deadline_seconds"] == pytest.approx(50 * 16 * 0.0102) and mode.watch.watchdog.ceiling_seconds == 120.0
        assert chain.read_token_row() == 7 and mode.health()["watchdog"]["completed"] == 1
        assert mode.health()["preset"] == "best" and mode.summary().get("watchdog") is None
        with pytest.raises(RuntimeError, match="already started"):
            mode.start_watchdog(chain, lambda decision: None, stall_seconds=None)
    finally:
        mode.stop_watchdog()


# ------------------------------------------------------------------------------------------------ the bounded close
def test_a_bounded_call_reports_done_error_or_timeout():
    assert lc.bounded_call(lambda: None, 5.0) == ("done", None)
    error = RuntimeError("close failed")

    def fail():
        raise error

    assert lc.bounded_call(fail, 5.0) == ("error", error)
    release = threading.Event()
    started = time.monotonic()
    try:
        assert lc.bounded_call(release.wait, 0.1) == ("timeout", None)  # a close that never returns
        assert time.monotonic() - started < 2.0
    finally:
        release.set()


def test_main_bounds_the_close_only_after_a_hang_and_leaves_without_teardown_when_it_is_wedged():
    source = inspect.getsource(server.main)
    tree = ast.parse(textwrap.dedent(source))
    bounded = next(node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "persistent_server_mode.lifecycle.bounded_call")
    guard = next(node for node in ast.walk(tree) if isinstance(node, ast.If) and node.lineno < bounded.lineno <= node.end_lineno
                 and "hang_decision" in ast.unparse(node.test))
    assert ast.unparse(guard.test) == "hang_decision is not None and hang_decision.bounded_close_seconds is not None"
    assert ast.unparse(bounded.args[1]) == "hang_decision.bounded_close_seconds"
    # without a hang the close is production's own call, unbounded as it was
    plain = ast.unparse(ast.Module(body=guard.orelse, type_ignores=[]))
    assert "ttnn.close_mesh_device(mesh)" in plain and "bounded_call" not in plain
    # a wedged close: the fabric is left alone, the records are written, then the process leaves with status 1
    assert "if fabric_enabled and not mesh_close_wedged:" in source
    leave = next(node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node) == "os._exit(1)")
    written = max(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "write_result")
    assert written < leave.lineno
    exit_guard = next(node for node in ast.walk(tree) if isinstance(node, ast.If) and node.lineno < leave.lineno <= node.end_lineno
                      and ast.unparse(node.test) == "mesh_close_wedged")
    assert exit_guard is not None


def test_main_follows_the_policys_order_on_a_hang():
    tree = ast.parse(textwrap.dedent(inspect.getsource(server.main)))
    on_hang = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "on_hang")
    body = ast.unparse(on_hang)
    order = [body.index(piece) for piece in ("report['hang'] =", "_log('device_hang'", "answer(decision.reason)", "server.fatal = Qwen38ChatChainError(decision.reason)")]
    assert order == sorted(order)  # the evidence, the client's answer, then fatal
    for field in ("committed_tokens", "current_request", "watchdog", "bounded_close_seconds", "board_reset"):
        assert f"'{field}'" in body, field
    started = next(node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "persistent_mode.start_watchdog")
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in started.keywords}
    assert keywords["stall_seconds"] == "args.stall_seconds" and ast.unparse(started.args[1]) == "on_hang"
    ready = next(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "ready_marker.write_text"
                 and node.lineno > started.lineno)
    assert started.lineno < ready  # the watchdog runs from before READY: every served request is watched


# ------------------------------------------------------------------------------------------------ /health
def test_the_overlay_is_empty_without_the_mode_and_says_a_failure_in_it():
    chat = types.SimpleNamespace(poisoned=False)
    assert server._health_overlay(types.SimpleNamespace(fatal=RuntimeError("x")), chat) == (200, {})  # the served default: as it was
    assert server._health_overlay(types.SimpleNamespace(persistent=None, fatal=None), chat) == (200, {})
    mode = types.SimpleNamespace(health=lambda: {"preset": "best"})
    assert server._health_overlay(types.SimpleNamespace(persistent=mode, fatal=None), chat) == (200, {"persistent_decode": {"preset": "best"}})
    status, overlay = server._health_overlay(types.SimpleNamespace(persistent=mode, fatal=session.Qwen38ChatChainError("device hang: x")), chat)
    assert status == 503 and overlay["status"] == "unhealthy" and overlay["reason"] == "Qwen38ChatChainError: device hang: x"
    status, overlay = server._health_overlay(types.SimpleNamespace(persistent=mode, fatal=None), types.SimpleNamespace(poisoned=True))
    assert status == 503 and overlay["reason"] == "the session is poisoned by an earlier device failure"


def stand_in_session():
    return types.SimpleNamespace(
        snapshot_cache=None, committed=[1, 2, 3], requests_served=2, last_tokens_per_second=140.0, context_limit=32704, prefill_mode="teacher_forced",
        chunk_trace_available=False, sampling=None, mtp=None, mtp_chains={}, poisoned=False, chain=types.SimpleNamespace(program_cache_entries=99))


def get_health(running):
    connection = http.client.HTTPConnection("127.0.0.1", running.server_address[1], timeout=10)
    connection.request("GET", "/health")
    response = connection.getresponse()
    document = json.loads(response.read().decode("utf-8"))
    connection.close()
    return response.status, document


@pytest.fixture
def running(tmp_path):
    made = server.Qwen38ChatHTTPServer(("127.0.0.1", 0), stand_in_session(), ledger=tmp_path / "requests.jsonl", stall_seconds=300.0)
    threading.Thread(target=made.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        yield made
    finally:
        made.fatal = None
        made.shutdown()
        made.server_close()


def test_health_over_http_without_the_mode_is_the_document_it_was(running):
    status, document = get_health(running)
    assert status == 200 and document["status"] == "ready" and "persistent_decode" not in document and "reason" not in document
    running.session.poisoned = True  # the served default keeps answering ready: its behavior is not this lane's to change
    status, document = get_health(running)
    assert status == 200 and document["status"] == "ready"


def test_health_over_http_in_the_mode_answers_503_with_the_reason_once_the_server_is_failing(running):
    mode = server_mode.PersistentDecodeMode()
    watched = Chain([])
    mode.start_watchdog(watched, lambda decision: None, stall_seconds=300.0)
    try:
        running.persistent = mode
        status, document = get_health(running)
        assert status == 200 and document["status"] == "ready"
        assert document["persistent_decode"]["preset"] == "best" and document["persistent_decode"]["qsa_position"] == "device"
        assert document["persistent_decode"]["watchdog"]["deadline_seconds"] == pytest.approx(8.16)
        assert document["prefill_mode"] == "teacher_forced" and document["vision"] is None
        # the handler thread answers before serve_forever's next poll raises fatal: hold the poll off for the probe
        running.service_actions = lambda: None
        running.fatal = session.Qwen38ChatChainError("device hang: event_synchronize (3 tokens committed) not done 8.2 s after it was enqueued")
        status, document = get_health(running)
        assert status == 503 and document["status"] == "unhealthy"
        assert document["reason"].startswith("Qwen38ChatChainError: device hang: event_synchronize")
        assert document["committed_tokens"] == 3  # the rest of the document is still there for whoever is looking
    finally:
        mode.stop_watchdog()


def test_a_hung_request_is_answered_from_the_watchdogs_thread_and_not_again():
    source = inspect.getsource(server.Qwen38ChatHandler._serve)
    tree = ast.parse(textwrap.dedent(source))
    answer = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "hang_answer")
    body = ast.unparse(answer)
    assert "self._answer_error(wire, 500, reason, 'server_error', code='device_hang')" in body and "hang_answered.set()" in body
    assert "wire.error = wire.error or OSError(reason)" in body  # nothing more is written if the call comes back after all
    registered = next(node for node in ast.walk(tree) if isinstance(node, ast.If) and "self.server.hang_answer = hang_answer" in ast.unparse(node))
    assert ast.unparse(registered.test) == "getattr(self.server, 'persistent', None) is not None"
    assert source.index("self.server.hang_answer = None") < source.index("if hang_answered.is_set():") < source.index("if failure is not None:")
