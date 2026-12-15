# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The two-process lanes server's link without a device (``tools/qwen38_device_link.py``): the real lane scheduler
on the scheduler tests' fake device behind a real Unix socket, and the front end's ``Qwen38RemoteLaneScheduler`` in
front of it.  Every request's stream and finish equal the single-stream reference, its record arrives with the finish,
and the link carries the scheduler's busy, withdraw, cancel and stop; a front end that goes ends its requests, a
daemon whose device fails or that goes is the front end's fatal; images cross pixel for pixel; and the remote
scheduler offers everything the lanes handler uses of the scheduler.  With ``QWEN38_CHECKPOINT`` set, one HTTP request
through the lanes handler answers the same in process and across the link."""

from __future__ import annotations

import ast
import io
import json
import os
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.chat import EOS_TOKEN_IDS
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_lane_scheduler_no_device import (
    CONTEXT,
    DRAFTS,
    FakeLanesDevice,
    reference_stream,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_device_link as link
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_lane_scheduler import (
    Qwen38LaneScheduler,
    Qwen38LaneSchedulerBusy,
    Qwen38LaneTicket,
)

TOOLS = Path(link.__file__).resolve().parent
WAIT = 20.0


class _Device(FakeLanesDevice):
    """The fake lane chain, with an admission gate (requests stay queued until it opens) and a pass delay."""

    def __init__(self, lanes: int, *, gate: bool = False, step_seconds: float = 0.0, **kwargs) -> None:
        super().__init__(lanes, **kwargs)
        self.gate = threading.Event()
        self.admitting = threading.Event()  # set once an admission reaches the gate
        if not gate:
            self.gate.set()
        self.step_seconds = step_seconds

    def admit(self, lane, ticket, between=None):
        self.admitting.set()
        assert self.gate.wait(WAIT), "the admission gate never opened"
        return super().admit(lane, ticket, between)

    def step(self):
        if self.step_seconds:
            time.sleep(self.step_seconds)
        return super().step()


class _Daemon:
    """A lane scheduler driven forever on a fake device, served on a short-path Unix socket."""

    def __init__(self, *, lanes: int = 4, queue_limit: int = 16, device: _Device | None = None) -> None:
        self.directory = tempfile.mkdtemp(prefix="q38l-", dir="/tmp")  # a Unix socket path is limited to 108 bytes
        self.path = Path(self.directory) / "device.sock"
        self.scheduler = Qwen38LaneScheduler(
            lanes=lanes, drafts=DRAFTS, queue_limit=queue_limit, stall_budget_seconds=None
        )
        self.device = device if device is not None else _Device(lanes)
        self.server = link.Qwen38DeviceLinkServer(self.path, self.scheduler, max_prompt_tokens=CONTEXT - 96)
        self.server.bind()
        self.failure: BaseException | None = None
        self.driver = threading.Thread(target=self._drive, daemon=True)
        self.driver.start()
        self.server.start(info=self.info, status=self.status)

    def _drive(self) -> None:
        try:
            self.scheduler.run(self.device, forever=True)
        except BaseException as error:  # noqa: BLE001 - the daemon's main announces the driver's failure
            self.failure = error
            self.server.announce_fatal(error)

    def info(self) -> dict:
        return {
            "system_fingerprint": "fake-daemon",
            "mtp_drafts_admitted": [DRAFTS],
            "dram_after_captures": {"free_bytes_per_bank": 1},
            "session": {
                "allocated_context": CONTEXT,
                "context_limit": CONTEXT - 96,
                "prefill_mode": "chunked",
                "chunk_trace_available": True,
                "mtp": {"k": DRAFTS},
                "mtp_drafts": DRAFTS,
                "mtp_chains": {str(DRAFTS): {"k": DRAFTS}},
                "program_cache_entries": 1764,
                "requests_served": 0,
                "last_tokens_per_second": None,
            },
            "lanes": {
                "lanes": self.scheduler.lanes,
                "drafts": DRAFTS,
                "queue_limit": self.scheduler.queue_limit,
                "status": self.scheduler.status(),
            },
            "vision": None,
            "daemon": {"pid": os.getpid()},
        }

    def status(self) -> dict:
        return {"lanes": self.scheduler.status(), "fatal": self.server.fatal_message}

    def remote(self) -> link.Qwen38RemoteLaneScheduler:
        return link.Qwen38RemoteLaneScheduler.connect(self.path, timeout_seconds=WAIT)

    def close(self) -> None:
        self.device.gate.set()
        self.server.close()
        self.scheduler.stop()
        self.driver.join(WAIT)
        shutil.rmtree(self.directory, ignore_errors=True)


@pytest.fixture
def daemon():
    made: list[_Daemon] = []

    def make(**kwargs) -> _Daemon:
        made.append(_Daemon(**kwargs))
        return made[-1]

    yield make
    for running in made:
        running.close()


def _ticket(name: str, prompt: list[int], *, max_tokens=64, stop_ids=EOS_TOKEN_IDS, think_budget=None):
    return Qwen38LaneTicket(
        request_id=name, prompt_ids=prompt, max_tokens=max_tokens, stop_ids=tuple(stop_ids), think_budget=think_budget
    )


def _drain(ticket: Qwen38LaneTicket) -> tuple[list[int], str]:
    tokens = []
    deadline = time.monotonic() + WAIT
    for token, _finish in ticket.items(poll_seconds=0.05):
        tokens.append(token)
        assert time.monotonic() < deadline, "the stream did not end"
    return tokens, ticket.finish


def _wait(predicate, what: str) -> None:
    deadline = time.monotonic() + WAIT
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


PROMPTS = {
    "short": ([11, 22, 33], 48, None),
    "budgeted": ([5, 6, 7, 8, 9], 64, 3),
    "zero-budget": ([40, 41], 32, 0),
    "long": (list(range(100, 300)), 80, None),
    "one": ([7], 1, None),
}


# --------------------------------------------------------------------------- frames and payloads


def test_frames_round_trip_and_a_foreign_header_is_refused() -> None:
    left, right = socket.socketpair()
    try:
        lock = threading.Lock()
        link.send_frame(left, lock, {"op": "x", "n": 3, "t": (1, 2)}, b"blob")
        assert link.recv_frame(right) == ({"op": "x", "n": 3, "t": [1, 2]}, b"blob")
        left.sendall(b"HTTP" + b"\x00" * 8)
        with pytest.raises(link.Qwen38DeviceLinkError, match="not a device link frame"):  # allow-pytest.raises
            link.recv_frame(right)
    finally:
        left.close()
        right.close()


def test_images_cross_the_link_pixel_for_pixel() -> None:
    pil = pytest.importorskip("PIL.Image")
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vision_inputs as vision_inputs

    pixels = bytes((index * 7 + 3) % 256 for index in range(96 * 64 * 3))
    buffer = io.BytesIO()
    pil.frombytes("RGB", (96, 64), pixels).save(buffer, format="PNG")
    decoded = vision_inputs.decode_image(buffer.getvalue(), "auto")
    metas, blob = link.encode_images([decoded, decoded])
    assert len(blob) == 2 * 96 * 64 * 3 and [meta["offset"] for meta in metas] == [0, 96 * 64 * 3]
    for image in link.decode_images(metas, blob):
        assert image.image.tobytes() == decoded.image.tobytes() and image.image.size == decoded.image.size
        assert (image.width, image.height, image.detail, image.sha256) == (
            decoded.width,
            decoded.height,
            decoded.detail,
            decoded.sha256,
        )
        assert image.grid.as_tuple() == decoded.grid.as_tuple()
    with pytest.raises(ValueError, match="do not fit"):  # allow-pytest.raises
        link.decode_images(metas, blob[:-1])


# --------------------------------------------------------------------------- the requests


def test_streams_and_records_across_the_link_equal_the_reference(daemon) -> None:
    running = daemon(lanes=4)
    remote = running.remote()
    tickets = {
        name: remote.submit(_ticket(name, prompt, max_tokens=max_tokens, think_budget=budget))
        for name, (prompt, max_tokens, budget) in PROMPTS.items()
    }
    for name, (prompt, max_tokens, budget) in PROMPTS.items():
        ticket = tickets[name]
        tokens, finish = _drain(ticket)
        assert (tokens, finish) == reference_stream(
            prompt, max_tokens=max_tokens, stop_ids=EOS_TOKEN_IDS, think_budget=budget
        ), name
        assert ticket.done.is_set() and ticket.committed == len(tokens)
        assert ticket.prefill == {"mode": "chunked"} and ticket.admission_segments["prefill"] == 0.0
        assert ticket.queue_wait >= 0 and ticket.admitted_at is not None and ticket.admitted_at >= ticket.submitted
        assert ticket.finished_at is not None and ticket.finished_at >= ticket.admitted_at
        assert ticket.stream is not None and ticket.stream.forced_think_ends >= (1 if budget == 0 else 0)
        assert ticket.passes >= (0 if max_tokens == 1 else 1)
    assert remote.status()["requests_done"] == len(PROMPTS) and remote.fatal is None
    remote.close()


def test_the_queue_limit_is_the_daemons_and_a_queued_request_withdraws(daemon) -> None:
    running = daemon(lanes=2, queue_limit=1, device=_Device(2, gate=True))
    remote = running.remote()
    # The first admission holds at the gate before the others arrive (an idle scheduler takes every waiting request
    # at its boundary, so requests arriving with the first would leave the queue with it); then the limit and the
    # B lanes, free until an admission ends, wait behind it, and the next is busy.
    held: list[Qwen38LaneTicket] = [remote.submit(_ticket("r0", [1, 2, 3], max_tokens=8))]
    assert running.device.admitting.wait(WAIT), "the first admission never reached the gate"
    with pytest.raises(Qwen38LaneSchedulerBusy, match="the limit is 1"):  # allow-pytest.raises
        for index in range(1, 8):
            held.append(remote.submit(_ticket(f"r{index}", [index + 1, 2, 3], max_tokens=8)))
    assert len(held) == 4 and "r4" not in remote.tickets
    queued = held[-1]
    assert remote.withdraw(queued) is True and queued.request_id not in remote.tickets
    running.device.gate.set()
    for ticket in held[:-1]:
        _drain(ticket)
    assert remote.withdraw(held[0]) is False  # already done
    _wait(lambda: running.scheduler.status()["requests_done"] == len(held) - 1, "the admitted requests")
    assert queued.tokens.empty() and not queued.done.is_set()  # the withdrawn request never ran
    remote.close()


def test_a_cancel_set_on_the_ticket_ends_the_request_at_the_daemon(daemon) -> None:
    running = daemon(lanes=2, device=_Device(2, step_seconds=0.01))
    remote = running.remote()
    ticket = remote.submit(_ticket("long", [1, 2, 3], max_tokens=3000, stop_ids=()))
    first = next(iter(ticket.items(poll_seconds=0.05)))
    assert first[0] is not None
    ticket.cancel("stop")
    tokens, finish = _drain(ticket)
    assert finish == "stop" and 1 + len(tokens) < 3000
    remote.close()


def test_a_front_end_that_goes_ends_its_requests_disconnected(daemon) -> None:
    running = daemon(lanes=2, queue_limit=4, device=_Device(2, step_seconds=0.01))
    remote = running.remote()
    remote.submit(_ticket("a", [1, 2], max_tokens=3000, stop_ids=()))
    remote.submit(_ticket("b", [3, 4], max_tokens=3000, stop_ids=()))
    remote.submit(_ticket("queued", [5, 6], max_tokens=3000, stop_ids=()))
    _wait(lambda: running.scheduler.status()["active"] == 2, "two decoding lanes")
    remote.close()
    _wait(
        lambda: running.scheduler.status()["active"] == 0 and running.scheduler.status()["waiting"] == 0,
        "the lanes to free",
    )
    assert running.server.connection_count == 0 and running.scheduler.requests_done == 2
    again = running.remote()  # a restarted front end serves at once
    tokens, finish = _drain(again.submit(_ticket("next", [7, 8], max_tokens=16)))
    assert (tokens, finish) == reference_stream([7, 8], max_tokens=16, stop_ids=EOS_TOKEN_IDS, think_budget=None)
    again.close()


def test_a_device_failure_reaches_the_front_end_as_fatal(daemon) -> None:
    running = daemon(lanes=2, device=_Device(2, fail_on_pass=3))
    remote = running.remote()
    ticket = remote.submit(_ticket("doomed", [1, 2, 3], max_tokens=3000, stop_ids=()))
    _tokens, finish = _drain(ticket)
    assert finish == "error"
    _wait(lambda: remote.fatal is not None, "the daemon's fatal")
    assert "the device failed" in str(remote.fatal)
    with pytest.raises(Qwen38LaneSchedulerBusy, match="unavailable"):  # allow-pytest.raises
        remote.submit(_ticket("after", [1], max_tokens=4))
    remote.close()


def test_a_daemon_that_goes_ends_the_live_requests_with_error(daemon) -> None:
    running = daemon(lanes=2, device=_Device(2, step_seconds=0.01))
    remote = running.remote()
    ticket = remote.submit(_ticket("cut", [1, 2], max_tokens=3000, stop_ids=()))
    _wait(lambda: ticket.committed > 0, "the first tokens")
    running.server.close()
    _tokens, finish = _drain(ticket)
    assert finish == "error" and remote.fatal is not None
    remote.close()


def test_stop_ends_the_live_requests_with_shutdown_and_drains(daemon) -> None:
    running = daemon(lanes=2, device=_Device(2, step_seconds=0.01))
    remote = running.remote()
    tickets = [remote.submit(_ticket(name, [ord(name)], max_tokens=3000, stop_ids=())) for name in "xy"]
    _wait(lambda: all(ticket.committed > 0 for ticket in tickets), "both streams")
    remote.stop()
    assert remote.wait_drained(WAIT) is True
    assert [ticket.finish for ticket in tickets] == ["shutdown", "shutdown"]
    with pytest.raises(Qwen38LaneSchedulerBusy, match="stopping"):  # allow-pytest.raises
        remote.submit(_ticket("late", [1], max_tokens=4))
    remote.close()


def test_a_second_daemon_on_a_live_socket_is_refused_and_a_stale_one_is_taken(daemon) -> None:
    running = daemon(lanes=2)
    with pytest.raises(link.Qwen38DeviceLinkError, match="already serves"):  # allow-pytest.raises
        link.Qwen38DeviceLinkServer(running.path, running.scheduler).bind()
    directory = Path(tempfile.mkdtemp(prefix="q38l-", dir="/tmp"))
    try:
        stale = directory / "device.sock"
        leftover = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        leftover.bind(str(stale))
        leftover.close()  # a socket file no daemon listens on
        claimed = link.Qwen38DeviceLinkServer(stale, running.scheduler)
        claimed.bind()
        assert oct(stale.stat().st_mode & 0o777) == "0o600"
        claimed.close()
        assert not stale.exists()
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_a_front_end_waits_for_the_daemon_and_refuses_another_protocol(tmp_path) -> None:
    with pytest.raises(link.Qwen38DeviceLinkError, match="no device daemon"):  # allow-pytest.raises
        link.Qwen38RemoteLaneScheduler.connect(tmp_path / "absent.sock", timeout_seconds=0.3)
    directory = Path(tempfile.mkdtemp(prefix="q38l-", dir="/tmp"))
    path = directory / "old.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    listener.listen(1)

    def old_daemon() -> None:
        connection, _ = listener.accept()
        link.recv_frame(connection)
        link.send_frame(
            connection, threading.Lock(), {"op": "hello", "protocol": link.PROTOCOL_VERSION + 1, "info": {}}
        )
        connection.close()

    threading.Thread(target=old_daemon, daemon=True).start()
    try:
        with pytest.raises(link.Qwen38DeviceLinkError, match="answered"):  # allow-pytest.raises
            link.Qwen38RemoteLaneScheduler.connect(path, timeout_seconds=WAIT)
    finally:
        listener.close()
        shutil.rmtree(directory, ignore_errors=True)


# --------------------------------------------------------------------------- the front end's facades


def test_the_front_end_session_is_the_daemons_host_half() -> None:
    template = SimpleNamespace(tokenizer=None)
    info = _Daemon.info(SimpleNamespace(scheduler=SimpleNamespace(lanes=4, queue_limit=4, status=dict)))
    session = link.frontend_session(info, template)
    assert (session.context_limit, session.allocated_context, session.prefill_mode) == (
        CONTEXT - 96,
        CONTEXT,
        "chunked",
    )
    assert session.chunk_trace_available and session.sampling is None and session.template is template
    assert session.mtp.summary() == {"k": DRAFTS} and {k: v.summary() for k, v in session.mtp_chains.items()} == {
        DRAFTS: {"k": DRAFTS}
    }
    assert session.chain.program_cache_entries == 1764
    assert session.require_budget(100, None) == CONTEXT - 96 - 100 and session.require_budget(100, 16) == 16


def test_the_remote_vision_refuses_as_the_residency_does() -> None:
    from models.demos.blackhole.qwen38_flash_next.ttnn.vision_residency import bucket_rows

    buckets = [512, 1024, 2048]
    remote = link.Qwen38RemoteVision(
        {"resident": True, "shortfall": None, "buckets": buckets, "summary": {"buckets": buckets}}
    )
    assert remote.refusal_reason() is None and remote.refusal_reason(700) is None
    with pytest.raises(ValueError) as refusal:  # allow-pytest.raises
        bucket_rows(4096, buckets)
    assert remote.refusal_reason(4096) == str(refusal.value)
    absent = link.Qwen38RemoteVision(
        {"resident": False, "shortfall": "short 3 MB per bank", "buckets": buckets, "summary": {}}
    )
    assert absent.refusal_reason(10) == "short 3 MB per bank"
    assert link.vision_link_info(None) is None


def _scheduler_attributes_used_by_the_lanes_handler() -> set[str]:
    """What the HTTP server and its handler (the code the front end runs) read of their scheduler."""

    tree = ast.parse((TOOLS / "qwen38_chat_server.py").read_text(encoding="utf-8"))
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in ("Qwen38ChatHTTPServer", "Qwen38ChatHandler")
    ]
    assert len(classes) == 2
    used: set[str] = set()
    for node in (inner for cls in classes for inner in ast.walk(cls)):
        if not isinstance(node, ast.Attribute):
            continue
        base = node.value
        if isinstance(base, ast.Name) and base.id == "scheduler":
            used.add(node.attr)
        elif (
            isinstance(base, ast.Attribute)
            and base.attr == "lanes"
            and isinstance(base.value, (ast.Attribute, ast.Name))
        ):
            owner = base.value.attr if isinstance(base.value, ast.Attribute) else base.value.id
            if owner in ("server", "self"):
                used.add(node.attr)
    return used


def test_the_remote_scheduler_offers_what_the_lanes_handler_uses() -> None:
    used = _scheduler_attributes_used_by_the_lanes_handler()
    assert {"submit", "withdraw", "status", "fatal", "drafts", "stop", "active_count", "waiting_count"} <= used
    remote = link.Qwen38RemoteLaneScheduler
    instance = {"fatal", "drafts", "lanes", "queue_limit", "running", "stopping"}  # set in __init__
    missing = {name for name in used if not hasattr(remote, name) and name not in instance}
    assert not missing, missing
    for name in ("requests_done", "wait_drained", "close"):
        assert hasattr(remote, name)


def test_the_daemon_mode_is_the_lanes_server_with_a_socket_for_a_port() -> None:
    source = (TOOLS / "qwen38_chat_server.py").read_text(encoding="utf-8")
    assert '"--serve-device-socket needs --lanes (the daemon serves the lane scheduler)"' in source
    assert "link.bind()" in source and source.index("link.bind()") < source.index("open_partition_b_mesh(")
    assert source.index("link.start(info=link_info, status=link_status)") < source.index(
        'marker("device-daemon-ready")'
    )
    frontend = (TOOLS / "qwen38_chat_frontend.py").read_text(encoding="utf-8")
    assert "stall_seconds=None" in frontend and "lanes=remote" in frontend


# --------------------------------------------------------------------------- one HTTP request both ways


CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/nonexistent/Qwen3.8-Flash-Next"))


def _post(port: int, body: dict) -> tuple[int, dict | list]:
    import http.client

    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=WAIT)
    connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    response = connection.getresponse()
    data = response.read().decode("utf-8")
    connection.close()
    if body.get("stream"):
        events = [json.loads(line[6:]) for line in data.splitlines() if line.startswith("data: {")]
        return response.status, events
    return response.status, json.loads(data)


def _comparable(reply):
    """The reply without what differs run to run (ids, clocks, timings)."""

    if isinstance(reply, list):
        return [[choice.get("delta") for choice in event.get("choices", [])] + [event.get("usage")] for event in reply]
    return {"choices": reply["choices"], "usage": {k: v for k, v in reply["usage"].items() if "seconds" not in k}}


@pytest.mark.skipif(not CHECKPOINT.is_dir(), reason="QWEN38_CHECKPOINT: the pinned tokenizer files")
def test_one_http_request_answers_the_same_in_process_and_across_the_link(daemon, tmp_path) -> None:
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as server_module

    template = server_module.Qwen38OfficialChatTemplate(CHECKPOINT)
    running = daemon(lanes=4)
    remote = running.remote()

    local_scheduler = Qwen38LaneScheduler(lanes=4, drafts=DRAFTS, queue_limit=16, stall_budget_seconds=None)
    local_driver = threading.Thread(target=local_scheduler.run, args=(_Device(4),), daemon=True)
    local_driver.start()

    def serve(lanes, ledger: Path):
        session = link.frontend_session(running.info(), template)
        server = server_module.Qwen38ChatHTTPServer(
            ("127.0.0.1", 0), session, ledger=ledger, system_fingerprint="fake-daemon", lanes=lanes
        )
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
        return server

    servers = [serve(local_scheduler, tmp_path / "local.jsonl"), serve(remote, tmp_path / "remote.jsonl")]
    try:
        for body in (
            {"model": server_module.MODEL_ID, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 24},
            {
                "model": server_module.MODEL_ID,
                "messages": [{"role": "user", "content": "Count"}],
                "max_tokens": 40,
                "stream": True,
            },
        ):
            answers = [_post(server.server_address[1], body) for server in servers]
            assert [status for status, _ in answers] == [200, 200], answers
            assert _comparable(answers[0][1]) == _comparable(answers[1][1])
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        local_scheduler.stop()
        local_driver.join(WAIT)
        remote.close()
    for name in ("local.jsonl", "remote.jsonl"):
        assert (tmp_path / name).read_text(encoding="utf-8").count("chat-request") == 2  # both ledgers were written


# --------------------------------------------------------------------------- the front end's stop


def test_the_front_end_waits_for_every_response_to_be_written() -> None:
    import http.client
    import http.server

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_frontend as frontend

    release = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - the stdlib's name
            assert release.wait(WAIT)
            body = b"the whole response"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    class Server(frontend._HandlersWritten, http.server.ThreadingHTTPServer):
        daemon_threads = True  # as the chat server's

    server = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    replies: list[bytes] = []

    def fetch() -> None:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=WAIT)
        connection.request("GET", "/")
        replies.append(connection.getresponse().read())
        connection.close()

    client = threading.Thread(target=fetch, daemon=True)
    try:
        client.start()
        deadline = time.monotonic() + WAIT
        while server.handlers_in_flight == 0:
            assert time.monotonic() < deadline, "the request never reached its handler"
            time.sleep(0.01)
        assert server.handlers_in_flight == 1
        assert not server.wait_handlers(0.2)  # a response still being written: the wait runs out and says so
        release.set()
        assert server.wait_handlers(WAIT)
        assert server.handlers_in_flight == 0
        client.join(WAIT)
        assert replies == [b"the whole response"]
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def test_the_front_end_serves_with_its_own_http_server() -> None:
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_frontend as frontend
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as server_module

    assert issubclass(frontend.Qwen38FrontendHTTPServer, server_module.Qwen38ChatHTTPServer)
    assert frontend.Qwen38FrontendHTTPServer.__mro__.index(frontend._HandlersWritten) < (
        frontend.Qwen38FrontendHTTPServer.__mro__.index(server_module.Qwen38ChatHTTPServer)
    )
    assert server_module.Qwen38ChatHandler.protocol_version == "HTTP/1.0"  # a connection handled = a response written
    source = (TOOLS / "qwen38_chat_frontend.py").read_text(encoding="utf-8")
    assert "server = Qwen38FrontendHTTPServer(" in source and "server_module.Qwen38ChatHTTPServer(" not in source


@pytest.mark.skipif(not CHECKPOINT.is_dir(), reason="QWEN38_CHECKPOINT: the pinned tokenizer files")
def test_a_stream_in_flight_at_the_front_ends_stop_gets_its_finish_before_the_drain_returns(daemon, tmp_path) -> None:
    import http.client

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_frontend as frontend
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as server_module

    template = server_module.Qwen38OfficialChatTemplate(CHECKPOINT)
    running = daemon(lanes=4, device=_Device(4, step_seconds=0.02))
    remote = running.remote()
    server = frontend.Qwen38FrontendHTTPServer(
        ("127.0.0.1", 0),
        link.frontend_session(running.info(), template),
        ledger=tmp_path / "requests.jsonl",
        system_fingerprint="fake-daemon",
        lanes=remote,
    )
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    events: list[dict] = []
    first = threading.Event()

    def stream() -> None:
        body = {
            "model": server_module.MODEL_ID,
            "messages": [{"role": "user", "content": "A long story"}],
            "max_tokens": 1500,  # within the fake chain's 4096 context
            "stream": True,
            "ignore_eos": True,
        }
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=WAIT)
        connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        for raw in response:
            line = raw.decode("utf-8").strip()
            if line.startswith("data: {"):
                events.append(json.loads(line[6:]))
                first.set()
        connection.close()

    client = threading.Thread(target=stream, daemon=True)
    try:
        client.start()
        assert first.wait(WAIT), "the stream never started"
        assert server.drain(WAIT)
        assert server.handlers_in_flight == 0  # every response was written before the drain returned
        client.join(WAIT)
        finishes = [choice.get("finish_reason") for event in events for choice in event.get("choices", [])]
        assert any(finishes), events[-3:]
        assert any((event.get("qwen38") or {}).get("finish") == "shutdown" for event in events), events[-3:]
    finally:
        server.server_close()
        remote.close()
