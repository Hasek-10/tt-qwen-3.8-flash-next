#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The two-process lanes server's HTTP front end: the OpenAI-compatible API in front of a running device daemon.

The daemon (``qwen38_chat_server.py --lanes ... --serve-device-socket PATH``, through ``run_qwen38_chat_server.sh
--device-socket PATH``) owns the mesh, the resident weights, the traces and the lane scheduler.  This process opens no
device: it loads the pinned template and tokenizer, connects to the daemon's socket (``tools/qwen38_device_link.py``),
and serves HTTP with the lanes server's own handler, whose scheduler is the daemon's over the link.  It restarts in
seconds, so a change to the API, the protocol or the rendering takes a front-end restart, not a device start.

A daemon that fails tells this process, which ends as the one-process server does (exit 1) and is restarted by its
supervisor; it then waits up to ``--connect-timeout-seconds`` for the daemon to be ready again.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as server_module
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_device_link as device_link

LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")
CONNECT_TIMEOUT_SECONDS = 900.0  # a daemon that is starting reaches READY in about a minute (with --acceptance)


class _HandlersWritten:
    """For a ``ThreadingHTTPServer``: counts the connections being handled, and ``wait_handlers`` waits for them.

    The chat server's handler threads are daemon threads, so a process that ends with one still writing cuts its
    response: a request in flight at a stop got its last tokens and its finish ``shutdown`` from the daemon, and the
    client got neither (2026-11-29, one stop in three). The one-process server's drain is followed by the release of
    the chain, which takes longer than any final write; this process has nothing after its drain. The handler speaks
    HTTP/1.0 and closes each connection, so a connection handled is a response written."""

    def __init__(self, *args, **kwargs) -> None:
        self._handlers = 0
        self._handlers_changed = threading.Condition()
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address) -> None:
        # counted here, on the serving thread, so a connection accepted before the stop is counted before the drain
        with self._handlers_changed:
            self._handlers += 1
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._handler_done()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._handler_done()

    def _handler_done(self) -> None:
        with self._handlers_changed:
            self._handlers -= 1
            self._handlers_changed.notify_all()

    @property
    def handlers_in_flight(self) -> int:
        with self._handlers_changed:
            return self._handlers

    def wait_handlers(self, seconds: float) -> bool:
        with self._handlers_changed:
            return self._handlers_changed.wait_for(lambda: self._handlers == 0, timeout=max(0.0, seconds))


class Qwen38FrontendHTTPServer(_HandlersWritten, server_module.Qwen38ChatHTTPServer):
    """The lanes server's HTTP server whose drain also waits for every response to be written, within its time."""

    def drain(self, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        drained = super().drain(seconds)
        if not self.wait_handlers(deadline - time.monotonic()):
            server_module._log("drain_handlers_unfinished", handlers=self.handlers_in_flight)
        return drained


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-socket", type=Path, required=True, help="the device daemon's Unix socket")
    parser.add_argument("--checkpoint", type=Path, required=True, help="the checkpoint (its pinned tokenizer files)")
    parser.add_argument("--evidence", type=Path, required=True, help="this run's directory (READY, requests.jsonl)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--allow-lan", action="store_true", help="serve on a non-loopback --host")
    parser.add_argument(
        "--request-deadline-seconds", type=float, default=None, help="end a request with finish 'deadline' after this"
    )
    parser.add_argument("--heartbeat-seconds", type=float, default=server_module.HEARTBEAT_SECONDS)
    parser.add_argument("--socket-timeout-seconds", type=float, default=server_module.SOCKET_TIMEOUT_SECONDS)
    parser.add_argument(
        "--connect-timeout-seconds",
        type=float,
        default=CONNECT_TIMEOUT_SECONDS,
        help="how long to wait for the daemon's socket to accept (it does from its READY)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    started_ns = time.perf_counter_ns()
    args = _parser().parse_args(argv)
    if args.host not in LOOPBACK_HOSTS and not args.allow_lan:
        raise SystemExit(f"--host must be loopback without --allow-lan, got {args.host!r}")
    if not 1024 <= args.port <= 65535:
        raise SystemExit(f"--port must be in [1024, 65535], got {args.port}")
    for name in ("heartbeat_seconds", "socket_timeout_seconds", "connect_timeout_seconds"):
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive, got {getattr(args, name)}")
    if args.request_deadline_seconds is not None and args.request_deadline_seconds <= 0:
        raise SystemExit(f"--request-deadline-seconds must be positive, got {args.request_deadline_seconds}")
    evidence = args.evidence.resolve(strict=True)
    ready_marker, stopped_marker = evidence / "READY", evidence / "STOPPED"
    for path in (ready_marker, stopped_marker):
        if path.exists():
            raise SystemExit(f"{path} exists: this evidence directory was already used")
    report: dict[str, Any] = {
        "schema": "qwen38-chat-frontend-run/v1",
        "status": "fail",
        "start_utc": server_module.utc_now(),
        "pid": os.getpid(),
        "device_socket": str(args.device_socket),
        "host": args.host,
        "port": args.port,
    }
    signal.signal(signal.SIGTERM, server_module._handle_stop_signal)
    signal.signal(signal.SIGINT, server_module._handle_stop_signal)
    remote = server = None
    try:
        template = server_module.Qwen38OfficialChatTemplate(args.checkpoint)
        template_seconds = (time.perf_counter_ns() - started_ns) / 1e9
        remote = device_link.Qwen38RemoteLaneScheduler.connect(
            args.device_socket, timeout_seconds=args.connect_timeout_seconds
        )
        info = remote.info
        session = device_link.frontend_session(info, template)
        try:
            server = Qwen38FrontendHTTPServer(
                (args.host, args.port),
                session,
                ledger=evidence / "requests.jsonl",
                queue_limit=remote.queue_limit,
                request_deadline_seconds=args.request_deadline_seconds,
                heartbeat_seconds=args.heartbeat_seconds,
                socket_timeout_seconds=args.socket_timeout_seconds,
                # the stall watchdog is the daemon's: it owns the device and ends itself (this process follows)
                stall_seconds=None,
                system_fingerprint=info["system_fingerprint"],
                mtp_drafts_admitted=info.get("mtp_drafts_admitted") or (),
                listen=True,
                lanes=remote,
            )
        except OSError as error:
            raise SystemExit(f"--host {args.host} --port {args.port}: cannot bind: {error}") from error
        server.vision = None if info.get("vision") is None else device_link.Qwen38RemoteVision(info["vision"])
        server.dram_after_captures = info.get("dram_after_captures")
        ready = {
            "pid": os.getpid(),
            "mode": "chat_frontend",
            "host": args.host,
            "port": args.port,
            "utc": server_module.utc_now(),
            "startup_seconds": (time.perf_counter_ns() - started_ns) / 1e9,
            "template_seconds": template_seconds,
            "device_socket": str(args.device_socket),
            "daemon": info.get("daemon"),
            "system_fingerprint": info["system_fingerprint"],
            "lanes": {"lanes": remote.lanes, "drafts": remote.drafts, "queue_limit": remote.queue_limit},
            "vision": None
            if server.vision is None
            else {"resident": server.vision.resident, "buckets": list(server.vision.buckets)},
        }
        report["ready"] = ready
        ready_marker.write_text(json.dumps(ready, sort_keys=True) + "\n", encoding="utf-8")
        server_module._log(
            "ready", **ready, base_url=f"http://{args.host}:{args.port}/v1", model=server_module.MODEL_ID
        )
        try:
            server.serve_forever(poll_interval=0.5)
        except server_module.Qwen38ChatServerStop:
            report["status"] = "stopped_mid_request"
            server_module._log("draining", seconds=server_module.DRAIN_SECONDS)
            if server.drain(server_module.DRAIN_SECONDS):
                report["status"] = "stopped"
    except server_module.Qwen38ChatServerStop:
        if report["status"] != "stopped":
            report["status"] = "stopped" if server is None else report["status"]
    except BaseException as error:  # noqa: BLE001
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
        server_module._log("failed", error=report["error"])
    finally:
        if server is not None:
            server.server_close()
        if remote is not None:
            remote.close()
        report["end_utc"] = server_module.utc_now()
        stopped_marker.write_text(
            json.dumps({"pid": os.getpid(), "utc": server_module.utc_now(), "status": report["status"]}) + "\n",
            encoding="utf-8",
        )
        server_module.write_result(evidence / "result.json", report)
        server_module._log("stopped", status=report["status"])
    return 0 if report["status"] == "stopped" else 1


if __name__ == "__main__":
    sys.exit(main())
