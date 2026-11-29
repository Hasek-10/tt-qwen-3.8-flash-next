# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The lanes server split in two: a long-lived device daemon and a restartable HTTP front end on one Unix socket.

The daemon (``qwen38_chat_server.py --serve-device-socket PATH``) does everything the lanes server does up to READY:
the mesh, the resident weights, the captures, the startup checks.  Then, instead of an HTTP port, it serves its lane
scheduler on a Unix socket (``Qwen38DeviceLinkServer``).  The front end (``qwen38_chat_frontend.py``) parses, renders
and answers HTTP with the lanes server's own handler; ``Qwen38RemoteLaneScheduler`` stands in for the scheduler
(``submit``, ``withdraw``, ``status``, ``stop``, ``fatal``, ``drafts``) and rebuilds each request's
``Qwen38LaneTicket`` from the daemon's events, so the request path is the same code in both forms.  A front end
restarts in seconds against a running daemon; the weights, the traces and the caches stay with the daemon.

What crosses the socket is what a ticket carries: the prompt ids and the request's rules in, the delivered
``(token, finish)`` items and the ticket's record out, an image prompt's RGB pixels as the frame's blob (the daemon
rebuilds the decoded images and the rotary positions with its own code).  The device and its failures stay on the
daemon's side: a front end that goes away cancels its requests (``disconnected``) and withdraws the queued ones; a
daemon that fails tells every front end (``fatal``), whose handler then ends the process as the one-process server
does.

Frames: a 12-byte header (``Q38L``, the JSON length, the blob length; big endian), the UTF-8 JSON object, the blob.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import queue
import socket
import stat
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

from models.demos.blackhole.qwen38_flash_next.tools.qwen38_lane_scheduler import (
    FINISH_SHUTDOWN,
    Qwen38LaneSchedulerBusy,
    Qwen38LaneTicket,
)

PROTOCOL_VERSION = 1
MAGIC = b"Q38L"
_HEADER = struct.Struct(">4sII")
MAX_JSON_BYTES = 16 << 20
MAX_BLOB_BYTES = 512 << 20
RPC_TIMEOUT_SECONDS = 10.0
CONNECT_RETRY_SECONDS = 0.25
CANCEL_POLL_SECONDS = 0.05
FORWARD_POLL_SECONDS = 0.05
DISCONNECTED = "disconnected"
MAX_REQUEST_ID_CHARACTERS = 128

# The ticket's record the handler reads after the stream ends (``_serve_lanes``), sent with the finish.
RECORD_FIELDS = (
    "finish",
    "finish_detail",
    "queue_wait",
    "admission_seconds",
    "admission_wall_seconds",
    "admission_segments",
    "interleaved_passes",
    "prefill",
    "stalled_seconds",
    "passes",
    "committed",
    "position",
    "lane",
    "vision",
)


class Qwen38DeviceLinkError(RuntimeError):
    """The link failed: a malformed frame, a protocol mismatch, a daemon that is gone or did not answer."""


# --------------------------------------------------------------------------- frames


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    index = getattr(value, "__index__", None)
    if callable(index):
        return int(index())
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return number if math.isfinite(number) else str(value)


def send_frame(sock: socket.socket, lock: threading.Lock, message: Mapping[str, Any], blob: bytes = b"") -> None:
    data = json.dumps(message, separators=(",", ":"), default=_json_default).encode("utf-8")
    if len(data) > MAX_JSON_BYTES or len(blob) > MAX_BLOB_BYTES:
        raise Qwen38DeviceLinkError(f"frame too large: {len(data)} JSON bytes, {len(blob)} blob bytes")
    with lock:
        sock.sendall(_HEADER.pack(MAGIC, len(data), len(blob)) + data)
        if blob:
            sock.sendall(blob)


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buffer = bytearray(count)
    view = memoryview(buffer)
    received = 0
    while received < count:
        got = sock.recv_into(view[received:])
        if got == 0:
            raise EOFError("the link closed")
        received += got
    return bytes(buffer)


def recv_frame(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    magic, json_bytes, blob_bytes = _HEADER.unpack(_recv_exact(sock, _HEADER.size))
    if magic != MAGIC:
        raise Qwen38DeviceLinkError(f"not a device link frame (magic {magic!r})")
    if json_bytes > MAX_JSON_BYTES or blob_bytes > MAX_BLOB_BYTES:
        raise Qwen38DeviceLinkError(f"frame too large: {json_bytes} JSON bytes, {blob_bytes} blob bytes")
    message = json.loads(_recv_exact(sock, json_bytes).decode("utf-8"))
    if not isinstance(message, dict) or not isinstance(message.get("op"), str):
        raise Qwen38DeviceLinkError("a frame must be a JSON object with an op")
    return message, _recv_exact(sock, blob_bytes) if blob_bytes else b""


# --------------------------------------------------------------------------- what a ticket carries


def encode_images(images: Sequence[Any]) -> tuple[list[dict[str, Any]], bytes]:
    """Decoded images (``Qwen38DecodedImage``) as metadata and one blob of their RGB pixels, in prompt order."""

    metas: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    for image in images:
        rgb = image.image if image.image.mode == "RGB" else image.image.convert("RGB")
        data = rgb.tobytes()
        metas.append(
            {
                "width": int(image.width),
                "height": int(image.height),
                "detail": str(image.detail),
                "grid": [int(value) for value in image.grid.as_tuple()],
                "sha256": str(image.sha256),
                "size": [int(value) for value in rgb.size],
                "offset": offset,
                "length": len(data),
            }
        )
        chunks.append(data)
        offset += len(data)
    return metas, b"".join(chunks)


def decode_images(metas: Sequence[Mapping[str, Any]], blob: bytes) -> list[Any]:
    """``encode_images``'s inverse: the same pixels, size, detail, grid and digest."""

    from PIL import Image

    from models.demos.blackhole.qwen38_flash_next.mrope import Qwen38ImageGrid
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vision_inputs import Qwen38DecodedImage

    images = []
    for meta in metas:
        size = tuple(int(value) for value in meta["size"])
        start, length = int(meta["offset"]), int(meta["length"])
        if len(size) != 2 or min(size) <= 0 or length != size[0] * size[1] * 3 or not 0 <= start <= len(blob) - length:
            raise ValueError(f"image pixels do not fit the frame: size {size}, bytes {start}+{length} of {len(blob)}")
        grid = tuple(int(value) for value in meta["grid"])
        if len(grid) != 3:
            raise ValueError(f"an image grid is (t, h, w), got {grid}")
        images.append(
            Qwen38DecodedImage(
                Image.frombytes("RGB", size, blob[start : start + length]),
                int(meta["width"]),
                int(meta["height"]),
                str(meta["detail"]),
                Qwen38ImageGrid(*grid),
                str(meta["sha256"]),
            )
        )
    return images


def ticket_record(ticket: Qwen38LaneTicket) -> dict[str, Any]:
    """The finished ticket's record: ``RECORD_FIELDS``, its times relative to its submit, its stream's counters."""

    record = {name: getattr(ticket, name) for name in RECORD_FIELDS}
    for name in ("admitted_at", "first_pass_at", "finished_at"):
        value = getattr(ticket, name)
        record[name.replace("_at", "_after")] = None if value is None else value - ticket.submitted
    stream = ticket.stream
    record["stream"] = (
        None
        if stream is None
        else {
            "forced_think_ends": stream.forced_think_ends,
            "forced_inside": stream.forced_inside,
            "forced_last": stream.forced_last,
        }
    )
    return record


def apply_record(ticket: Qwen38LaneTicket, record: Mapping[str, Any]) -> None:
    """The daemon's record on the front end's ticket (its times on the front end's clock, from its own submit)."""

    for name in RECORD_FIELDS:
        setattr(ticket, name, record.get(name))
    ticket.admission_segments = dict(record.get("admission_segments") or {})
    ticket.prefill = dict(record.get("prefill") or {})
    for name in ("interleaved_passes", "passes", "committed", "position"):
        setattr(ticket, name, int(record.get(name) or 0))
    for name in ("queue_wait", "admission_seconds", "admission_wall_seconds", "stalled_seconds"):
        setattr(ticket, name, float(record.get(name) or 0.0))
    for name in ("admitted_at", "first_pass_at", "finished_at"):
        after = record.get(name.replace("_at", "_after"))
        setattr(ticket, name, None if after is None else ticket.submitted + float(after))
    stream = record.get("stream")
    ticket.stream = None if stream is None else SimpleNamespace(**stream)


def _require_int(value: Any, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"{label} must be an int{'' if minimum is None else f' >= {minimum}'}, got {value!r}")
    return value


# --------------------------------------------------------------------------- the daemon's side


class _DaemonConnection:
    """One front end: its frames in, its tickets' events out; its requests end when it goes."""

    def __init__(self, server: "Qwen38DeviceLinkServer", sock: socket.socket) -> None:
        self.server = server
        self.sock = sock
        self.send_lock = threading.Lock()
        self.tickets: dict[str, Qwen38LaneTicket] = {}
        self.lock = threading.Lock()
        self.alive = True

    def send(self, message: Mapping[str, Any], blob: bytes = b"") -> bool:
        if not self.alive:
            return False
        try:
            send_frame(self.sock, self.send_lock, message, blob)
            return True
        except (OSError, Qwen38DeviceLinkError):
            self.alive = False
            return False

    def run(self) -> None:
        try:
            hello, _ = recv_frame(self.sock)
            if hello.get("op") != "hello" or hello.get("protocol") != PROTOCOL_VERSION:
                self.send({"op": "error", "message": f"the daemon speaks protocol {PROTOCOL_VERSION}, got {hello!r}"})
                return
            if not self.send({"op": "hello", "protocol": PROTOCOL_VERSION, "info": self.server.info()}):
                return
            fatal = self.server.fatal_message
            if fatal is not None:
                self.send({"op": "fatal", "error": fatal})
            while True:
                message, blob = recv_frame(self.sock)
                self._dispatch(message, blob)
        except (EOFError, OSError, ValueError, Qwen38DeviceLinkError):
            pass
        finally:
            self.alive = False
            self._abandon()
            try:
                self.sock.close()
            except OSError:
                pass
            self.server.forget(self)

    def _dispatch(self, message: dict[str, Any], blob: bytes) -> None:
        op = message["op"]
        seq = message.get("seq")
        if op == "submit":
            self._submit(message, blob, seq)
        elif op == "cancel":
            with self.lock:
                ticket = self.tickets.get(str(message.get("request_id")))
            reason = message.get("reason")
            if ticket is not None and ticket.cancelled is None and isinstance(reason, str) and reason:
                ticket.cancel(reason)
        elif op == "withdraw":
            with self.lock:
                ticket = self.tickets.get(str(message.get("request_id")))
            withdrawn = ticket is not None and self.server.scheduler.withdraw(ticket)
            if withdrawn:
                self._retire(ticket)
            self.send({"op": "withdrawn", "seq": seq, "withdrawn": bool(withdrawn)})
        elif op == "status":
            self.send({"op": "status", "seq": seq, "status": self.server.status()})
        else:
            self.send({"op": "error", "seq": seq, "message": f"unknown op {op!r}"})

    def _ticket(self, message: Mapping[str, Any], blob: bytes) -> Qwen38LaneTicket:
        request_id = message.get("request_id")
        if not isinstance(request_id, str) or not 0 < len(request_id) <= MAX_REQUEST_ID_CHARACTERS:
            raise ValueError(f"request_id must be a nonempty string of at most {MAX_REQUEST_ID_CHARACTERS} characters")
        prompt_ids = message.get("prompt_ids")
        if not isinstance(prompt_ids, list) or not prompt_ids:
            raise ValueError("prompt_ids must be a nonempty list")
        prompt_ids = [_require_int(token, "a prompt id", minimum=0) for token in prompt_ids]
        limit = self.server.max_prompt_tokens
        if limit is not None and len(prompt_ids) > limit:
            raise ValueError(f"the prompt's {len(prompt_ids)} ids exceed the daemon's context limit {limit}")
        think_budget = message.get("think_budget")
        if think_budget is not None:
            think_budget = _require_int(think_budget, "think_budget", minimum=0)
        images = decode_images(message.get("images") or [], blob)
        vision_positions = None
        if images:
            from models.demos.blackhole.qwen38_flash_next import mrope

            vision_positions = mrope.mrope_positions(prompt_ids, [image.grid for image in images])
        return Qwen38LaneTicket(
            request_id=request_id,
            prompt_ids=prompt_ids,
            max_tokens=_require_int(message.get("max_tokens"), "max_tokens", minimum=1),
            stop_ids=tuple(_require_int(token, "a stop id", minimum=0) for token in message.get("stop_ids") or ()),
            think_budget=think_budget,
            images=images,
            vision_positions=vision_positions,
            checkpoint=bool(message.get("checkpoint")),
        )

    def _submit(self, message: Mapping[str, Any], blob: bytes, seq: Any) -> None:
        try:
            ticket = self._ticket(message, blob)
        except (ValueError, TypeError, KeyError) as error:
            self.send({"op": "rejected", "seq": seq, "message": f"{type(error).__name__}: {error}"})
            return
        with self.lock:
            if ticket.request_id in self.tickets:
                self.send({"op": "rejected", "seq": seq, "message": f"request {ticket.request_id} is already live"})
                return
            self.tickets[ticket.request_id] = ticket
        try:
            self.server.scheduler.submit(ticket)
        except Qwen38LaneSchedulerBusy as error:
            with self.lock:
                self.tickets.pop(ticket.request_id, None)
            self.send({"op": "busy", "seq": seq, "message": str(error)})
            return
        self.send({"op": "submitted", "seq": seq})
        threading.Thread(
            target=self._forward, args=(ticket,), name=f"link-forward-{ticket.request_id}", daemon=True
        ).start()

    def _retire(self, ticket: Qwen38LaneTicket) -> None:
        """A withdrawn ticket: the scheduler will never end it, so its forwarder ends here and says nothing."""

        ticket.link_withdrawn = True
        ticket.tokens.put((None, "withdrawn"))

    def _forward(self, ticket: Qwen38LaneTicket) -> None:
        admitted = False
        try:
            while True:
                try:
                    items = [ticket.tokens.get(timeout=FORWARD_POLL_SECONDS)]
                except queue.Empty:
                    if not admitted and ticket.admitted_at is not None:
                        admitted = self._admitted(ticket)
                    continue
                while items[-1][0] is not None:
                    try:
                        items.append(ticket.tokens.get_nowait())
                    except queue.Empty:
                        break
                if getattr(ticket, "link_withdrawn", False):
                    return
                if not admitted and ticket.admitted_at is not None:
                    admitted = self._admitted(ticket)
                tokens = [[token, finish] for token, finish in items if token is not None]
                if tokens:
                    self.send({"op": "tokens", "request_id": ticket.request_id, "items": tokens})
                if items[-1][0] is None:
                    if not admitted and ticket.admitted_at is not None:
                        self._admitted(ticket)
                    self.send({"op": "finish", "request_id": ticket.request_id, "record": ticket_record(ticket)})
                    return
        finally:
            with self.lock:
                if self.tickets.get(ticket.request_id) is ticket:
                    del self.tickets[ticket.request_id]

    def _admitted(self, ticket: Qwen38LaneTicket) -> bool:
        self.send(
            {
                "op": "admitted",
                "request_id": ticket.request_id,
                "lane": ticket.lane,
                "admitted_after": ticket.admitted_at - ticket.submitted,
            }
        )
        return True

    def _abandon(self) -> None:
        """The front end went: its queued requests give up their places, its admitted ones end at the next pass
        boundary (``disconnected``), as a client that hangs up does."""

        with self.lock:
            tickets = list(self.tickets.values())
        for ticket in tickets:
            if ticket.done.is_set():
                continue
            if self.server.scheduler.withdraw(ticket):
                self._retire(ticket)
            elif ticket.cancelled is None:
                ticket.cancel(DISCONNECTED)


class Qwen38DeviceLinkServer:
    """The daemon's socket: ``bind`` claims the path early (a live daemon there refuses the start), ``start``
    accepts front ends once the device is ready, ``announce_fatal`` tells them the device failed."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        scheduler: Any,
        *,
        max_prompt_tokens: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.scheduler = scheduler
        self.max_prompt_tokens = max_prompt_tokens
        self._info: Callable[[], dict[str, Any]] = dict
        self._status: Callable[[], dict[str, Any]] = dict
        self.listener: socket.socket | None = None
        self.connections: set[_DaemonConnection] = set()
        self.lock = threading.Lock()
        self.closed = False
        self.fatal_message: str | None = None
        self.connections_total = 0
        self.accept_thread: threading.Thread | None = None

    def bind(self) -> None:
        if self.path.exists() or self.path.is_symlink():
            mode = self.path.lstat().st_mode
            if not stat.S_ISSOCK(mode):
                raise Qwen38DeviceLinkError(f"{self.path} exists and is not a socket")
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(str(self.path))
            except (ConnectionRefusedError, FileNotFoundError):
                self.path.unlink()  # a stale socket: its daemon is gone
            else:
                raise Qwen38DeviceLinkError(f"a device daemon already serves {self.path}")
            finally:
                probe.close()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(self.path))
            os.chmod(self.path, 0o600)
        except BaseException:
            listener.close()
            raise
        self.listener = listener

    def start(self, *, info: Callable[[], dict[str, Any]], status: Callable[[], dict[str, Any]]) -> None:
        if self.listener is None:
            self.bind()
        self._info, self._status = info, status
        self.listener.listen(16)
        self.listener.settimeout(0.5)
        self.accept_thread = threading.Thread(target=self._accept, name="link-accept", daemon=True)
        self.accept_thread.start()

    def info(self) -> dict[str, Any]:
        return self._info()

    def status(self) -> dict[str, Any]:
        return self._status()

    def _accept(self) -> None:
        while not self.closed:
            try:
                sock, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            sock.settimeout(None)
            connection = _DaemonConnection(self, sock)
            with self.lock:
                if self.closed:
                    sock.close()
                    return
                self.connections.add(connection)
                self.connections_total += 1
            threading.Thread(target=connection.run, name="link-connection", daemon=True).start()

    def forget(self, connection: _DaemonConnection) -> None:
        with self.lock:
            self.connections.discard(connection)

    @property
    def connection_count(self) -> int:
        with self.lock:
            return len(self.connections)

    def announce_fatal(self, error: BaseException | str) -> None:
        self.fatal_message = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        with self.lock:
            connections = list(self.connections)
        for connection in connections:
            connection.send({"op": "fatal", "error": self.fatal_message})

    def close(self) -> None:
        """No new front ends; the connected ones are closed (their requests end ``disconnected``)."""

        with self.lock:
            self.closed = True
            connections = list(self.connections)
        if self.listener is not None:
            try:
                self.listener.close()
            except OSError:
                pass
        try:
            if self.path.is_socket():
                self.path.unlink()
        except OSError:
            pass
        for connection in connections:
            try:
                connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


# --------------------------------------------------------------------------- the front end's side


class Qwen38RemoteLaneScheduler:
    """The front end's stand-in for ``Qwen38LaneScheduler``: the attributes the lanes handler uses, over the link.

    ``submit`` registers the ticket and waits for the daemon's answer (``Qwen38LaneSchedulerBusy`` as in process);
    the reader thread feeds the ticket's queue with the delivered items and, at the finish, sets the ticket's record
    and the end marker; a cancel the handler sets on the ticket reaches the daemon within ``CANCEL_POLL_SECONDS``.
    A link that fails is ``fatal``: every live request ends ``error`` and the handler ends the process."""

    def __init__(self, sock: socket.socket, info: Mapping[str, Any]) -> None:
        self.sock = sock
        self.info = dict(info)
        lanes = self.info["lanes"]
        self.lanes = int(lanes["lanes"])
        self.drafts = int(lanes["drafts"])
        self.queue_limit = int(lanes["queue_limit"])
        self.send_lock = threading.Lock()
        self.lock = threading.Lock()
        self.tickets: dict[str, Qwen38LaneTicket] = {}
        self.pending: dict[int, tuple[threading.Event, list[Any]]] = {}
        self.sequence = itertools.count(1)
        self.cancels_sent: dict[str, str] = {}
        self.fatal: BaseException | None = None
        self.stopping = False
        self.running = True
        self.last_status: dict[str, Any] = dict(lanes.get("status") or {})
        self.drained = threading.Condition(self.lock)
        self.reader = threading.Thread(target=self._read, name="link-reader", daemon=True)
        self.reader.start()
        self.canceller = threading.Thread(target=self._forward_cancels, name="link-cancels", daemon=True)
        self.canceller.start()

    @classmethod
    def connect(
        cls, path: str | os.PathLike[str], *, timeout_seconds: float, hello: Mapping[str, Any] | None = None
    ) -> "Qwen38RemoteLaneScheduler":
        """Connect to the daemon at ``path``, waiting up to ``timeout_seconds`` for it to listen (it does at READY)."""

        deadline = time.monotonic() + timeout_seconds
        while True:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(str(path))
                break
            except (FileNotFoundError, ConnectionRefusedError) as error:
                sock.close()
                if time.monotonic() >= deadline:
                    raise Qwen38DeviceLinkError(
                        f"no device daemon at {path} after {timeout_seconds} s: {error}"
                    ) from error
                time.sleep(CONNECT_RETRY_SECONDS)
        lock = threading.Lock()
        try:
            send_frame(sock, lock, {"op": "hello", "protocol": PROTOCOL_VERSION, "pid": os.getpid(), **(hello or {})})
            sock.settimeout(RPC_TIMEOUT_SECONDS)
            message, _ = recv_frame(sock)
            sock.settimeout(None)
        except (OSError, EOFError, ValueError) as error:
            sock.close()
            raise Qwen38DeviceLinkError(f"the device daemon at {path} did not greet: {error}") from error
        if message.get("op") != "hello" or message.get("protocol") != PROTOCOL_VERSION:
            sock.close()
            raise Qwen38DeviceLinkError(f"the device daemon at {path} answered {message!r}")
        return cls(sock, message["info"])

    # -- the scheduler's interface -------------------------------------------------------------

    def submit(self, ticket: Qwen38LaneTicket) -> Qwen38LaneTicket:
        if self.stopping:
            raise Qwen38LaneSchedulerBusy("the server is stopping")
        if self.fatal is not None:
            raise Qwen38LaneSchedulerBusy(f"the device daemon is unavailable: {self.fatal}")
        metas, blob = encode_images(ticket.images)
        ticket.submitted = time.perf_counter()
        with self.lock:
            if ticket.request_id in self.tickets:
                raise ValueError(f"request {ticket.request_id} is already live")
            self.tickets[ticket.request_id] = ticket
        try:
            reply = self._rpc(
                {
                    "op": "submit",
                    "request_id": ticket.request_id,
                    "prompt_ids": list(ticket.prompt_ids),
                    "max_tokens": ticket.max_tokens,
                    "stop_ids": list(ticket.stop_ids),
                    "think_budget": ticket.think_budget,
                    "checkpoint": bool(ticket.checkpoint),
                    "images": metas,
                },
                blob,
            )
        except Qwen38DeviceLinkError as error:
            self._drop(ticket)
            raise Qwen38LaneSchedulerBusy(f"the device daemon did not take the request: {error}") from error
        if reply["op"] == "submitted":
            return ticket
        self._drop(ticket)
        raise Qwen38LaneSchedulerBusy(str(reply.get("message") or reply))

    def withdraw(self, ticket: Qwen38LaneTicket) -> bool:
        try:
            withdrawn = bool(self._rpc({"op": "withdraw", "request_id": ticket.request_id}).get("withdrawn"))
        except Qwen38DeviceLinkError:
            return False
        if withdrawn:
            self._drop(ticket)
        return withdrawn

    def status(self) -> dict[str, Any]:
        try:
            status = self._rpc({"op": "status"}, timeout=RPC_TIMEOUT_SECONDS)["status"]
        except Qwen38DeviceLinkError:
            return dict(self.last_status)
        self.last_status = dict(status.get("lanes") or {})
        return dict(self.last_status)

    @property
    def active_count(self) -> int:
        return int(self.status().get("active") or 0)

    @property
    def waiting_count(self) -> int:
        return int(self.status().get("waiting") or 0)

    @property
    def requests_done(self) -> int:
        return int(self.status().get("requests_done") or 0)

    def stop(self) -> None:
        """The front end's stop: no new requests; the live ones end at the daemon's next pass boundary
        (``shutdown``), as the one-process server's drain ends them."""

        with self.lock:
            self.stopping = True
            tickets = list(self.tickets.values())
        for ticket in tickets:
            if ticket.cancelled is None and not ticket.done.is_set():
                ticket.cancel(FINISH_SHUTDOWN)

    def wait_drained(self, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        with self.lock:
            while self.tickets:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self.drained.wait(timeout=min(remaining, 0.5))
        return True

    def close(self) -> None:
        self.running = False
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    # -- the link ------------------------------------------------------------------------------

    def _drop(self, ticket: Qwen38LaneTicket) -> None:
        with self.lock:
            if self.tickets.get(ticket.request_id) is ticket:
                del self.tickets[ticket.request_id]
                self.cancels_sent.pop(ticket.request_id, None)
                self.drained.notify_all()

    def _rpc(self, message: Mapping[str, Any], blob: bytes = b"", *, timeout: float = RPC_TIMEOUT_SECONDS):
        seq = next(self.sequence)
        event = threading.Event()
        slot: list[Any] = []
        with self.lock:
            if self.fatal is not None:
                raise Qwen38DeviceLinkError(f"the link is down: {self.fatal}")
            self.pending[seq] = (event, slot)
        try:
            send_frame(self.sock, self.send_lock, {**message, "seq": seq}, blob)
        except (OSError, Qwen38DeviceLinkError) as error:
            with self.lock:
                self.pending.pop(seq, None)
            raise Qwen38DeviceLinkError(f"the link is down: {error}") from error
        if not event.wait(timeout):
            with self.lock:
                self.pending.pop(seq, None)
            raise Qwen38DeviceLinkError(f"the device daemon did not answer {message['op']} within {timeout} s")
        reply = slot[0]
        if isinstance(reply, BaseException):
            raise Qwen38DeviceLinkError(str(reply)) from reply
        return reply

    def _read(self) -> None:
        error: BaseException | None = None
        try:
            while True:
                message, _ = recv_frame(self.sock)
                self._handle(message)
        except (EOFError, OSError, ValueError, Qwen38DeviceLinkError) as caught:
            error = caught
        finally:
            self._fail(error)

    def _handle(self, message: dict[str, Any]) -> None:
        op = message["op"]
        if "seq" in message and message["seq"] is not None:
            with self.lock:
                waiter = self.pending.pop(message["seq"], None)
            if waiter is not None:
                event, slot = waiter
                slot.append(message)
                event.set()
            return
        if op == "fatal":
            self.fatal = Qwen38DeviceLinkError(f"the device daemon failed: {message.get('error')}")
            return
        with self.lock:
            ticket = self.tickets.get(str(message.get("request_id")))
        if ticket is None:
            return
        if op == "admitted":
            ticket.lane = message.get("lane")
            after = message.get("admitted_after")
            ticket.admitted_at = None if after is None else ticket.submitted + float(after)
        elif op == "tokens":
            for token, finish in message.get("items") or ():
                ticket.committed += 1
                ticket.tokens.put((token, finish))
        elif op == "finish":
            apply_record(ticket, message.get("record") or {})
            ticket.finish = ticket.finish or "error"
            self._drop(ticket)
            ticket.tokens.put((None, ticket.finish))
            ticket.done.set()

    def _fail(self, error: BaseException | None) -> None:
        """The link is gone: every live request ends ``error``, every waiting call fails, the front end learns."""

        if self.fatal is None:
            self.fatal = Qwen38DeviceLinkError(
                "the device daemon closed the link" if error is None else f"the device link failed: {error}"
            )
        with self.lock:
            tickets = list(self.tickets.values())
            self.tickets.clear()
            pending = list(self.pending.values())
            self.pending.clear()
            self.drained.notify_all()
        for event, slot in pending:
            slot.append(self.fatal)
            event.set()
        for ticket in tickets:
            if not ticket.done.is_set():
                ticket.finish = "error"
                ticket.finish_detail = str(self.fatal)
                ticket.tokens.put((None, "error"))
                ticket.done.set()
        self.running = False

    def _forward_cancels(self) -> None:
        while self.running and self.fatal is None:
            time.sleep(CANCEL_POLL_SECONDS)
            with self.lock:
                live = [(request_id, ticket.cancelled) for request_id, ticket in self.tickets.items()]
            for request_id, reason in live:
                if reason is None or self.cancels_sent.get(request_id) == reason:
                    continue
                self.cancels_sent[request_id] = reason
                try:
                    send_frame(self.sock, self.send_lock, {"op": "cancel", "request_id": request_id, "reason": reason})
                except (OSError, Qwen38DeviceLinkError):
                    return


# --------------------------------------------------------------------------- the front end's session and vision


class _RemoteMTP:
    """An MTP chain as the front end knows it: its summary (``/health``) and its draft count."""

    def __init__(self, summary: Mapping[str, Any], drafts: int | None) -> None:
        self._summary = dict(summary)
        self.drafts = drafts

    def summary(self) -> dict[str, Any]:
        return dict(self._summary)


def frontend_session(info: Mapping[str, Any], template: Any):
    """The host half of the daemon's ``Qwen38ChatSession``: the template, ``render`` and ``require_budget`` on the
    daemon's context limit and prefill mode, and the chain's facts ``/health`` reports.  It runs no device call (the
    lanes request path calls none: ``test_lanes_request_path_calls_no_device_method_of_the_session``)."""

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession

    facts = info["session"]
    chains = {
        int(drafts): _RemoteMTP(summary, int(drafts)) for drafts, summary in (facts.get("mtp_chains") or {}).items()
    }
    mtp = None if facts.get("mtp") is None else _RemoteMTP(facts["mtp"], facts.get("mtp_drafts"))
    chain = SimpleNamespace(
        allocated_context=int(facts["allocated_context"]),
        chunk_trace_id="remote" if facts.get("chunk_trace_available") else None,
        sampling=None,
        mtp=mtp,
        mtp_chains=chains,
        program_cache_entries=facts.get("program_cache_entries"),
    )
    session = Qwen38ChatSession(
        chain,
        template,
        context_limit=int(facts["context_limit"]),
        prefill_mode=str(facts["prefill_mode"]),
        allocated_context=int(facts["allocated_context"]),
    )
    session.requests_served = int(facts.get("requests_served") or 0)
    session.last_tokens_per_second = facts.get("last_tokens_per_second")
    return session


class Qwen38RemoteVision:
    """The daemon's tower residency as the front end needs it: the refusal rule (``Qwen38VisionResidency``'s) on
    the daemon's buckets and the summary ``/health`` reports; the tower itself runs on the daemon."""

    def __init__(self, info: Mapping[str, Any]) -> None:
        self.resident = bool(info["resident"])
        self.shortfall = info.get("shortfall")
        self.buckets = tuple(int(rows) for rows in info["buckets"])
        self._summary = dict(info["summary"])

    def refusal_reason(self, patches: int | None = None) -> str | None:
        from models.demos.blackhole.qwen38_flash_next.ttnn.vision_residency import bucket_rows

        if not self.resident:
            return self.shortfall or "the vision tower is not resident in this process"
        if patches is not None:
            try:
                bucket_rows(patches, self.buckets)
            except ValueError as error:
                return str(error)
        return None

    def vision_summary(self) -> dict[str, Any]:
        return dict(self._summary)


def vision_link_info(residency: Any) -> dict[str, Any] | None:
    """The daemon's residency as ``Qwen38RemoteVision`` takes it (None: no residency, as ``server.vision``)."""

    if residency is None:
        return None
    return {
        "resident": residency.tower is not None,
        "shortfall": residency.shortfall,
        "buckets": [int(rows) for rows in residency.buckets],
        "summary": residency.vision_summary(),
    }
