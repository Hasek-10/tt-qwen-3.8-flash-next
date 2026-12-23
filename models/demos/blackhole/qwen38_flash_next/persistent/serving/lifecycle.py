# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The request lifecycle of a server that decodes through the persistent path, its step watchdog, and its failure
policy. Pure logic: the clock is passed in, nothing touches a device.

What production does today, which this keeps (SERVING.md section 4):

- A failure inside the device section of a request poisons the session (``Qwen38ChatSession.complete`` in
  tools/qwen38_chat_session.py sets ``self.poisoned``); the request gets a 500 and the server's ``fatal`` is set
  (``Qwen38ChatHandler._serve`` in tools/qwen38_chat_server.py); ``serve_forever`` raises it at its next poll
  (``Qwen38ChatHTTPServer.service_actions``) and ``main`` exits 1. systemd restarts it (``Restart=on-failure``) and
  ``reset_if_needed.py`` resets the boards because the run did not stop cleanly.
- A request with no completed device step for ``--stall-seconds`` (300 by default in run_qwen38_chat_server.sh) sets
  the same ``fatal`` (the request's heartbeat thread in ``Qwen38ChatHandler.do_POST``).
- A request error (bad ids, over budget) is raised before the device section and changes nothing.
- The client going away is not a failure: generation stops with ``disconnected``.

What changes for the persistent path: one launch spans a whole layer (stage 2) or a whole step (stage 3), so a hang is
seen as one launch that never completes. The step watchdog here detects it in seconds instead of 300 s, and the policy
never exits silently for a board reset (the harness's ``oneshot.guarded`` exits 3): it fails the request, marks the
server unhealthy with the reason, and exits non-zero so the supervisor's reset is recorded.

The chat server's persistent mode uses this module through ``server_mode.PersistentDecodeMode.start_watchdog``:
``DeviceWaitWatch`` around the chain's device calls, ``HangMonitor`` beside the device thread, ``decide`` for what
follows a hang, and ``bounded_call`` for the mesh close after one.
"""

from __future__ import annotations

import dataclasses
import enum
import threading
import time
from typing import Any, Callable

from . import position as pos


class Phase(enum.Enum):
    CLOSED = "closed"  # no chain
    PREPARING = "preparing"  # hooks installed, programs compiling, traces captured (Qwen38TracedChain.open)
    READY = "ready"  # between requests
    PREFILLING = "prefilling"  # the prompt but its last token
    HANDOFF = "handoff"  # production's prefill state into the persistent layout
    DECODING = "decoding"  # persistent steps (the prompt's last token is the first one)
    HANDING_BACK = "handing_back"  # the persistent layout back into production's (fallback, MTP)
    FAILED = "failed"  # the request failed; the decision says what follows
    UNHEALTHY = "unhealthy"  # no more requests; /health says why; the process is about to exit
    STOPPED = "stopped"


ALLOWED: dict[Phase, frozenset[Phase]] = {
    Phase.CLOSED: frozenset({Phase.PREPARING}),
    Phase.PREPARING: frozenset({Phase.READY, Phase.FAILED}),
    Phase.READY: frozenset({Phase.PREFILLING, Phase.DECODING, Phase.STOPPED, Phase.FAILED}),
    Phase.PREFILLING: frozenset({Phase.HANDOFF, Phase.DECODING, Phase.READY, Phase.FAILED}),
    Phase.HANDOFF: frozenset({Phase.DECODING, Phase.FAILED}),
    Phase.DECODING: frozenset({Phase.HANDING_BACK, Phase.READY, Phase.FAILED}),
    Phase.HANDING_BACK: frozenset({Phase.READY, Phase.FAILED}),
    Phase.FAILED: frozenset({Phase.READY, Phase.UNHEALTHY}),
    Phase.UNHEALTHY: frozenset({Phase.STOPPED}),
    Phase.STOPPED: frozenset(),
}

DEVICE_PHASES = frozenset({Phase.PREPARING, Phase.PREFILLING, Phase.HANDOFF, Phase.DECODING, Phase.HANDING_BACK})


class LifecycleError(RuntimeError):
    """A transition the lifecycle does not allow."""


class FailureKind(enum.Enum):
    REQUEST_ERROR = "request_error"  # rejected before any device work (production: Qwen38ChatRequestError)
    HOST_BEFORE_ENQUEUE = "host_before_enqueue"  # a host error before this request enqueued anything
    DEVICE_ERROR = "device_error"  # an exception from a device call or a failed device check
    HANG = "hang"  # a launch or step past its deadline
    STATE_MISMATCH = "state_mismatch"  # the device position or a handoff check disagrees with the host


@dataclasses.dataclass(frozen=True)
class Decision:
    """What follows a failure."""

    http_status: int  # the failed request's answer
    poison: bool  # the device state can no longer be trusted
    unhealthy: bool  # refuse new requests, /health answers 503 with ``reason``
    exit_status: int | None  # None: keep serving
    bounded_close_seconds: float | None  # close the mesh in a thread with this timeout, then exit (None: normal close)
    board_reset: str  # "none" or "supervisor" (the next start's reset_if_needed.py, recorded in the run's result.json)
    reason: str


HANG_CLOSE_SECONDS = 30.0  # a wedged device may never return from close_mesh_device; give it this long


def decide(kind: FailureKind, detail: str, *, phase: Phase) -> Decision:
    """The failure policy (SERVING.md section 4.3)."""

    if kind is FailureKind.REQUEST_ERROR:
        return Decision(400, False, False, None, None, "none", detail)
    if kind is FailureKind.HOST_BEFORE_ENQUEUE and phase in (Phase.READY, Phase.PREFILLING, Phase.HANDOFF):
        # nothing of this step reached the device: the state is the one the last completed step left, in production's
        # layout (a refused handover writes nothing)
        return Decision(500, False, False, None, None, "none", detail)
    if kind is FailureKind.HANG:
        return Decision(500, True, True, 1, HANG_CLOSE_SECONDS, "supervisor", f"device hang: {detail}")
    # a device error or a state mismatch: production's poison rule; the boards may be fine, the state is not
    return Decision(500, True, True, 1, None, "supervisor", f"{kind.value}: {detail}")


@dataclasses.dataclass
class StepWatchdog:
    """A deadline per unit of device work, checked by a thread outside the device thread.

    ``expected_seconds`` is the unit's normal time (a decode step: about 10 ms persistent against 32.6 ms production,
    NOTES.md section 0 and the morning profile; a 2,048-row prefill slab is far longer). The deadline is ``factor``
    times that, but at least ``floor_seconds`` (the host can stall that long without a hang: page faults, the GIL)
    and at most ``ceiling_seconds`` (the server's --stall-seconds).
    """

    factor: float = 50.0
    floor_seconds: float = 2.0
    ceiling_seconds: float = 300.0
    _armed: tuple[float, float, str] | None = None  # (start, deadline, what)
    completed: int = 0
    longest_seconds: float = 0.0

    def deadline_for(self, expected_seconds: float) -> float:
        if expected_seconds <= 0:
            raise ValueError(f"expected seconds must be positive, got {expected_seconds}")
        return min(self.ceiling_seconds, max(self.floor_seconds, self.factor * expected_seconds))

    def arm(self, now: float, expected_seconds: float, what: str) -> float:
        if self._armed is not None:
            raise LifecycleError(f"the watchdog is already armed for {self._armed[2]}")
        deadline = now + self.deadline_for(expected_seconds)
        self._armed = (now, deadline, what)
        return deadline

    def done(self, now: float) -> float:
        if self._armed is None:
            raise LifecycleError("the watchdog is not armed")
        start, _, _ = self._armed
        self._armed = None
        self.completed += 1
        took = now - start
        self.longest_seconds = max(self.longest_seconds, took)
        return took

    def disarm(self) -> None:
        self._armed = None

    def overdue(self, now: float) -> str | None:
        """The armed unit's description if it is past its deadline, else None."""

        if self._armed is None:
            return None
        start, deadline, what = self._armed
        return f"{what} not done {now - start:.1f} s after it was enqueued" if now > deadline else None


@dataclasses.dataclass
class RequestLifecycle:
    """One server's lifecycle: the phase, the position mirror, the failure and its decision."""

    tracker: pos.PositionTracker
    phase: Phase = Phase.CLOSED
    decision: Decision | None = None
    failure: FailureKind | None = None
    requests: int = 0
    log: list[tuple[Phase, Phase, str]] = dataclasses.field(default_factory=list)

    def _go(self, target: Phase, why: str = "") -> None:
        if target not in ALLOWED[self.phase]:
            raise LifecycleError(f"{self.phase.value} -> {target.value} is not allowed ({why or 'no reason'})")
        self.log.append((self.phase, target, why))
        self.phase = target

    # -- start-up
    def preparing(self) -> None:
        self._go(Phase.PREPARING, "chain open")

    def ready(self) -> None:
        self._go(Phase.READY, "chain open" if self.phase is Phase.PREPARING else "request done")

    @property
    def accepting(self) -> bool:
        return self.phase is Phase.READY

    # -- one request
    def begin(self, prompt_tokens: int, *, reused: int = 0) -> Phase:
        """A request with ``prompt_tokens`` ids, the first ``reused`` already on the device. All but the last prompt
        token are prefill; the last is the first decode step (``Qwen38ChatSession.complete``)."""

        if prompt_tokens <= 0:
            raise ValueError("a request has at least one prompt token")
        if not 0 <= reused < prompt_tokens:
            raise ValueError(f"reused prefix {reused} must be shorter than the prompt ({prompt_tokens})")
        if prompt_tokens > self.tracker.allocated_context:
            raise ValueError(f"prompt of {prompt_tokens} tokens exceeds the allocation of {self.tracker.allocated_context}")
        if not self.accepting:
            raise LifecycleError(f"not accepting requests in phase {self.phase.value}")
        if reused != self.tracker.position:
            # a reset (reused 0) or a snapshot restore to ``reused``: the persistent path's L1 state is not in production's
            # snapshot (state_map.handoff_plan), so it must take over again
            self.tracker.reset(reused)
        self.requests += 1
        if prompt_tokens - 1 > reused:
            self._go(Phase.PREFILLING, f"{prompt_tokens - 1 - reused} prefill tokens")
        else:
            self._go(Phase.DECODING, "prompt of one new token")
            self._ensure_persistent()
        return self.phase

    def _ensure_persistent(self) -> None:
        if self.tracker.persistent_from is None:
            self.tracker.take_over()

    def prefilled(self, position: int, *, by: str) -> Phase:
        """Prefill reached ``position``. ``by``: ``"production"`` (its chunked path or 1-row body: a handoff follows)
        or ``"persistent"`` (teacher-forced through the persistent step: no handoff)."""

        if self.phase is not Phase.PREFILLING:
            raise LifecycleError(f"prefilled in phase {self.phase.value}")
        if by not in ("production", "persistent"):
            raise ValueError(f"prefill by 'production' or 'persistent', got {by!r}")
        if by == "persistent":
            if self.tracker.persistent_from is None or self.tracker.position != position:
                raise LifecycleError(f"a persistent prefill ends where its steps ended ({self.tracker.position}), not at {position}")
            self._go(Phase.DECODING, "teacher-forced through the persistent step")
        else:
            if self.tracker.persistent_from is not None:
                self.tracker.hand_back()  # production's body wrote the state since the last persistent step
            if not self.tracker.position <= position <= self.tracker.allocated_context:
                raise LifecycleError(f"production prefill from {self.tracker.position} cannot end at {position}")
            self.tracker.position = position
            self._go(Phase.HANDOFF, f"production prefill to {position}")
        return self.phase

    def persistent_prefill_start(self) -> None:
        """Teacher-forced prefill through the persistent step: the persistent path decodes from the first prefill token."""

        if self.phase is not Phase.PREFILLING:
            raise LifecycleError(f"persistent prefill in phase {self.phase.value}")
        self._ensure_persistent()

    def handed_over(self) -> None:
        if self.phase is not Phase.HANDOFF:
            raise LifecycleError(f"handed over in phase {self.phase.value}")
        self.tracker.take_over()
        self._go(Phase.DECODING, f"persistent from {self.tracker.position}")

    def stepped(self, count: int = 1) -> pos.StepArgs:
        if self.phase not in (Phase.DECODING, Phase.PREFILLING) or self.tracker.persistent_from is None:
            raise LifecycleError(f"a persistent step in phase {self.phase.value}")
        return self.tracker.advance(count)

    def hand_back(self) -> None:
        if self.phase is not Phase.DECODING:
            raise LifecycleError(f"hand back in phase {self.phase.value}")
        self._go(Phase.HANDING_BACK, f"to production at {self.tracker.position}")
        self.tracker.hand_back()

    def finished(self, reason: str) -> None:
        """The request ended (``length``, ``stop``, ``disconnected``, ``shutdown``): the state stays as decoded."""

        if self.phase not in (Phase.DECODING, Phase.PREFILLING, Phase.HANDING_BACK):
            raise LifecycleError(f"finished in phase {self.phase.value}")
        self._go(Phase.READY, reason)

    # -- failures
    def fail(self, kind: FailureKind, detail: str) -> Decision:
        if self.phase in (Phase.UNHEALTHY, Phase.STOPPED, Phase.CLOSED):
            raise LifecycleError(f"a failure in phase {self.phase.value}: {detail}")
        if self.phase is Phase.FAILED:
            raise LifecycleError(f"a second failure before the first was resolved: {detail}")
        decision = decide(kind, detail, phase=self.phase)
        self._go(Phase.FAILED, detail)
        self.failure, self.decision = kind, decision
        if decision.unhealthy:
            self._go(Phase.UNHEALTHY, decision.reason)
        return decision

    def recover(self) -> None:
        """Back to READY after a failure that left the device state intact; anything else is refused (a poisoned owner
        cannot serve again: ``Qwen38ChatSession.complete`` refuses it)."""

        if self.phase is not Phase.FAILED or self.decision is None or self.decision.poison:
            raise LifecycleError(f"no recovery from phase {self.phase.value}"
                                 + ("" if self.decision is None else f" ({self.decision.reason})"))
        self.failure = self.decision = None
        if self.tracker.persistent_from is not None:
            self.tracker.hand_back()
        self._go(Phase.READY, "recovered")

    def stop(self) -> None:
        self._go(Phase.STOPPED, "stop")

    def health(self) -> tuple[int, dict]:
        """(HTTP status, body) for /health: 503 with the reason once unhealthy (without the persistent mode production
        answers 200 "ready" until it stops; in the mode ``_health_overlay`` in tools/qwen38_chat_server.py answers this way)."""

        if self.phase is Phase.UNHEALTHY:
            return 503, {"status": "unhealthy", "reason": self.decision.reason if self.decision else None}
        status = {Phase.STOPPED: "stopped", Phase.CLOSED: "starting", Phase.PREPARING: "starting"}.get(self.phase, "ready")
        return 200, {"status": status, "phase": self.phase.value, "position": self.tracker.position,
                     "persistent_from": self.tracker.persistent_from}


# ---------------------------------------------------------------------------------------------------- in a server process
class DeviceWaitWatch:
    """``StepWatchdog`` for a server's threads: the device thread brackets each of its device calls with ``begin`` and
    ``end``, and a monitor thread asks ``overdue``.

    One bracket is one unit of device work. A hang is a call that does not come back: a launch that never finishes
    stalls the command queue, so the next blocking call (an event synchronize, a token-row read) waits forever, and a
    host write behind a full queue does too. ``expected_seconds`` is the longest a healthy unit takes: the watchdog's
    deadline for every unit is ``StepWatchdog.deadline_for`` of it. Brackets nest (a chain method that calls another
    is one unit): only the outermost arms and disarms."""

    def __init__(self, watchdog: StepWatchdog, expected_seconds: float, *, clock: Callable[[], float] = time.monotonic):
        self.watchdog, self.expected_seconds, self.clock = watchdog, expected_seconds, clock
        self.deadline_seconds = watchdog.deadline_for(expected_seconds)
        self._lock = threading.Lock()
        self._depth = 0
        self._what: str | None = None

    def begin(self, what: str) -> None:
        with self._lock:
            if self._depth == 0:
                self.watchdog.arm(self.clock(), self.expected_seconds, what)
                self._what = what
            self._depth += 1

    def end(self) -> None:
        with self._lock:
            self._depth -= 1
            if self._depth == 0:
                self._what = None
                if self.watchdog._armed is not None:  # a unit the monitor already called a hang came back: nothing to book
                    self.watchdog.done(self.clock())

    def overdue(self) -> str | None:
        """The unit in flight, if it is past its deadline: what it is and for how long, else None."""

        with self._lock:
            return self.watchdog.overdue(self.clock())

    def status(self) -> dict:
        with self._lock:
            armed = self.watchdog._armed
            return {
                "deadline_seconds": self.deadline_seconds,
                "expected_seconds": self.expected_seconds,
                "completed": self.watchdog.completed,
                "longest_seconds": round(self.watchdog.longest_seconds, 6),
                "in_flight": None if armed is None else {"what": armed[2], "seconds": round(self.clock() - armed[0], 3)},
            }


# The chain's per-step primitives (tools/qwen38_chat_session.py, Qwen38TracedChain): every call a request's device loop
# makes on the chain.  The blocking ones wait for the device; the others enqueue, and wait too once the queue is full.
WATCHED_CHAIN_CALLS = (
    "write_token_row", "execute_head", "execute_tail", "refresh_ple_row", "read_token_row_nonblocking", "record_event",
    "event_synchronize", "pending_value", "read_token_row", "position", "reset_and_seed", "capture_prompt_snapshot",
    "restore_prompt_snapshot",
)


def watch_chain(chain: Any, watch: DeviceWaitWatch, *, where: Callable[[], str] | None = None) -> list[str]:
    """Bracket ``chain``'s per-step primitives with ``watch``: each becomes an attribute of this chain object that
    begins a unit, calls the chain's own method and ends the unit. -> the names wrapped. ``where()`` adds the request's
    place (the committed position) to the unit's description, read when the unit begins."""

    wrapped = []
    for name in WATCHED_CHAIN_CALLS:
        original = getattr(chain, name, None)
        if not callable(original):
            continue

        def call(*args, _name=name, _original=original, **kwargs):
            watch.begin(_name if where is None else f"{_name} ({where()})")
            try:
                return _original(*args, **kwargs)
            finally:
                watch.end()

        setattr(chain, name, call)
        wrapped.append(name)
    return wrapped


class HangMonitor:
    """A thread beside the device thread: it polls a ``DeviceWaitWatch`` and calls ``on_hang(decision)`` once, with
    ``decide(FailureKind.HANG, ...)``, when a unit is past its deadline. It never touches the device."""

    def __init__(self, watch: DeviceWaitWatch, on_hang: Callable[[Decision], None], *, poll_seconds: float = 0.25):
        self.watch, self.on_hang, self.poll_seconds = watch, on_hang, poll_seconds
        self.decision: Decision | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="persistent-step-watchdog", daemon=True)

    def start(self) -> "HangMonitor":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def check(self) -> Decision | None:
        """One poll (the thread's body; callable directly in a test)."""

        if self.decision is None:
            reason = self.watch.overdue()
            if reason is not None:
                self.decision = decide(FailureKind.HANG, reason, phase=Phase.DECODING)
                self.on_hang(self.decision)
        return self.decision

    def _run(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            if self.check() is not None:
                return


def bounded_call(call: Callable[[], Any], seconds: float, *, name: str = "bounded-call") -> tuple[str, BaseException | None]:
    """Run ``call`` on a daemon thread and wait at most ``seconds`` for it. -> ("done", None), ("error", the exception)
    or ("timeout", None). After a timeout the thread is still inside ``call``: the caller must not wait for it again,
    and a process that then exits has to leave without the interpreter's teardown, which could block behind it."""

    box: dict[str, BaseException] = {}

    def run() -> None:
        try:
            call()
        except BaseException as error:  # noqa: BLE001
            box["error"] = error

    thread = threading.Thread(target=run, name=name, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        return "timeout", None
    return ("error", box["error"]) if "error" in box else ("done", None)
