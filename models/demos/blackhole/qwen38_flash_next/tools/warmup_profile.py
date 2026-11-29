# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""A diagnostic of the warm-up (``QWEN38_WARMUP_PROFILE=PATH``, off by default): host vs device time per phase and
where the program cache grows.

Between two phase markers the wall time splits into the time the host spent blocked on the device (inside
``ttnn.synchronize_device``, ``ttnn.event_synchronize`` and ``ttnn.to_torch``: the in-order queue drains first, so a
blocking read waits for every earlier op) and the rest, which is the host's own work (Python, program lookup or
creation, enqueue).  ``ttnn.from_device`` is not wrapped: the chain admits the runtime by that function's own
signature (``resident_decode.b5b_runtime_surface``), and its ``blocking=False`` form does not wait.  Wrappers keep the
original's metadata (``functools.wraps``).  Each decoder layer's forward calls are recorded with their host seconds and the program-cache
entries before and after, which shows whether a layer type's programs repeat across the 48 layers.  Recording stops
at ``chat-server-ready``.  One JSON line per marker and per layer call goes to PATH.
"""

from __future__ import annotations

import functools
import json
import os
import time
from typing import Any, Callable

ENV = "QWEN38_WARMUP_PROFILE"
WAIT_FUNCTIONS = ("synchronize_device", "event_synchronize", "to_torch")
LAYER_METHODS = (
    "forward_decode_generic",
    "forward_chunk_generic",
    "forward_decode_lanes",
    "forward_gdn_rows",
    "forward_ple_rows",
    "forward_decode",
)
STOP_PHASE = "chat-server-ready"


class WarmupProfile:
    def __init__(
        self, path: str, *, ttnn_module: Any, layer_class: Any | None, clock: Callable[[], float] = time.perf_counter
    ):
        self.path = path
        self.ttnn = ttnn_module
        self.layer_class = layer_class
        self.clock = clock
        self.mesh = None
        self.phase = "start"
        self.phase_started = clock()
        self.wait_seconds = 0.0
        self.wait_calls = 0
        self.depth = 0
        self.active = True
        self._originals: list[tuple[Any, str, Any]] = []
        self._file = open(path, "a", encoding="utf-8")

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record, sort_keys=True) + "\n")
        self._file.flush()

    def program_entries(self) -> int | None:
        if self.mesh is None:
            return None
        try:
            return int(self.mesh.num_program_cache_entries())
        except Exception:  # noqa: BLE001 - a diagnostic never fails the start
            return None

    def _wrap_wait(self, name: str, original: Callable) -> Callable:
        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            if (
                name == "synchronize_device"
                and self.mesh is None
                and args
                and hasattr(args[0], "num_program_cache_entries")
            ):
                self.mesh = args[0]
            if not self.active or self.depth:
                return original(*args, **kwargs)
            self.depth += 1
            started = self.clock()
            try:
                return original(*args, **kwargs)
            finally:
                self.wait_seconds += self.clock() - started
                self.wait_calls += 1
                self.depth -= 1

        return wrapper

    def _wrap_layer(self, method: str, original: Callable) -> Callable:
        profile = self

        @functools.wraps(original)
        def wrapper(layer, *args, **kwargs):
            if not profile.active:
                return original(layer, *args, **kwargs)
            before = profile.program_entries()
            started = profile.clock()
            try:
                return original(layer, *args, **kwargs)
            finally:
                profile._write(
                    {
                        "kind": "layer",
                        "phase": profile.phase,
                        "method": method,
                        "layer_index": getattr(layer, "layer_index", None),
                        "layer_type": getattr(getattr(layer, "layer_type", None), "value", None),
                        "host_s": round(profile.clock() - started, 6),
                        "entries_before": before,
                        "entries_after": profile.program_entries(),
                    }
                )

        return wrapper

    def install(self) -> None:
        for name in WAIT_FUNCTIONS:
            original = getattr(self.ttnn, name, None)
            if original is not None:
                self._originals.append((self.ttnn, name, original))
                setattr(self.ttnn, name, self._wrap_wait(name, original))
        if self.layer_class is not None:
            for method in LAYER_METHODS:
                original = self.layer_class.__dict__.get(method)
                if original is not None:
                    self._originals.append((self.layer_class, method, original))
                    setattr(self.layer_class, method, self._wrap_layer(method, original))

    def uninstall(self) -> None:
        for owner, name, original in reversed(self._originals):
            setattr(owner, name, original)
        self._originals.clear()
        self.active = False

    def marker(self, phase: str) -> None:
        if not self.active:
            return
        now = self.clock()
        self._write(
            {
                "kind": "phase",
                "phase": self.phase,
                "next": phase,
                "wall_s": round(now - self.phase_started, 6),
                "device_wait_s": round(self.wait_seconds, 6),
                "wait_calls": self.wait_calls,
                "entries_at_end": self.program_entries(),
            }
        )
        self.phase, self.phase_started, self.wait_seconds, self.wait_calls = phase, now, 0.0, 0
        if phase == STOP_PHASE:
            self.uninstall()
            self._file.close()


def from_environment(environ=os.environ, *, ttnn_module: Any = None, layer_class: Any = None) -> WarmupProfile | None:
    path = environ.get(ENV)
    if not path:
        return None
    if ttnn_module is None:
        import ttnn as ttnn_module  # noqa: PLC0415
    if layer_class is None:
        from models.demos.blackhole.qwen38_flash_next.ttnn.layer import (  # noqa: PLC0415
            Qwen38TTNNDecoderLayer as layer_class,
        )
    profile = WarmupProfile(path, ttnn_module=ttnn_module, layer_class=layer_class)
    profile.install()
    return profile
