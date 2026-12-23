# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A CPU model of a server that mixes production's decode body and the persistent launches in one process
(SERVING.md section 4).

The chat server's persistent mode (``server_mode.PersistentDecodeMode``) does not mix them and does not use this
module: its chain runs the launches alone, through production's own session. This module is where the rules of a mixed
process are written down and tested: taking the state over from production's prefill, handing it back, and what each
costs.

``PersistentDecodeAdapter`` owns the order of things: prepare (install the hooks before the warm pass), begin a
request, prefill (teacher-forced through the persistent step, or production's prefill followed by a handover), step,
hand back to production's body, finish, and recover or give up after a failure. It talks to the device through a
backend:

- ``SimulatedBackend``: a numpy model of the per-layer state production and the persistent launches write
  (state_map), so the whole request lifecycle runs on the CPU in the tests;
- ``ChipBackend``: the calls a mixed server would make. Every method raises ``ChipRequired`` and its docstring names
  the code it would call. Nothing here was run on the chips.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Callable, Protocol

import numpy as np

from . import lifecycle as lc
from . import position as pos
from . import state_map as sm


class ChipRequired(NotImplementedError):
    """This needs the chips (or a ttnn build); the off-chip skeleton stops here."""


@dataclasses.dataclass(frozen=True)
class AdapterConfig:
    allocated_context: int
    # the persistent QSA launch keeps the open block's raw keys in production's raw_key_ring (proposal, SERVING.md 3.4);
    # False is the spike as built (the hub's L1)
    ring_in_dram: bool = False
    # the takeover rule of QsaStep.install as built (persistent/qstep.py:411-412); False once the handover writes the hub's
    # ring tile (or ring_in_dram)
    block_boundary_takeover: bool = True
    # "persistent": teacher-forced through the persistent step (no handoff; the stage-2 test build);
    # "production": production's chunked prefill, then a handover (needs today's experts beside the launch's: SERVING.md 3.5)
    prefill: str = "persistent"
    expected_step_seconds: float = 0.0102  # NOTES.md section 0: 10.215 ms a step at 51 tokens
    watchdog_factor: float = 50.0
    watchdog_floor_seconds: float = 2.0
    stall_seconds: float = 300.0  # run_qwen38_chat_server.sh's default --stall-seconds

    def __post_init__(self):
        if self.prefill not in ("persistent", "production"):
            raise ValueError(f"prefill must be 'persistent' or 'production', got {self.prefill!r}")


class Backend(Protocol):
    def install(self, config: AdapterConfig) -> None: ...
    def launch_step(self, args: pos.StepArgs, token: int) -> None: ...
    def wait_step(self, timeout_seconds: float) -> bool: ...
    def production_step(self, args: pos.StepArgs, token: int) -> None: ...
    def device_position(self) -> int: ...
    def set_device_position(self, position: int) -> None: ...
    def read_generic_ring(self, layer: int) -> np.ndarray: ...
    def write_generic_ring(self, layer: int, ring: np.ndarray) -> None: ...
    def read_hub_ring(self, layer: int) -> np.ndarray: ...
    def write_hub_ring(self, layer: int, image: np.ndarray) -> None: ...
    def read_cache_rows(self, layer: int, start: int, stop: int) -> np.ndarray: ...
    def write_staging(self, layer: int, staging: np.ndarray) -> None: ...
    def reset_state(self) -> None: ...


@dataclasses.dataclass(frozen=True)
class HandoffReport:
    position: int
    direction: str
    actions: tuple[sm.HandoffAction, ...]
    bytes_per_chip: int
    seconds: float


class PersistentDecodeAdapter:
    """The server-side adapter. One per chain; one request at a time (production's turnstile,
    ``Qwen38ChatHTTPServer.await_turn`` in tools/qwen38_chat_server.py)."""

    def __init__(self, config: AdapterConfig, backend: Backend, *, clock: Callable[[], float] = time.monotonic):
        self.config, self.backend, self.clock = config, backend, clock
        block_rule = config.block_boundary_takeover and not config.ring_in_dram
        self.tracker = pos.PositionTracker(config.allocated_context, block_boundary_takeover=block_rule)
        self.life = lc.RequestLifecycle(self.tracker)
        self.watchdog = lc.StepWatchdog(factor=config.watchdog_factor, floor_seconds=config.watchdog_floor_seconds,
                                        ceiling_seconds=config.stall_seconds)
        self.handoffs: list[HandoffReport] = []

    # ------------------------------------------------------------------ start-up
    def prepare(self) -> None:
        """Install the hooks and compile the persistent programs before the chain's warm pass (SERVING.md 2.2). On the
        chips this is ``ChipBackend.install``; a failure here fails the start, as a failed warm pass does today."""

        self.life.preparing()
        try:
            self.backend.install(self.config)
        except ChipRequired:
            raise
        except BaseException as error:  # noqa: BLE001
            self.life.fail(lc.FailureKind.DEVICE_ERROR, f"prepare: {type(error).__name__}: {error}")
            raise
        self.backend.reset_state()
        self.tracker.reset(0)
        self.life.ready()

    # ------------------------------------------------------------------ one request
    def begin(self, prompt_tokens: int, *, reused: int = 0) -> lc.Phase:
        if reused == 0 and self.tracker.position != 0:
            self.backend.reset_state()
            self.backend.set_device_position(0)
        return self.life.begin(prompt_tokens, reused=reused)

    def prefill(self, token_ids: list[int]) -> int:
        """All prompt tokens but the last (the caller passes exactly those). -> the position reached."""

        if self.life.phase is not lc.Phase.PREFILLING:
            raise lc.LifecycleError(f"prefill in phase {self.life.phase.value}")
        if self.config.prefill == "persistent":
            self.life.persistent_prefill_start()
            for token in token_ids:
                self._persistent_step(token)
            self.life.prefilled(self.tracker.position, by="persistent")
        else:
            if self.tracker.persistent_from is not None:
                # a turn that extends what the persistent path decoded: production's body reads kv_staging and the ring
                self._convert_to_production(self.tracker.position)
                self.tracker.hand_back()
            start = self.tracker.position
            for offset, token in enumerate(token_ids):
                self.backend.production_step(pos.step_args(start + offset), token)
            end = start + len(token_ids)
            self.life.prefilled(end, by="production")
            self.handover()
        return self.tracker.position

    def handover(self) -> HandoffReport:
        """Production's state at ``P`` into the persistent layout (SERVING.md section 3)."""

        p = self.tracker.position
        started = self.clock()
        actions = tuple(sm.handoff_plan(p, "to_persistent", ring_in_dram=self.config.ring_in_dram))
        if self.tracker.block_boundary_takeover and p % pos.COMPRESS_RATIO:
            # refused before anything is written: the state stays production's (recover() returns to READY)
            error = pos.PositionError(f"the launch takes over only at a block boundary; P = {p} needs "
                                      f"{self.tracker.steps_to_block_boundary()} production steps first")
            self.life.fail(lc.FailureKind.HOST_BEFORE_ENQUEUE, f"handover at {p}: {error}")
            raise error
        try:
            if not self.config.ring_in_dram and p % pos.COMPRESS_RATIO:
                for layer in self._qsa_layers():
                    keys = sm.open_block_keys_from_generic_ring(self.backend.read_generic_ring(layer), p)
                    self.backend.write_hub_ring(layer, sm.hub_ring_image(keys, p))
        except BaseException as error:  # noqa: BLE001
            self.life.fail(lc.FailureKind.DEVICE_ERROR, f"handover at {p}: {type(error).__name__}: {error}")
            raise
        self.life.handed_over()
        report = HandoffReport(p, "to_persistent", actions, sum(a.bytes_per_chip for a in actions), self.clock() - started)
        self.handoffs.append(report)
        return report

    def step(self, token: int) -> pos.StepArgs:
        """One decode step through the persistent path at the tracked position."""

        if self.life.phase is not lc.Phase.DECODING:
            raise lc.LifecycleError(f"step in phase {self.life.phase.value}")
        return self._persistent_step(token)

    def _persistent_step(self, token: int) -> pos.StepArgs:
        args = self.tracker.args()
        now = self.clock()
        deadline = self.watchdog.arm(now, self.config.expected_step_seconds, f"persistent step at position {args.position}")
        try:
            self.backend.launch_step(args, token)
            finished = self.backend.wait_step(deadline - now)
        except BaseException as error:  # noqa: BLE001
            self.watchdog.disarm()
            self.life.fail(lc.FailureKind.DEVICE_ERROR, f"step at {args.position}: {type(error).__name__}: {error}")
            raise
        if not finished:
            reason = self.watchdog.overdue(self.clock()) or f"persistent step at position {args.position} not done by its deadline"
            self.watchdog.disarm()
            decision = self.life.fail(lc.FailureKind.HANG, reason)
            raise StepHang(decision)
        self.watchdog.done(self.clock())
        self.life.stepped()
        return args

    def hand_back(self) -> HandoffReport:
        """The persistent layout back into production's at ``P``, so production's body can decode (a fallback, an MTP
        pass): the K|V staging tile rebuilt from the cache, the raw-key ring from the hub's tile."""

        p = self.tracker.position
        started = self.clock()
        actions = tuple(sm.handoff_plan(p, "to_production", ring_in_dram=self.config.ring_in_dram))
        if self.life.phase is not lc.Phase.DECODING:
            raise lc.LifecycleError(f"hand back in phase {self.life.phase.value}")
        try:
            self._convert_to_production(p)
        except BaseException as error:  # noqa: BLE001
            self.life.fail(lc.FailureKind.DEVICE_ERROR, f"hand back at {p}: {type(error).__name__}: {error}")
            raise
        self.life.hand_back()
        report = HandoffReport(p, "to_production", actions, sum(x.bytes_per_chip for x in actions), self.clock() - started)
        self.handoffs.append(report)
        return report

    def _qsa_layers(self) -> tuple[int, ...]:
        return tuple(getattr(self.backend, "qsa_layers", pos.QSA_LAYERS))

    def _convert_to_production(self, p: int) -> None:
        a = pos.step_args(p, allocated_context=self.config.allocated_context)
        for layer in self._qsa_layers():
            if a.kv_staging_row:
                rows = self.backend.read_cache_rows(layer, a.kv_block_start, a.kv_block_start + pos.CACHE_WRITE_ROWS)
                self.backend.write_staging(layer, sm.staging_from_block(rows, p))
            if not self.config.ring_in_dram:
                keys = sm.open_keys_from_hub_ring(self.backend.read_hub_ring(layer), p)
                self.backend.write_generic_ring(layer, sm.generic_ring_from_open_keys(keys, p))

    def production_steps(self, tokens: list[int]) -> None:
        """Production's 1-row body after a hand back (the backend's model of it)."""

        if self.life.phase is not lc.Phase.HANDING_BACK:
            raise lc.LifecycleError(f"production steps in phase {self.life.phase.value}")
        for token in tokens:
            self.backend.production_step(self.tracker.args(), token)
            self.tracker.position += 1

    def finish(self, reason: str) -> None:
        self.tracker.check_device(self.backend.device_position())
        self.life.finished(reason)

    # ------------------------------------------------------------------ failures
    def recover(self) -> None:
        """READY again after a failure that left the state intact; raises LifecycleError when the decision was to exit."""

        self.life.recover()

    def health(self) -> tuple[int, dict]:
        return self.life.health()


class StepHang(RuntimeError):
    def __init__(self, decision: lc.Decision):
        super().__init__(decision.reason)
        self.decision = decision


# ---------------------------------------------------------------------------------------------------- the CPU model
def synthetic_row(layer: int, position: int, width: int, *, bf16: bool = True) -> np.ndarray:
    """A deterministic stand-in for a layer's per-token output at ``position`` (independent of the path)."""

    rng = np.random.default_rng((layer + 1) * 1_000_003 + position)
    x = rng.standard_normal(width).astype(np.float32)
    return sm.bf16_round(x) if bf16 else x


class SimulatedBackend:
    """The per-layer state of both paths in numpy. A step writes the same synthetic rows on both paths, each with its own
    write rule (state_map), so a test can compare the caches a mixed run leaves with an all-production run's.

    ``exact_keys``: the synthetic raw keys are bf16 values, so production's bf16 ring and the hub's fp32 ring hold the
    same numbers; False shows the rounding difference (SERVING.md 3.4). ``hang_at``: a position whose step never
    finishes.
    """

    GDN_WIDTH = 8  # a few conv values stand in for the 2,560 a slot

    def __init__(self, allocated_context: int, *, exact_keys: bool = True, hang_at: int | None = None,
                 layers: tuple[int, ...] = pos.QSA_LAYERS[:2], gdn_layers: tuple[int, ...] = pos.GDN_LAYERS[:2]):
        self.allocated, self.exact_keys, self.hang_at = allocated_context, exact_keys, hang_at
        self.qsa_layers, self.gdn_layers = tuple(layers), tuple(gdn_layers)
        self.installed, self.ring_in_dram = False, False
        self.calls: list[str] = []
        self.reset_state()

    # state
    def reset_state(self) -> None:
        a, blocks = self.allocated, self.allocated // pos.COMPRESS_RATIO + pos.BLOCKS_PER_TILE_ROW
        self.cache = {q: np.zeros((a, sm.KV_ROW_VALUES), np.float32) for q in self.qsa_layers}
        self.staging = {q: np.zeros((pos.CACHE_WRITE_ROWS, sm.KV_ROW_VALUES), np.float32) for q in self.qsa_layers}
        self.ring = {q: np.zeros((pos.CACHE_WRITE_ROWS, sm.INDEX_HEAD_DIM), np.float32) for q in self.qsa_layers}
        self.hub = {q: np.zeros(sm.RING_TILE_WORDS, np.float32) for q in self.qsa_layers}
        self.keys = {q: np.zeros((blocks, sm.INDEX_HEAD_DIM), np.float32) for q in self.qsa_layers}
        self.conv = {g: np.zeros((pos.CONV_KERNEL_SIZE, self.GDN_WIDTH), np.float32) for g in self.gdn_layers}
        self.conv_inputs = {g: [] for g in self.gdn_layers}  # what the FIR read, oldest first, per step
        self.position = 0
        self._pending: pos.StepArgs | None = None

    def install(self, config: AdapterConfig) -> None:
        self.installed, self.ring_in_dram = True, config.ring_in_dram
        self.calls.append("install")

    def _raw_key(self, layer: int, p: int) -> np.ndarray:
        return synthetic_row(layer + 100, p, sm.INDEX_HEAD_DIM, bf16=self.exact_keys)

    def _gdn(self, args: pos.StepArgs) -> None:
        for g in self.gdn_layers:
            older, newest = sm.gdn_launch_slots(sm.conv_phase_at(args.position))
            self.conv_inputs[g].append(np.stack([self.conv[g][s] for s in older]))
            self.conv[g][newest] = synthetic_row(g, args.position, self.GDN_WIDTH)

    # the two step rules
    def launch_step(self, args: pos.StepArgs, token: int) -> None:
        if args.position != self.position:
            raise RuntimeError(f"launch at {args.position}, device at {self.position}")
        self.calls.append(f"launch {args.position}")
        self._pending = args
        if self.hang_at == args.position:
            return
        for q in self.qsa_layers:
            sm.persistent_kv_write(self.cache[q], synthetic_row(q, args.position, sm.KV_ROW_VALUES), args.position)
            image, key = self.hub[q], self._raw_key(q, args.position)
            if self.ring_in_dram:  # the proposal: the launch reads and writes production's raw_key_ring
                sm.generic_ring_write(self.ring[q], key, args.position)
                if args.completing:
                    self.keys[q][args.block_index] = sm.generic_block_mean(self.ring[q])
                continue
            for n in range(4, 8):
                main, pair = pos.ring_places(n, args.position)
                t = n - 4
                image[main // 4 : main // 4 + 32] = key[t * 32 : t * 32 + 32]
                if pair:
                    image[pair // 4 : pair // 4 + 32] = key[t * 32 : t * 32 + 32]
            if args.completing:
                self.keys[q][args.block_index] = sm.hub_block_mean(image)
        self._gdn(args)
        self.position += 1

    def wait_step(self, timeout_seconds: float) -> bool:
        args, self._pending = self._pending, None
        return not (args is not None and self.hang_at == args.position)

    def production_step(self, args: pos.StepArgs, token: int) -> None:
        if args.position != self.position:
            raise RuntimeError(f"production step at {args.position}, device at {self.position}")
        self.calls.append(f"production {args.position}")
        for q in self.qsa_layers:
            sm.generic_kv_write(self.cache[q], self.staging[q], synthetic_row(q, args.position, sm.KV_ROW_VALUES), args.position)
            sm.generic_ring_write(self.ring[q], self._raw_key(q, args.position), args.position)
            self.keys[q][args.block_index] = sm.generic_block_mean(self.ring[q])  # garbage until the block completes
        self._gdn(args)
        self.position += 1

    def device_position(self) -> int:
        return self.position

    def set_device_position(self, position: int) -> None:
        self.position = position

    # the handoff's reads and writes
    def read_generic_ring(self, layer: int) -> np.ndarray:
        return self.ring[layer].copy()

    def write_generic_ring(self, layer: int, ring: np.ndarray) -> None:
        self.ring[layer][...] = ring

    def read_hub_ring(self, layer: int) -> np.ndarray:
        return self.hub[layer].copy()

    def write_hub_ring(self, layer: int, image: np.ndarray) -> None:
        self.hub[layer][...] = image

    def read_cache_rows(self, layer: int, start: int, stop: int) -> np.ndarray:
        return self.cache[layer][start:stop].copy()

    def write_staging(self, layer: int, staging: np.ndarray) -> None:
        self.staging[layer][...] = staging


# ---------------------------------------------------------------------------------------------------- the chips
class ChipBackend:
    """The real server's calls. Not run: each method raises ChipRequired and says what it would do."""

    def __init__(self, chain=None):
        self.chain = chain

    def install(self, config: AdapterConfig) -> None:
        """``Qwen38TracedChain.open``'s install hook, as ``server_mode.PersistentDecodeMode.install_hook`` makes it:
        after ``build_target`` and ``allocate_generic_state``, before the prepared inputs and the warm pass.

        1. ``install.install(model, state, body="generic", qsa_position="device")``: ``OneShot(..., defer=True)``
           first, so its L1 (the hub region on every core) is taken before today's remaining programs are sized; the
           hooks; the probe step with the launches left out; then ``load()`` and the fused launches.
        2. The hooks: ``OneShot.install`` on ``_route_through_gr_and_moe`` (shared by both bodies), ``install_read`` on
           ``attention_gr.read``, ``install_project`` / ``install_out`` on the GDN modules, ``GdnRoute.install`` on
           ``gdn._step``, and ``install.install_generic_qsa`` on the instance attribute ``forward_decode_generic``, with
           the position read from the device (SERVING.md section 6).
        3. The launches' weights are the quarter-expert layout instead of today's resident experts: the target is built
           without them (SERVING.md section 2).

        A mixed server would also need production's own traces, which need the resident experts (SERVING.md section 4).
        """

        raise ChipRequired("install: needs the chips and a target built without today's resident experts")

    def launch_step(self, args: pos.StepArgs, token: int) -> None:
        """Stage 2 (untraced): ``model.forward_decode_generic_head`` then ``_tail`` with the hooks in place (each persistent
        launch a ``ttnn.generic_op`` with this position's runtime arguments: a program-cache hit, since generic_op hashes
        the argument count, not the values, ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:
        53-68). Stage 3: ``chain.execute_head(residue)`` / ``execute_tail(residue)`` (``Qwen38TracedChain``) with traces
        captured over position-generic launches."""

        raise ChipRequired("launch_step")

    def wait_step(self, timeout_seconds: float) -> bool:
        """``ttnn.event_synchronize`` on the event recorded after TAIL, in a thread joined with ``timeout_seconds``
        (production's loop waits the same way in ``Qwen38ChatSession._generate``, but without a timeout)."""

        raise ChipRequired("wait_step")

    def production_step(self, args: pos.StepArgs, token: int) -> None:
        """``chain.execute_head`` / ``execute_tail`` of production's own traces, which a hybrid chain does not capture: a
        hand back needs a second set of traces (SERVING.md 3.6)."""

        raise ChipRequired("production_step")

    def device_position(self) -> int:
        """``chain.position()`` (``Qwen38TracedChain.position``)."""

        raise ChipRequired("device_position")

    def set_device_position(self, position: int) -> None:
        """``model.set_generic_position(state, position)`` (ttnn/model.py:2350)."""

        raise ChipRequired("set_device_position")

    def read_generic_ring(self, layer: int) -> np.ndarray:
        """``ttnn.to_torch`` of ``state.layers[layer].attention.raw_key_ring`` (one chip's copy: it is replicated)."""

        raise ChipRequired("read_generic_ring")

    def write_generic_ring(self, layer: int, ring: np.ndarray) -> None:
        """``ttnn.copy_host_to_device_tensor`` into ``raw_key_ring`` (allowed under the loop guard,
        tools/resident_decode.py:53)."""

        raise ChipRequired("write_generic_ring")

    def read_hub_ring(self, layer: int) -> np.ndarray:
        """``QsaStep.peek(device, QH["RING"] + q * 4096, 4096, float32)`` on each chip (a host read of the hub's L1 at
        (5,8)); the four chips' tiles must agree."""

        raise ChipRequired("read_hub_ring")

    def write_hub_ring(self, layer: int, image: np.ndarray) -> None:
        """``qattn.write(device, geo.ctrl_noc, base + QH["RING"] + q * 4096, image.tobytes())`` on each chip: a host write
        around the command queue, so the queue must be idle first (a synchronize, which the loop guard forbids,
        tools/resident_decode.py:40-53). With ring_in_dram this method is never called."""

        raise ChipRequired("write_hub_ring")

    def read_cache_rows(self, layer: int, start: int, stop: int) -> np.ndarray:
        """On the device instead: ``ttnn.slice`` of ``packed_kv_cache`` rows start..stop, ``to_layout(TILE)``, copy into
        ``kv_staging``; a fixed shape, so its programs compile once in the warm pass."""

        raise ChipRequired("read_cache_rows")

    def write_staging(self, layer: int, staging: np.ndarray) -> None:
        raise ChipRequired("write_staging")

    def reset_state(self) -> None:
        """``chain.reset_and_seed(token)`` (``Qwen38TracedChain.reset_and_seed``) and ``QsaStep.reset()`` for the hub
        regions (qstep.py:225-251)."""

        raise ChipRequired("reset_state")
