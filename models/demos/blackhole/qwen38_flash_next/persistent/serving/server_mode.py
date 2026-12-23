# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The chat server's persistent mode (``tools/qwen38_chat_server.py --persistent-decode``).

One ``PersistentDecodeMode`` object carries everything the server and the chain need to know about the mode, so that
production's code asks one object instead of testing flags in many places:

- the chain is opened on a target built without the resident expert pairs (``EXPERT_RESIDENCY``);
- ``install_hook`` is the chain's install hook: it builds the launches of ``install.install`` on the generic body and
  installs them before the warm pass, so the eight decode traces record them. Before the weights load it runs one
  step of the generic body with the launches left out (``probe``), which shows in about a minute whether today's
  remaining programs fit in L1 beside the launches;
- ``ple_host_row`` is the host tensor a token's PLE row is written as (the installed PLE upload decides its form);
- ``restorable`` says where a prompt-end snapshot may be restored;
- ``apply_mode_limits`` refuses or turns off what the mode cannot serve (SERVING.md section 5): MTP, unsupported slabs, the
  exact snapshot cache, lanes and vision; it reports the chunked prefill on the launches' banks when it is asked for;
- ``start_watchdog`` puts the step watchdog of ``lifecycle`` around the chain's device calls, and ``health`` is what
  ``/health`` adds in the mode (SERVING.md section 7).

The server imports this module only when the flag is given. Nothing here imports ttnn when the module is imported.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
from typing import Any, Callable

from . import install as install_module
from . import lifecycle
from . import position as position_module

# The builder's expert residency of a persistent chain: the launches stream their own quarter-expert layout, which does
# not fit in DRAM beside today's resident pairs (SERVING.md section 3.5).
EXPERT_RESIDENCY = "streamed"
# The one prefill a persistent chain has: every prompt token through the decode step (production's teacher-forced mode).
PREFILL_MODE = "teacher_forced"
# The step watchdog's unit.  A request's device loop waits for the device after every decode step and, in the forced
# prefill, after every 16 steps (tools/qwen38_chat_session.py PREFILL_EVENT_INTERVAL): the longest healthy unit is 16
# steps.  A step is 10.2 ms in serving/adapter.py's configuration (the README measures 6.6 to 7.3 ms on the harness);
# with lifecycle.StepWatchdog's factor of 50 the deadline is 8.2 s, against the stall watchdog's 300 s.
WATCHED_STEPS = 16
EXPECTED_STEP_SECONDS = 0.0102
VISION_OFF = (
    "this --persistent-decode server is configured for text only. To enable images set QWEN38_PERSISTENT_VISION=1 "
    "with --prefill-mode chunked and restart the server"
)


class ModeLimitError(ValueError):
    """The command line asks for something the persistent mode cannot serve."""


def apply_mode_limits(args: Any) -> list[str]:
    """Hold a parsed server command line (``tools/qwen38_chat_server.py``'s namespace) to what the persistent mode
    serves. -> one line for each thing it turned off, for the log.

    What the operator asked for by name is refused, all at once, with the reason for each (``ModeLimitError``): a start
    that silently dropped ``--mtp`` would be measured as if it had it. What is merely the server's default is turned
    off and reported unless requested, including the vision tower. The prefill is the launcher's choice: in the mode every prompt token
    goes through the decode step, unless ``--prefill-mode chunked`` runs the chunk bodies with the routed experts on the
    launches' banks (``serving/prefill.py``), which is reported.

    Every limit has the same root: the launches stream the quarter-expert layout, so the process holds no resident
    experts, and today's MoE, which the MTP layer, the lane chain and the verify rows run, has nothing
    to read. Opt-in one-call slabs use the persistent quarter-expert banks instead."""

    refused = []
    if getattr(args, "mtp", None) is not None:
        refused.append("--mtp: the launches decode one row a step, and the MTP layer and its verify rows run today's MoE "
                       "on the resident experts")
    slab = getattr(args, "prefill_slab", None)
    if slab is not None or getattr(args, "prefill_tail_slabs", ()):
        if (os.getenv("QWEN38_PERSISTENT_SLAB") != "1" or slab not in (512, 1024, 2048)
                or any(n not in (512, 1024) or n >= slab for n in getattr(args, "prefill_tail_slabs", ()))
                or getattr(args, "prefill_mode", None) != "chunked"
                or os.getenv("QWEN38_MOE_SLAB_ONE_CALL", "1") != "1"):
            refused.append("--prefill-slab / --prefill-tail-slabs: requires a supported persistent one-call slab")
    if getattr(args, "snapshot_cache_gb", 0) or getattr(args, "snapshot_cache_reserve_gb", 0):
        refused.append("--snapshot-cache-gb / --snapshot-cache-reserve-gb: its snapshots sit on the slab boundaries of the "
                       "chunked prefill, and they do not hold the QSA launch's open-block keys")
    lanes = [flag for flag, name in (("--lanes", "lanes"), ("--lanes-prefix-reuse", "lanes_prefix_reuse"),
                                     ("--lanes-conversations", "lanes_conversations"), ("--serve-device-socket", "serve_device_socket"))
             if getattr(args, name, None)]
    if lanes:
        refused.append(f"{' / '.join(lanes)}: the lanes are the MTP lane chain, and the device daemon serves the lanes")
    if getattr(args, "bf4_corpus", None) is not None:
        refused.append("--bf4-corpus: a CPU-staged corpus is bound for the resident builds, and this build reads the "
                       "production BF4 cache")
    if refused:
        raise ModeLimitError("--persistent-decode does not combine with: " + "; ".join(refused))
    notes = []
    if getattr(args, "prefill_mode", PREFILL_MODE) == "chunked":
        notes.append("the chunked prefill runs the chunk bodies with the routed experts on the launches' quarter-expert banks "
                     "(expert_rows, persistent/serving/prefill.py); its chunked part ends on a QSA block boundary")
    if getattr(args, "persistent_vision", False):
        if args.prefill_mode != "chunked":
            raise ModeLimitError("persistent vision requires --prefill-mode chunked")
        notes.append("vision requires resident tower admission and shifted QSA rotary rows")
    else:
        notes.append("vision is off: " + VISION_OFF)
    return notes


@dataclasses.dataclass
class PersistentDecodeMode:
    """The mode of one server process. ``preset``: the options of ``install.PRESETS``. ``qsa_position``: where the QSA
    launch takes its position; the server replays traces, and only ``"device"`` gives a trace that is right at every
    position of its residue class."""

    preset: str = "best"
    qsa_position: str = "device"
    log: Callable[[str], None] | None = None
    # one step of the generic body with the launches left out, before the weights load (the harness's probe)
    probe: bool = True
    installed: Any = None  # install.Installed once the chain's install hook has run
    # the chunked prefill (--prefill-mode chunked): its routed experts on the launches' banks (serving/prefill.py)
    chunked: bool = False
    vision: bool = False
    prefill: Any = None  # prefill.Prefill once installed
    watch: Any = None  # lifecycle.DeviceWaitWatch once the watchdog is started
    monitor: Any = None  # lifecycle.HangMonitor

    def __post_init__(self) -> None:
        install_module.preset_options(self.preset)
        if self.qsa_position not in install_module.QSA_POSITIONS:
            raise install_module.OptionError(
                f"qsa_position must be one of {install_module.QSA_POSITIONS}, got {self.qsa_position!r}")

    def install_hook(self, builder: Any, built_target: Any, state: Any) -> None:
        """``Qwen38TracedChain.open``'s install hook: the launches on the built model's generic body, bound to the
        generic state ``state`` (its position scalar is what the QSA launch reads)."""

        if self.installed is not None:
            raise RuntimeError("the persistent launches are already installed on this process's model")
        residency = builder.identity.expert_residency
        if residency != EXPERT_RESIDENCY:
            raise RuntimeError(f"the persistent decode needs a target built with {EXPERT_RESIDENCY} experts, got {residency}")
        require_launch_checkpoint(builder)
        model = built_target.model
        reserve = {}
        if self.chunked:  # the hubs L1 region below the launches other L1 tensors: the prefill frees it alone
            from . import prefill as prefill_module

            prefill_module.prepare(builder)
            reserve = {"hub_reserve": prefill_module.HUB_RESERVE, "hub_spare": prefill_module.HUB_SPARE}
        self.installed = install_module.install(
            model, state, preset=self.preset, qsa_position=self.qsa_position, body="generic", mesh=builder.mesh_device,
            probe=(lambda: probe_generic_step(model, state)) if self.probe else None, log=self.log, **reserve)
        if self.vision:
            # The generic position owns this replicated DRAM scalar for the life of the traces.
            # The prefill handoff and state restore update its contents, including a reset to zero.
            shift = state.position.shift
            if shift is None or not self.chunked or self.installed.layer_route is None:
                raise RuntimeError("vision requires the position shift, chunked prefill and the unified launch")
            union = self.installed.layer_route.union
            union.qsa_defines = [*union.qsa_defines, ("PD_ROPE_SHIFT", str(shift.buffer_address()))]
        if self.chunked:  # before the chain allocates its chunk states and captures the chunk trace
            self.prefill = prefill_module.install(self.installed, model, builder.mesh_device, log=self.log)

    @contextlib.contextmanager
    def vision_workspace(self):
        """Borrow the chunk workspace and preserve any open QSA key block across tower use."""
        if not self.vision or self.prefill is None or self.prefill.room is None:
            raise RuntimeError("persistent vision needs the installed chunk workspace")
        from ..draft_room import TtnnRoomOps
        import ttnn

        room = self.prefill.room
        ops = TtnnRoomOps(room.one, room.step, room.mesh)
        ttnn.synchronize_device(room.mesh)
        rings = ops.read_rings()
        try:
            with room.freed():
                yield
        finally:
            ops.write_rings(rings)

    @staticmethod
    def forced_tail(committed: int, count: int) -> int:
        """Of ``count`` prompt tokens the chunk driver would prefill from ``committed``, how many the decode step takes
        instead, so that the chunked part ends on a QSA block boundary (serving/prefill.py)."""

        from . import prefill as prefill_module

        return prefill_module.forced_tail(committed, count)

    def ple_host_row(self, mesh: Any, row_mapper: Any, payload: bytearray):
        """One token's PLE row as the host tensor the chain's prepared row takes. -> (the host tensor, its torch row).
        With the full-row upload installed the prepared row is the replicated tile; otherwise it is production's."""

        if self.installed is not None and self.installed.full_row is not None:
            return install_module.full_ple_host_row(mesh, payload)
        from models.demos.blackhole.qwen38_flash_next.tools import resident_decode

        return resident_decode.ple_host_row(row_mapper, payload)

    @staticmethod
    def restorable(position: int) -> bool:
        """Whether production's prompt-end snapshot may be restored at ``position`` on this chain.

        The snapshot copies production's recurrent buffers. The QSA launch keeps the open block's raw index keys in its
        hub's L1, which the snapshot does not hold, so after a restore inside a block the block's key would be averaged
        from keys of whatever was decoded last. At a block boundary no key is open: the four slots are all written
        before the block's key is taken, as after a reset. (The harness's takeover from a prefilled context is the same
        rule: a multiple of four.)"""

        return position % position_module.COMPRESS_RATIO == 0

    def start_watchdog(self, chain: Any, on_hang: Callable[[Any], None], *, stall_seconds: float | None,
                       where: Callable[[], str] | None = None) -> dict:
        """The step watchdog around ``chain``'s device calls, and its monitor thread. -> its status, for the log.

        ``on_hang(decision)`` is called once, on the monitor's thread, with ``lifecycle.decide``'s decision for a hang
        when a device call has not come back by its deadline: fail the request, mark the server unhealthy, close the
        mesh with a bound and exit non-zero, so the supervisor's board reset is a recorded one. ``stall_seconds`` (the
        server's --stall-seconds) is the deadline's ceiling."""

        if self.watch is not None:
            raise RuntimeError("the step watchdog is already started")
        watchdog = lifecycle.StepWatchdog(ceiling_seconds=lifecycle.StepWatchdog.ceiling_seconds if stall_seconds is None else stall_seconds)
        self.watch = lifecycle.DeviceWaitWatch(watchdog, WATCHED_STEPS * EXPECTED_STEP_SECONDS)
        wrapped = lifecycle.watch_chain(chain, self.watch, where=where)
        self.monitor = lifecycle.HangMonitor(self.watch, on_hang).start()
        return {**self.watch.status(), "watched_calls": wrapped}

    def stop_watchdog(self) -> None:
        if self.monitor is not None:
            self.monitor.stop()

    def health(self) -> dict:
        """What ``/health`` adds in the mode: what is installed and the watchdog's counters."""

        return {**self.summary(), "watchdog": None if self.watch is None else self.watch.status()}

    def summary(self) -> dict:
        """For the server's READY record, its report and ``/health``."""

        return {
            "preset": self.preset,
            "vision": self.vision,
            "qsa_position": self.qsa_position,
            "expert_residency": EXPERT_RESIDENCY,
            "probe": self.probe,
            "installed": None if self.installed is None else self.installed.summary(),
        }


def require_launch_checkpoint(builder: Any) -> None:
    """The launches read their weights from ``persistent.bench.CHECKPOINT``; the model was built from the server's
    ``--checkpoint``. They must be one directory, or the launches would decode another model's weights."""

    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.persistent import bench

    launches, model = Path(bench.CHECKPOINT).resolve(), Path(builder.checkpoint.root).resolve()
    if launches != model:
        raise RuntimeError(f"the persistent launches read their weights from {launches}, the model was built from {model}")


def probe_generic_step(model: Any, state: Any) -> None:
    """One step of production's generic body on ``state``, with whatever hooks are installed, then the state reset.

    ``install.install`` calls it with the launches left out and today's QSA attention in place: every program that
    stays today's (the embedding, the PLE, the reads and projections of layers 0 and 1, the GDN step, the final mixer)
    is then built beside the launches' L1 tensors, which are allocated at the same address on every core. A program that
    does not fit fails here, about a minute after the build, instead of after the launches' weights have loaded. The LM
    head is left out, as in the harness's probe. The step's inputs are its own and are released; the state is reset in
    place, so the chain meets it as it was allocated."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import SEED_TOKEN_ID

    token_row = model.model_io.embedding.upload_token_row(SEED_TOKEN_ID)
    prepared = None
    try:
        prepared = model.prepare_generic_decode_inputs(SEED_TOKEN_ID, state, device_token=token_row)
        output = model.forward_decode_generic(prepared, state, return_logits=False)
        output.release_tensors()
    finally:
        if prepared is not None and prepared.active:
            prepared.release()
        ttnn.deallocate(token_row)
    model.reset_generic_state_inplace(state)
