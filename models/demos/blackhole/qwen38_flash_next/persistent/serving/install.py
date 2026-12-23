# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Build the persistent launches and install them on a built model.

``install`` is the one place that wires the persistent decode onto today's model: the route launch of every layer
(``oneshot.OneShot``), the QSA launch (``qstep.QsaStep``), the two fused launches (``attention_route``, ``gdn_route``),
the one program every layer's launch shares (``layer_route``), the lead launches, the helper cores, the PLE options and
the LM head. The harness (``persistent/full.py``) and the chat server's persistent mode both call it, so the server
decodes with exactly the objects the harness validated.

``Options`` holds every switch of the wiring; a field is ``full.py``'s flag of the same name with the same default.
``PRESETS["best"]`` is the validated build of ``persistent/README.md`` ("Running it").

Two things differ between the callers, and both are arguments:

- **The decode body.** The harness runs today's eager body, where a QSA layer's attention is ``forward_decode``; the
  server runs production's position-generic body (``body="generic"``, ``ttnn/model.py`` ``forward_decode_generic_head``
  and ``_tail``). There a QSA layer's attention is ``forward_decode_generic`` (``install_generic_qsa``), the TAIL's
  position derivation and RoPE lookup are not needed once every QSA layer is a launch (``bind_tail_inputs``), and
  layer 0's output crosses from the HEAD trace to the TAIL trace as a copy of the launches' residual tensor
  (``require_head_handoff``).
- **The QSA launch's position.** ``qsa_position="args"`` gives the launch its position as runtime arguments, rebuilt by
  the host for every token; a captured trace then holds one position. ``qsa_position="device"`` makes the launch read
  the position from the device (``QsaStep.position_source = "device"``, ``QsaStep.position_tensor`` = the generic
  state's position scalar), so a trace replays at every position of its residue class. The server needs the second.

Nothing here imports ttnn when the module is imported; every function that needs it imports it when called.
"""

from __future__ import annotations

import dataclasses
import time
import types
from typing import Any, Callable

QSA_POSITIONS = ("args", "device")
BODIES = ("eager", "generic")


class OptionError(ValueError):
    """A combination of options the wiring refuses, or one the model cannot take."""


@dataclasses.dataclass(frozen=True)
class Options:
    """Every switch of the persistent wiring. Each field but ``launches`` is ``full.py``'s flag of the same name
    (``fuse_gdn_split`` is ``--fuse-gdn-split``) with that flag's default; ``full.py --help`` describes them."""

    # the route launch in every layer and everything built on it (full.py --path hybrid); False leaves today's layers and
    # applies only the options that do not need a launch (the PLE row, the PLE gate, the LM head, the GDN head's early start)
    launches: bool = True
    tail: bool = False
    proj: bool = False
    outproj: bool = False
    f_depth: int = 1
    fixed: str = "bf16"
    expert_fidelity: str = "HiFi4"
    qsa: bool = False
    qsa_check: bool = False
    qsa_three_rects: bool = False
    qsa_tight_rects: bool = False
    qsa_tail_proj: bool = False
    qsa_pack: bool = False
    qsa_relay: bool = False
    ple_pair: bool = False
    ple_hoist: bool = False
    ple_fold_stats: bool = False
    ple_fold_norms: bool = False
    fuse: bool = False
    fuse_hold: bool = False
    fuse_gdn: bool = False
    lm_head: str = "today"
    lm_head_blocks: str = "today"
    ple_proj: bool = False
    ple_full_row: bool = False
    fuse_gdn_row_sfpu: int = 0
    fuse_gdn_split: int = 1
    fuse_gdn_row_ops: bool = False
    fuse_gdn_packed: bool = False
    fuse_gdn_packed_taps: bool = False
    fuse_gdn_gates_first: bool = False
    fuse_gdn_rec_merged: bool = False
    fuse_gdn_norms_rne: bool = False
    fuse_gdn_norms_trunc: bool = False
    fuse_gdn_early: str = ""
    fuse_gdn_norms_half: bool = False
    fuse_gdn_norms_paired: bool = False
    fuse_gdn_fast_reads: bool = False
    fuse_gdn_out_hub: bool = False
    skip_rout: bool = False
    one_program: bool = False
    lead_tail: bool = False
    split_links: bool = False
    ple_gate_rows: bool = False
    helpers: int = 0
    fuse_gdn_uniform: bool = False
    hub_blocks: bool = False
    fuse_gdn_pairs: bool = False
    fuse_gdn_hold: str = ""
    one_rect: bool = False
    # one-row switches of the one program's hubs (wt/one81; each a define on both hubs, bit-equal by construction)
    state_trid: bool = False
    share_conv: bool = False
    qk_first: bool = False
    head_ready: bool = False
    release_reads: bool = False
    qsa_prefetch_out: bool = False
    qsa_local_list: bool = False
    pack_gdn: bool = False
    pack_tail: bool = False
    early_gu: bool = False
    hub_tail_early: bool = False
    hub_no_keep: bool = False
    qsa_out_relay: bool = False
    edge_stamps: bool = False
    chain_log: int = 0

    @classmethod
    def from_args(cls, a: Any, *, launches: bool = True) -> "Options":
        """The options of a parsed ``full.py`` command line (an ``argparse.Namespace`` with ``full.py``'s names)."""

        names = [f.name for f in dataclasses.fields(cls) if f.name != "launches"]
        return cls(launches=launches, **{name: getattr(a, name) for name in names})


# persistent/README.md, "Running it": the options of the validated build.  --qsa-check, which the
# README's command also passes, is the harness's check of every launch against float64: it reads the device after every
# launch, which a served request may not do, so it is not part of the preset.
PRESETS: dict[str, Options] = {
    "best": Options(
        tail=True, proj=True, outproj=True, fixed="bf8", qsa=True, fuse=True, fuse_gdn=True, fuse_gdn_hold="reads",
        fuse_gdn_split=2, fuse_gdn_row_sfpu=2, fuse_gdn_packed=True, fuse_gdn_packed_taps=True, fuse_gdn_gates_first=True,
        hub_blocks=True, fuse_gdn_row_ops=True, fuse_gdn_out_hub=True, expert_fidelity="HiFi3", fuse_gdn_fast_reads=True,
        fuse_gdn_rec_merged=True, one_program=True, skip_rout=True, fuse_gdn_norms_paired=True, ple_full_row=True,
        ple_proj=True, lm_head="logits", helpers=40, split_links=True, ple_gate_rows=True, fuse_gdn_norms_half=True,
        fuse_gdn_early="gate_rows,gates_early,state_late,norm_own", lead_tail=True),
}


# Opt in independently of the original README preset. The single-row schedule
# keeps full logits and the same BF8 fixed weights and 40 helper cores.
PRESETS["qb2-low-latency"] = dataclasses.replace(
    PRESETS["best"], one_rect=True, qsa_three_rects=True, qsa_tight_rects=True,
    ple_hoist=True, ple_pair=True, qsa_relay=True, qsa_pack=True, qsa_tail_proj=True,
    hub_tail_early=True, qsa_out_relay=True, ple_fold_stats=True, early_gu=True,
    pack_tail=True, pack_gdn=True, qsa_prefetch_out=True, qsa_local_list=True,
    release_reads=True, head_ready=True, share_conv=True, state_trid=True, qk_first=True,
)


def preset_options(name: str) -> Options:
    if name not in PRESETS:
        raise OptionError(f"preset must be one of {sorted(PRESETS)}, got {name!r}")
    return PRESETS[name]


@dataclasses.dataclass
class Installed:
    """What ``install`` built. A field is None when its option is off."""

    options: Options
    qsa_position: str
    body: str
    one: Any = None  # oneshot.OneShot: the route launch of every layer
    step: Any = None  # qstep.QsaStep: the QSA launch
    checker: Any = None  # qstep.Checker (qsa_check)
    attention_route: Any = None  # attention_route.AttentionRoute (fuse)
    gdn_route: Any = None  # gdn_route.GdnRoute (fuse_gdn)
    layer_route: Any = None  # layer_route.LayerRoute (one_program)
    lead_tail: Any = None  # lead.LeadTail (lead_tail)
    full_row: Any = None  # ple_row.FullRow (ple_full_row)
    ple_proj: Any = None  # ple_proj.PleProj (ple_proj)
    lm_head: Any = None  # lm_head.LmHead (lm_head other than "today")
    rope_table: Any = None  # the RoPE table the QSA launch reads
    qsa_layers: list = dataclasses.field(default_factory=list)
    tail: set = dataclasses.field(default_factory=set)
    proj: set = dataclasses.field(default_factory=set)
    outs: set = dataclasses.field(default_factory=set)
    undo_keep: Any = None  # OneShot.keep_tensors' undo
    position_derive: Any = None  # body "generic" with the QSA launch: the TAIL derivation bind_tail_inputs replaced

    def summary(self) -> dict:
        """What is installed, for a log line or a health record."""

        return {
            "launches": self.one is not None,
            "qsa_position": self.qsa_position,
            "body": self.body,
            "qsa_layers": list(self.qsa_layers),
            "attention_route": self.attention_route is not None,
            "gdn_route": self.gdn_route is not None,
            "layer_route": self.layer_route is not None,
            "lead_tail": self.lead_tail is not None,
            "helpers": 0 if self.one is None else len(self.one.helpers),
            "ple_full_row": self.full_row is not None,
            "ple_proj": self.ple_proj is not None,
            "lm_head": self.options.lm_head,
        }


HUB_SWITCHES = (("hub_tail_early", "--hub-tail-early", "PD_TAIL_EARLY"), ("hub_no_keep", "--hub-no-keep", "PD_NO_KEEP"),
                ("qsa_out_relay", "--qsa-out-relay", "PD_QSA_OUT_RELAY"), ("edge_stamps", "--edge-stamps", "PD_EDGE_STAMPS"))


def hub_switches(options: Options) -> list[str]:
    """The flags of the one program's hub switches that are on (``HUB_SWITCHES``: option, flag, the hubs' define)."""

    return [flag for name, flag, _ in HUB_SWITCHES if getattr(options, name)] + (["--chain-log"] if options.chain_log else [])


def hub_defines(options: Options, attn_off: int, chain_off: int = 0) -> list[tuple[str, str]]:
    """The defines those switches add to the route hub and the QSA hub of layer_route's program (``Union.hub_extra``).
    ``attn_off``: the route hub's attention slab from the hubs' base (``oneshot.HUB["ATTN_OFF"]``), PD_QSA_OUT_RELAY's value:
    where the QSA hub writes its packed output row.  ``chain_off``: the launch log's words from the hubs' base
    (``chain_log.area()``), PD_CHAIN_LOG's value, with ``--chain-log`` (a diagnostic build; the route hub's BRISC alone reads it)."""

    out = [(define, str(int(attn_off)) if name == "qsa_out_relay" else "1") for name, _, define in HUB_SWITCHES if getattr(options, name)]
    return out + ([("PD_CHAIN_LOG", str(int(chain_off)))] if options.chain_log else [])


def hub_kw(options: Options) -> dict:
    """hub_blocks: the fused ops' hubs as blocks with every variant a runtime branch (has: all flags but F_SIGNAL, on: none
    at build time; NOTES 27: bit-equal, 9.889 ms against 9.907); otherwise today's hub kernels."""

    if not options.hub_blocks:
        return {}
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop

    return {"hub_blocks": True, "has": hop.F_ALL & ~hop.F_SIGNAL, "on": 0}


def require_qsa_position(step: Any, qsa_position: str, state: Any) -> None:
    """Point the QSA launch ``step`` at its position source. ``"device"`` needs a ``QsaStep`` that has a
    ``position_source`` attribute, and the generic state whose position scalar the launch reads."""

    if qsa_position == "args":
        return
    if not hasattr(step, "position_source"):
        raise NotImplementedError(
            "qsa_position='device': this checkout's persistent/qstep.py builds a QsaStep without a position_source "
            "attribute, so the QSA launch takes its position only from its runtime arguments. Reading it from the "
            "device needs QsaStep.position_source and QsaStep.position_tensor in qstep.py, and the QSA hub and streamer "
            "kernels that read the position scalar (kernels/qc_common.h, kernels/qc_hub_dm.cpp, "
            "b1/unified_kernels/qsa_hub.hpp and qsa_streamer.hpp).")
    scalar = getattr(getattr(state, "position", None), "scalar", None)
    if scalar is None:
        raise OptionError("qsa_position='device' needs the generic decode state: the QSA launch reads its position scalar "
                          "(state.position.scalar)")
    step.position_source = "device"
    step.position_tensor = scalar


# ------------------------------------------------------------------------------------------------ the position-generic body
@dataclasses.dataclass(frozen=True)
class TailRope:
    """What the generic TAIL hands every layer as its RoPE rows when every QSA layer is a persistent launch: nothing.
    The launch reads the two rows from the resident table itself, at the position it reads from the device."""

    cos: Any = None
    sin: Any = None
    block_start_cos: Any = None
    block_start_sin: Any = None

    def deallocate(self) -> None:
        """Nothing was allocated."""


@dataclasses.dataclass(frozen=True)
class TailPosition:
    """What the generic TAIL hands every QSA layer as its position inputs when every QSA layer is a persistent launch:
    the position's residue class modulo 4, which is all the host knows and all the launch's arguments depend on once the
    launch reads the position itself (SERVING.md section 5)."""

    residue: int

    def deallocate(self) -> None:
        """Nothing was allocated."""


def tail_residue(model, state) -> int:
    """The residue class modulo 4 of the position the TAIL is about to decode, from the host's GDN ring phases.

    A GDN layer's ``conv_phase`` is the position modulo 4 until the layer runs in a step, and the HEAD has run when the
    TAIL starts, so the TAIL's GDN layers still hold it. It is what the chain's captures bind: a capture for residue r
    is taken with the TAIL's phases at r (``require_ring_phases`` in ``Qwen38TracedChain.open``). The TAIL's layers
    must agree; a state whose phases differ was left mid-step."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType
    from models.demos.blackhole.qwen38_flash_next.ttnn.model import GENERIC_HEAD_LAYERS

    phases = {int(layer_state.attention.conv_phase)
              for layer, layer_state in list(zip(model.layers, state.layers))[GENERIC_HEAD_LAYERS:]
              if layer.layer_type is Qwen38TTNNLayerType.GDN}
    if len(phases) != 1:
        raise RuntimeError(f"the TAIL's GDN layers hold ring phases {sorted(phases)}: the generic state was left inside a step")
    return phases.pop()


def tail_inputs(model, state) -> tuple[TailRope, TailPosition]:
    """In place of the generic TAIL's position derivation (``model._position_derive``): no RoPE rows and no QSA position
    tensors, only the residue class. Each skipped program is a device op a token (the index rows, the two table lookups
    and the QSA position derivation, or the one fused ``position_derive`` program)."""

    return TailRope(), TailPosition(tail_residue(model, state))


def bind_tail_inputs(model):
    """Make ``tail_inputs`` the model's TAIL derivation. -> the derivation it replaces (None: today's chain).

    ``Qwen38TTNNTextModel.forward_decode_generic_tail`` calls ``self._position_derive(self, state)`` when it is set; the
    model binds its fused ``position_derive`` program there. Only valid when every QSA layer's attention is the launch:
    today's QSA attention needs the rows and tensors this leaves out, and refuses None."""

    # ON THE CHIPS: the warm pass and the eight captures must pass with the derivation's programs gone.  Nothing else in
    # the TAIL may read a RoPE row or a QSA position tensor: the MTP row, which does, is refused in the mode.
    previous = model.__dict__.get("_position_derive")
    model._position_derive = tail_inputs
    return previous


def install_generic_qsa(step, attention, q: int, block_of):
    """Replace ``attention.forward_decode_generic`` (a ``Qwen38TTNNQSA``'s; an instance attribute where the fused
    variant is bound) by the launch. -> the original.

    The generic body calls it with the layer's generic state (the caches at fixed addresses; no host counters to
    advance), the TAIL's RoPE rows and its position inputs, and expects the output tensor back. With the launch enabled
    the position inputs must be ``TailPosition``: the launch is given the residue class where the eager hook
    (``QsaStep.install``) gives it the position, and reads the position itself (``QsaStep.position_source ==
    "device"``). With the launch disabled (the probe step) today's attention runs on today's inputs.
    ``block_of()``: the layer's input when the body passes none."""

    original = attention.forward_decode_generic

    def forward_decode_generic(hidden_sharded, state, *, cos, sin, block_start_cos, block_start_sin, position):
        if not step.enabled:
            return original(hidden_sharded, state, cos=cos, sin=sin, block_start_cos=block_start_cos,
                            block_start_sin=block_start_sin, position=position)
        if not isinstance(position, TailPosition):
            raise RuntimeError("the persistent QSA launch on the generic body takes the TAIL's residue class "
                               "(install.TailPosition, bound by install.bind_tail_inputs), not today's position tensors")
        attention._validate_generic_state(state)
        # ON THE CHIPS: this call sits inside production's HEAD/TAIL trace captures.  Its arguments depend on the residue
        # alone, so the four TAIL traces hold four argument sets; that each trace then decodes right at every position of
        # its residue class (the QSA hub reading P from state.position.scalar at the launch's start) is the device-position
        # build's gate, to be run through this body: bit-equal logits against the runtime-argument build over at least
        # one 128-position key-row boundary and one 32-position cache-tile boundary.
        step.launch(q, position.residue, state.packed_kv_cache, state.compressed_index_cache,
                    block_of() if hidden_sharded is None else hidden_sharded)
        return step.out

    attention.forward_decode_generic = forward_decode_generic
    return original


def require_head_handoff(one) -> None:
    """The launches' residual tensor meets the generic body's HEAD/TAIL contract (``GENERIC_HEAD_HANDOFF``).

    HEAD is the embedding and layer 0. Layer 0's route launch writes ``one.residual`` and hands on a copy of it (the
    route hook's ``clone_out``), which becomes the handoff tensor: each HEAD capture allocates its own, both traces of
    a residue class hold its address, and the capture keeps it for the traces' life. A copy has its source's shape,
    padding, type, layout and memory, so checking the source here fails a wrong tensor before the weights load instead
    of in the warm pass."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.model import GENERIC_HEAD_HANDOFF

    # ON THE CHIPS: the check that counts is the model's own (_validate_generic_head, on the copy, in the warm pass and in
    # every HEAD capture), and that the capture keeps the copy for the traces' life.  Off the chips, on the mock cluster,
    # the real residual tensor meets the contract and ttnn.clone keeps it and the hidden-sharded topology.
    (handoff,) = GENERIC_HEAD_HANDOFF
    actual, expected = handoff.describe(one.residual), handoff.describe()
    if actual != expected:
        raise OptionError(f"the launches' residual tensor does not meet the HEAD/TAIL handoff {handoff.name}: actual {actual} vs "
                          f"expected {expected}")


def full_ple_host_row(mesh, payload):
    """One token's PLE row as the host tensor the full-row upload's device tensor takes (``ple_row.FullRow``): a
    replicated BF16 tile ``[1, 1, 1, 2560]``, the row in row 0 and zeros below, where production writes a ROW_MAJOR row
    of 640 values a chip (``tools/resident_decode.py`` ``ple_host_row``). -> (the host tensor, its torch row).

    ``copy_host_to_device_tensor`` then writes it into the prepared row in place, so the address the traces hold is
    kept. The write is 163,840 bytes a chip a token against production's 1,280."""

    import torch

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import ple_row
    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm

    # ON THE CHIPS: the time of this write a token (it is not in the harness's step time, whose trace replays one
    # token), and the warm pass's gate of the row against the host oracle with this form.  Off the chips, on the mock
    # cluster, copy_host_to_device_tensor accepts this host tensor into the tensor FullRow's upload makes.
    width = pm.EMBEDDING_WIDTH
    if len(payload) != 2 * width:
        raise OptionError(f"a PLE row is {2 * width} bytes, got {len(payload)}")
    row = torch.frombuffer(payload, dtype=torch.bfloat16).reshape(ple_row.FULL_SHAPE)
    host = ttnn.from_torch(row, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=pm.MESH_SHAPE, dims=(None, None)))
    return host, row


def install(model, state=None, *, preset: str = "best", qsa_position: str = "args", options: Options | None = None,
            body: str = "eager", mesh=None, harness=None, probe: Callable[[], None] | None = None, observe: bool = False,
            checker_rows: int = 0, collect: Callable[[int, int, Any], None] | None = None, today_qsa=None,
            log: Callable[[str], None] | None = None, clock: Callable[[], float] = time.time,
            started: float | None = None, hub_reserve: int = 0, hub_spare: int = 0, partial: list | None = None) -> Installed:
    """Build the persistent launches for ``model`` and install them on it. -> what was built.

    ``state``: the generic decode state the launches will run on, or None for a caller that allocates its state after the
    install (the harness). ``qsa_position="device"`` needs it. ``preset`` names the options; ``options`` replaces the
    preset. ``body``: the decode body the hooks serve (``BODIES``). ``"generic"`` is production's position-generic body:
    the QSA hook replaces ``forward_decode_generic``, the TAIL's position derivation is replaced once the QSA launch is
    loaded, the residual tensor is checked against the HEAD/TAIL handoff, and the QSA launch must read its position from
    the device.

    The order is the harness's, and it matters. The route launch's L1 is taken first, on every core, before anything else
    is sized. The hooks go in. Then ``probe``, if given, runs one decode step of the caller's body with the launches left
    out: it shows that today's remaining programs fit beside the launches' L1 before the weights take ten minutes to
    load. Then the weights load, and the fused launches and the remaining options are installed.

    ``mesh``: the device (default ``model.mesh_device``). ``harness``: an object whose ``upload_sharded(host)`` uploads a
    hidden-sharded tensor (default: ``oneshot.upload_sharded``). ``observe``: the caller reads every layer's residual
    from DRAM, so ``skip_rout`` stays off while it does. ``checker_rows`` (with ``qsa_check``): the checker's capacity in
    tokens. ``collect(q, position, state)`` runs after every QSA launch's check and ``today_qsa`` after today's QSA
    attention on a comparison branch (untraced runs). ``log`` takes the progress lines (default: none); they carry the
    seconds since ``started`` on ``clock``.
    ``hub_reserve``, ``hub_spare``: ``OneShot``'s (the chunked prefill passes ``prefill.HUB_RESERVE`` and ``prefill.HUB_SPARE``,
    so the hub's L1 region is the launches' lowest L1 tensor).
    ``partial``: a list that is given the ``Installed`` as soon as it exists, so that a caller that installs more than once
    in a process (``persistent/variants.py``) can take down an install that raised half way.

    Raises ``OptionError`` for a combination the wiring refuses and ``NotImplementedError`` when ``qsa_position="device"``
    meets a ``QsaStep`` that cannot read the position from the device.
    """

    if qsa_position not in QSA_POSITIONS:
        raise OptionError(f"qsa_position must be one of {QSA_POSITIONS}, got {qsa_position!r}")
    if body not in BODIES:
        raise OptionError(f"body must be one of {BODIES}, got {body!r}")
    o = options if options is not None else preset_options(preset)
    if not isinstance(o, Options):
        raise OptionError(f"options must be install.Options, got {type(o).__name__}")
    if qsa_position == "device" and not (o.launches and o.qsa):
        raise OptionError("qsa_position='device' is the QSA launch's (the qsa option of a build with the launches)")
    if body == "generic" and o.launches and o.qsa and qsa_position != "device":
        # the generic body has no host position to give the launch, and a trace would hold whatever it was given
        raise OptionError("body='generic' with the QSA launch needs qsa_position='device': production's body keeps the "
                          "position on the device, and a trace replays at every position of its residue class")
    if body == "generic" and o.launches and (o.qsa_check or collect is not None or today_qsa is not None or observe):
        raise OptionError("body='generic' takes no checker, collector, comparison branch or observer: they read the device "
                          "after a launch, which production's captures and replay loops forbid")
    mesh = model.mesh_device if mesh is None else mesh
    log = (lambda message: None) if log is None else log
    t0 = clock() if started is None else started
    built = Installed(options=o, qsa_position=qsa_position, body=body)
    if partial is not None:
        partial.append(built)
    if o.state_trid and not o.head_ready:
        raise OptionError("--state-trid requires --head-ready")
    if o.share_conv and not (o.one_program and o.fuse_gdn_split == 2 and o.fuse_gdn_fast_reads
                             and o.fuse_gdn_packed_taps and {"state_late", "gates_early"} <= set(o.fuse_gdn_early.split(","))):
        raise OptionError("--share-conv needs two split heads, one program, packed taps, fast reads, gates_early and state_late")
    if o.qk_first and not (o.one_program and o.fuse_gdn_packed):
        raise OptionError("--qk-first requires a packed single-row GDN union")
    if o.head_ready and not (o.one_program and o.fuse_gdn_out_hub):
        raise OptionError("--head-ready requires --one-program and --fuse-gdn-out-hub")
    if o.qsa_prefetch_out and not (o.qsa_tail_proj and o.one_program):
        raise OptionError("--qsa-prefetch-out requires --one-program and --qsa-tail-proj")
    if (o.release_reads or o.qsa_local_list) and not o.one_program:
        raise OptionError("these single-row scheduling switches require --one-program")
    if o.release_reads and o.fuse_gdn_hold != "reads":
        raise OptionError("--release-reads requires --fuse-gdn-hold reads")
    if o.pack_gdn and not (o.pack_tail and o.fuse_gdn_out_hub):
        raise OptionError("--pack-gdn requires --pack-tail and --fuse-gdn-out-hub")
    if o.pack_tail and not o.one_program:
        raise OptionError("--pack-tail requires --one-program")
    if o.early_gu and not o.one_program:
        raise OptionError("--early-gu requires --one-program")
    one = step = checker = fused_gdn = fused = None
    if o.launches:
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
        from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

        if harness is None:
            harness = types.SimpleNamespace(upload_sharded=lambda host: osh.upload_sharded(mesh, host))
        n_layers = len(model.layers)
        # tail: a launch also runs the next layer's attention GR read, except layer 0's (layer 1's PLE changes the
        # residual in between) and the last layer's (the final mixer follows)
        tail = set(range(1, n_layers - 1)) if o.tail else set()
        # proj: a launch before a GDN layer also runs that layer's fused projection (today's gather and projection go)
        proj = {l for l in tail if model.layers[l + 1].layer_type is not Qwen38TTNNLayerType.QSA} if o.proj else set()
        if o.qsa_tail_proj and not (o.qsa_pack and o.qsa_relay and o.helpers == 40 and o.fixed == "bf8"):
            raise OptionError("--qsa-tail-proj requires --qsa-pack --qsa-relay --helpers 40 --fixed bf8")
        if o.qsa_pack and not o.qsa_relay:
            raise OptionError("--qsa-pack requires --qsa-relay")
        if o.qsa_relay:
            qsa_inputs = {i - 1 for i, layer in enumerate(model.layers) if layer.layer_type is Qwen38TTNNLayerType.QSA}
            if not (o.qsa and o.one_program and o.fuse and o.fuse_gdn and o.proj and o.tail and qsa_inputs == tail - proj):
                raise OptionError("--qsa-relay needs the fused one-program schedule with a non-projecting tail before every QSA")
        for flag in hub_switches(o):
            if not (o.one_program and o.qsa and o.fuse and o.fuse_gdn and o.hub_blocks):
                raise OptionError(f"{flag} is a switch of the one program's hubs: it needs --one-program (with --qsa, --fuse, --fuse-gdn and --hub-blocks)")
        outs = {i for i, layer in enumerate(model.layers) if layer.layer_type is not Qwen38TTNNLayerType.QSA} if o.outproj else set()
        one = osh.OneShot(mesh, list(range(n_layers)), {"fixed": o.fixed, "f_depth": o.f_depth, "w_fidelity": o.expert_fidelity}, tail=tail,
                          proj=proj, out=outs, defer=True,
                          **({"hub_reserve": hub_reserve} if hub_reserve else {}),
                          **({"hub_spare": hub_spare} if hub_spare else {}))
        one.one_rect = o.one_rect  # the hub's one multicast rectangle: its runtime arguments alone (b1/REDUCE.md 23)
        built.one, built.tail, built.proj, built.outs = one, tail, proj, outs
        if body == "generic":
            require_head_handoff(one)
        qsa_layers: list[int] = []
        if proj:
            one.make_projection_tensor(harness, model.layers[min(proj) + 1].attention)
        if o.qsa:
            # qsa: a QSA layer's attention is the launch of qstep.py: its hub is a second hub core that takes no L1 (it lies in
            # the route hub's range on its own core); the RoPE rows come from the model's resident table, or from a table
            # built as production's when the model has none yet (the eager body builds none).
            from models.demos.blackhole.qwen38_flash_next.persistent import qstep
            from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPETable

            if not o.tail:
                raise OptionError("--qsa needs --tail (the layer input is the block tensor the launch before wrote)")
            qsa_layers = [i for i, layer in enumerate(model.layers) if layer.layer_type is Qwen38TTNNLayerType.QSA]
            table = getattr(model, "rope_table", None)
            if table is None:
                table = Qwen38TTNNRoPETable.build(model.mesh_device, model.mesh_contract, model.config, model.allocated_context,
                                                  cache_dir=getattr(model, "rope_cache_dir", None))
            step = qstep.QsaStep(mesh, one.geo, one.hub, osh.HUB_BYTES, qsa_layers, o.fixed, table.cos_table, table.sin_table, load=False,
                                 sem_addrs=[int(ttnn.get_global_semaphore_address(s)) for s in one.sems])
            step.table = table
            if o.qsa_tight_rects:
                step.tight_rects = qstep.streamer_rects(step.geo)
                log(f"QSA multicast: {step.tight_rects}")
            step.three_rects = o.qsa_three_rects  # the QSA hub's three multicast rectangles: its runtime arguments alone (b1/QSA_ROWS.md)
            built.step, built.qsa_layers, built.rope_table = step, qsa_layers, table
            require_qsa_position(step, qsa_position, state)
            if o.qsa_check:
                checker = built.checker = qstep.Checker(step, mesh, checker_rows)

            def after(q, p, layer_state):
                if checker is not None:
                    checker(q, p, layer_state)
                if collect is not None:
                    collect(q, p, layer_state)

            check = after if (checker is not None or collect is not None) else None

        for index, layer in enumerate(model.layers):
            # layer 1's PLE and the final mixer free the residual they are given: those two get a copy of the fixed tensor
            one.install(layer, index, keep=frozenset({id(step.out)}) if step is not None and index in qsa_layers else frozenset(),
                        clone_out=index in (0, n_layers - 1))
            if step is not None and index in qsa_layers:
                if body == "generic":
                    install_generic_qsa(step, layer.attention, qsa_layers.index(index), lambda: one.block)
                else:
                    step.install(layer.attention, qsa_layers.index(index), lambda: one.block, check=check, today=today_qsa)
            if index - 1 in tail:
                one.install_read(layer)
            if index - 1 in proj:
                one.install_project(layer.attention)
            if index in outs:
                one.install_out(layer.attention)
        if tail or outs:
            built.undo_keep = one.keep_tensors()
        if probe is not None:
            # What stays today's in this path (embedding, PLE, the reads of layers 0 and 1, GDN, QSA, the final mixer) must
            # still fit beside the launches' L1, which is allocated in lockstep on every core: one step with the hooks in
            # place and the launch itself left out, before the weights take ten minutes to load.
            # ON THE CHIPS (body "generic"): this is the first step a server start runs with the hooks in place.  The
            # harness's probe ran the eager body; the generic body's remaining programs are not the same set, and their
            # L1 beside the launches' is not measured.
            launch, one.launch = one.launch, lambda *args, **kwargs: one.residual
            if step is not None:
                step.enabled = False  # the probe runs today's QSA attention: the launch's weights are not loaded yet
            probe()
            one.launch = launch
            log(f"today's remaining programs fit beside the launch's L1 tensors, at {clock() - t0:.0f} s")
        if o.skip_rout:
            if not o.hub_blocks:
                raise OptionError("--skip-rout needs --hub-blocks (today's hub kernel writes the residual at any address)")
            one.skip_rout = not observe  # the observer reads every layer's residual from DRAM
        if o.helpers:
            # helpers: the cores GdnRoute and the QSA step will take are named first (the same calls), so that no helper is
            # a head core or the second hub; the strips are built with the helpers' units, so before the load
            from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route as gdn_route_module

            if not (o.one_program and o.fuse_gdn and o.proj and o.outproj):
                raise OptionError("--helpers needs --one-program, --fuse-gdn, --proj and --outproj")
            avoid = [step.hub2] if step is not None else []
            heads = ([c for grp in gdn_route_module.head_groups(one.geo, o.fuse_gdn_split, avoid) for c in grp] if o.fuse_gdn_split > 1
                     else gdn_route_module.head_cores(one.geo, avoid))
            taken = {(c.x, c.y) if hasattr(c, "x") else tuple(c) for c in [*avoid, *heads]}
            free = [tuple(c) for c in one.geo.idle if tuple(c) not in taken]
            if len(free) < o.helpers:
                raise OptionError(f"--helpers {o.helpers}: only {len(free)} cores are idle in every launch")
            one.set_helpers(free[: o.helpers])
            log(f"helpers: {o.helpers} of {len(free)} idle cores take a share of the two projections' output tiles")
        if o.qsa_tail_proj:
            one.front_layers = qsa_inputs
            step.tail_front = True
            if checker is not None:
                step.capture_tail = lambda q, p: checker.capture_tail(one, q, p)
        one.load()
        log(f"program B on {len(model.layers)} layers at {clock() - t0:.0f} s")
        if step is not None:
            step.load()
            step.enabled = True
            if body == "generic":
                # from here on every QSA layer's attention is the launch: the TAIL derives no RoPE rows and no QSA
                # position tensors (the probe step, above, ran today's attention on today's derivation)
                built.position_derive = bind_tail_inputs(model)
            log(f"the QSA launch on {len(qsa_layers)} layers at {clock() - t0:.0f} s: second hub {step.hub2} beside {one.geo.ctrl}, "
                f"{len(step.geo.rects)} multicast rectangles")
            if o.fuse:
                from models.demos.blackhole.qwen38_flash_next.persistent.attention_route import AttentionRoute
                from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.attention_route import op as fused_op

                fused = built.attention_route = AttentionRoute(one, step, hold=o.fuse_hold, hubs=hub_kw(o))
                fused.install()
                log(f"attention_route: a QSA layer's attention and route as one launch; a ring of {fused.ids.ring} tiles shared, the attention hub "
                    f"on fabric link {fused_op.LINKS['attention']}, handoff semaphore {fused.ids.handoff}"
                    f"{'; the route streams from the output projection on' if o.fuse_hold else ''}")
        if o.fuse_gdn:
            from models.demos.blackhole.qwen38_flash_next.persistent.gdn_route import GdnRoute

            if not outs:
                raise OptionError("--fuse-gdn needs --outproj (the route launch reads the gated tensor the GDN step writes)")
            if o.fuse_gdn_uniform and not o.hub_blocks:
                raise OptionError("--fuse-gdn-uniform needs --hub-blocks (one route hub binary for every kind)")
            fused_gdn = built.gdn_route = GdnRoute(
                one, {l: model.layers[l].attention for l in sorted(outs)}, avoid=[step.hub2] if step is not None else [],
                hold=o.fuse_gdn_hold, pairs=o.fuse_gdn_pairs, split=o.fuse_gdn_split,
                row_sfpu=o.fuse_gdn_row_sfpu, hubs=hub_kw(o), packed=o.fuse_gdn_packed, row_ops=o.fuse_gdn_row_ops,
                packed_taps=o.fuse_gdn_packed_taps, gates_first=o.fuse_gdn_gates_first, out_hub=o.fuse_gdn_out_hub,
                fast_reads=o.fuse_gdn_fast_reads, norms_paired=o.fuse_gdn_norms_paired,
                norms_rne="half" if o.fuse_gdn_norms_half else "trunc" if o.fuse_gdn_norms_trunc else o.fuse_gdn_norms_rne,
                rec_merged=o.fuse_gdn_rec_merged, uniform=o.fuse_gdn_uniform)
            fused_gdn.install()
            if one.helpers and {(c.x, c.y) if hasattr(c, "x") else tuple(c) for c in fused_gdn.cores} & set(one.helpers):
                raise OptionError("--helpers: a helper core is a head core (the heads were placed differently from the forecast)")
            if o.one_program:
                from models.demos.blackhole.qwen38_flash_next.persistent.layer_route import LayerRoute

                if not (o.fuse and o.hub_blocks and step is not None):
                    raise OptionError("--one-program needs --qsa, --fuse and --hub-blocks")
                one_program = built.layer_route = LayerRoute(one, step, fused_gdn, fused, split_links=o.split_links).install()
                if o.qsa_relay:
                    x, y = step.geo.ctrl_noc
                    one_program.union.relay = [("PD_QSA_RELAY", "1"), ("PD_RELAY_X", str(x)), ("PD_RELAY_Y", str(y)),
                                               ("PD_RELAY_XIN", str(qstep.QH["XIN"]))]
                    if o.qsa_pack:
                        one_program.union.relay.append(("PD_QSA_PACK", "1"))
                    if o.qsa_tail_proj:
                        one_program.union.relay.append(("PD_FRONT", "1"))
                        log("QSA projection: 120 tiles in the preceding tail")
                    log(f"QSA relay: packed tail to hub {x},{y}")
                if hub_switches(o):
                    # the QSA hub's base is the route hub's (QsaStep above takes one.hub), so the route hub's attention slab is
                    # at the same offset from both
                    from models.demos.blackhole.qwen38_flash_next.persistent import chain_log as chain

                    one_program.union.hub_extra = hub_defines(o, osh.HUB["ATTN_OFF"], chain.area())
                    if o.qsa_out_relay:
                        fused.out_relay = True  # the fused launch's route hub takes the attention output where the QSA hub put it
                    log(f"one program's hubs: {', '.join(hub_switches(o))}")
                if o.state_trid:
                    one_program.union.state_trid = True
                if o.share_conv:
                    one_program.union.share_conv = True
                if o.qk_first:
                    one_program.union.qk_first = True
                if o.head_ready:
                    one_program.union.head_ready = True
                if o.release_reads:
                    one_program.union.release_reads = True
                if o.qsa_prefetch_out:
                    one_program.union.relay.append(("PD_QSA_PREFETCH_OUT", "1"))
                if o.qsa_local_list:
                    one_program.union.relay.append(("PD_QSA_LOCAL_LIST", "1"))
                if o.pack_gdn:
                    one_program.union.pack_gdn = True
                    one_program.union.hub_extra.append(("PD_PACK_GDN", "1"))
                if o.pack_tail:
                    one_program.union.hub_extra.append(("PD_PACK_TAIL", "1"))
                    log("projection tail: compact block exchange and one multicast")
                if o.early_gu:
                    one_program.union.early_gu = True
                    one_program.union.hub_extra.append(("PD_EARLY_GU", "1"))
                    log("experts: first slab after seven routed gate/up outputs")
                if o.split_links:
                    log("layer_route: the hubs' backward exchanges on the other hub's fabric link (a router carries one direction)")
                if o.lead_tail:
                    from models.demos.blackhole.qwen38_flash_next.persistent import lead as lead_module

                    if not proj:
                        raise OptionError("--lead-tail needs --proj (a lead launch writes the GDN projection)")
                    leads = lead_module.lead_layers(n_layers, tail, outs)
                    built.lead_tail = lead_module.LeadTail(one, one_program.union, {l: model.layers[l] for l in leads}).load().install()
                    log(f"lead: layers {leads} take their attention GR read and GDN projection from a launch of their own (the "
                        f"route's tail alone, on layer_route's program)")
                log(f"layer_route: every layer's launch one program; the QSA side from {len(step.layers)} QSA layers' parts")
            log(f"gdn_route: a GDN layer's step and route as one launch on {len(outs)} layers; head cores {fused_gdn.cores[0]} to "
                f"{fused_gdn.cores[-1]}, handoff semaphore {fused_gdn.ids.handoff} counted to {len(fused_gdn.cores)}"
                f"{'; the route streams only from the first GO of the hub on' if o.fuse_gdn_hold == 'go' else ''}"
                f"{'; the route streams once every head is done reading' if o.fuse_gdn_hold == 'reads' else ''}"
                f"{f'; each value head on {o.fuse_gdn_split} cores' if o.fuse_gdn_split > 1 else ''}"
                f"{f'; the SiLU on row 0, {o.fuse_gdn_row_sfpu} SFPU iterations a face' if o.fuse_gdn_row_sfpu else ''}"
                f"{'; the conv packed into one tile' if o.fuse_gdn_packed else ''}"
                f"{'; the other SFPU steps on row 0' if o.fuse_gdn_row_ops else ''}"
                f"{'; the taps packed at load' if o.fuse_gdn_packed_taps else ''}"
                f"{'; the gates before the conv' if o.fuse_gdn_gates_first else ''}"
                f"{'; the gated rows straight to the hub' if o.fuse_gdn_out_hub else ''}"
                f"{'; the conv reads issued statefully' if o.fuse_gdn_fast_reads else ''}"
                f"{'; the l2 norms paired' if o.fuse_gdn_norms_paired else ''}"
                f"{'; their roundings in DST' if o.fuse_gdn_norms_rne or o.fuse_gdn_norms_trunc or o.fuse_gdn_norms_half else ''}{' (ties away)' if o.fuse_gdn_norms_half else ' (toward zero)' if o.fuse_gdn_norms_trunc else ''}"
                f"{'; the recurrence merged' if o.fuse_gdn_rec_merged else ''}"
                f"{'; every GDN launch one program' if o.fuse_gdn_uniform else ''}"
                f"{f'; layers {sorted(fused_gdn.first)} each run with the next in one launch of two steps' if fused_gdn.first else ''}")
    if o.fuse_gdn_early:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as fused_gdn_step_module

        fused_gdn_step_module.HEAD_EARLY = tuple(n for n in o.fuse_gdn_early.split(",") if n)  # read when a head program is built
        log(f"== hybrid: the GDN head's early start: {', '.join(fused_gdn_step_module.HEAD_EARLY)}")
    if o.ple_gate_rows:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple_module

        fused_ple_module.HOIST_GATE = o.ple_hoist
        fused_ple_module.GATE_ROW_SFPU = 2  # read when the gate's program is built, at the first step
        log("ple: the gate's products and sums on the four branch rows alone (2 SFPU iterations a face)")
    if o.ple_fold_stats:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple_module

        fused_ple_module.fold_prepare(mesh)  # the line's global semaphores and the NoC map, before any capture
        fused_ple_module.FOLD_STATS = True  # read at every group norm of the fused PLE
        log("ple: each group norm's stats all-gather inside its stats program (the line transport; one program for two)")
    if o.ple_fold_norms:
        if not (o.ple_pair and o.ple_full_row):
            raise OptionError("--ple-fold-norms needs --ple-pair with --ple-full-row: it is the paired norms' gather that it folds")
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple_module

        fused_ple_module.fold_prepare(mesh)
        fused_ple_module.FOLD_NORMS = True  # read at every paired key and query norm
        log("ple: the paired key and query norms' all-gather inside their normalize program (one program for two)")
    if o.ple_full_row:
        from models.demos.blackhole.qwen38_flash_next.persistent import ple_row

        built.full_row = ple_row.FullRow(model).install()
        if o.ple_pair:
            built.full_row.pair_norms = True
        log("ple_row: the PLE row uploaded whole (replicated BF16 tile); the step's tilize and gather of it go")
    if o.ple_proj:
        if not o.ple_full_row or getattr(one, "act_t", None) is None:
            raise OptionError("--ple-proj needs --ple-full-row and a route launch's activation region (--outproj)")
        from models.demos.blackhole.qwen38_flash_next.persistent import ple_proj

        built.ple_proj = ple_proj.PleProj(model, one.act_t).install()
        log("ple_proj: the PLE's key and value projections as one launch (40 streamers and a hub a chip, DRAM width-sharded "
            "copies of both weights)")
    if o.lm_head != "today":
        from models.demos.blackhole.qwen38_flash_next.persistent import lm_head as lm_head_op

        # OneShot's activation region, when there is one: the op's own does not fit beside the route's buffers
        built.lm_head = lm_head_op.LmHead(model, mode=o.lm_head, blocks=o.lm_head_blocks, act_t=getattr(one, "act_t", None))
        built.lm_head.install()
        log(f"lm_head: the LM head as one launch, mode {o.lm_head}, K blocks {o.lm_head_blocks} (40 streamers and a hub a chip; "
            f"decode rows only)")
    return built
