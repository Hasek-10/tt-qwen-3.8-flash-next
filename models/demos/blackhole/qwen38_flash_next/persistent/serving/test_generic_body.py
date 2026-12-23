# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""How the persistent hooks sit inside production's position-generic decode body (SERVING.md section 2), without a
device.

Three things are specific to that body, and each is tested against production's own code where that code can run on
stand-ins: the generic QSA twin (called by the real ``Qwen38TTNNDecoderLayer.forward_decode_generic``), the TAIL's
position derivation left out (called by the real ``Qwen38TTNNTextModel.forward_decode_generic_tail``), and the
HEAD/TAIL handoff (checked against the real ``GENERIC_HEAD_HANDOFF``). What these tests cannot show is that the
launches run inside production's trace captures and replay right at every position; that is the chips' to show.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
import types

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.qwen38_flash_next.persistent import ple_row  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.serving import install, server_mode  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.serving.test_install import World  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.tools import resident_decode  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn import layer as layer_module  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_module  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType  # noqa: E402

GDN, QSA = Qwen38TTNNLayerType.GDN, Qwen38TTNNLayerType.QSA
KINDS = (GDN, GDN, GDN, QSA) * 12


def generic_state(head_phase: int, tail_phase: int, overrides: dict | None = None):
    """A generic state's host side: every GDN layer's ring phase (layer 0 is the HEAD's)."""

    overrides = overrides or {}
    layers = []
    for index, kind in enumerate(KINDS):
        phase = overrides.get(index, head_phase if index < model_module.GENERIC_HEAD_LAYERS else tail_phase)
        attention = types.SimpleNamespace(conv_phase=phase) if kind is GDN else types.SimpleNamespace(packed_kv_cache=f"kv{index}", compressed_index_cache=f"keys{index}")
        layers.append(types.SimpleNamespace(attention=attention, ple=None))
    return types.SimpleNamespace(layers=layers, position=types.SimpleNamespace(scalar="P", advance=lambda: None))


def bare_model():
    return types.SimpleNamespace(layers=[types.SimpleNamespace(layer_type=kind) for kind in KINDS])


# ------------------------------------------------------------------------------------------------ the residue class
@pytest.mark.parametrize("residue", range(4))
def test_the_tail_reads_the_residue_from_its_own_gdn_layers(residue):
    # the HEAD has run when the TAIL starts: layer 0's phase is one ahead, and is not the TAIL's
    state = generic_state((residue + 1) % 4, residue)
    assert install.tail_residue(bare_model(), state) == residue
    rope, position = install.tail_inputs(bare_model(), state)
    assert position == install.TailPosition(residue) and rope == install.TailRope()
    assert (rope.cos, rope.sin, rope.block_start_cos, rope.block_start_sin) == (None, None, None, None)
    assert rope.deallocate() is None and position.deallocate() is None


def test_a_state_left_inside_a_step_is_refused():
    with pytest.raises(RuntimeError, match=r"ring phases \[1, 2\]"):
        install.tail_residue(bare_model(), generic_state(2, 1, {5: 2}))


def test_binding_replaces_the_models_derivation_and_returns_the_old_one():
    fused = lambda model, state: ("rope", "position")  # noqa: E731
    model = types.SimpleNamespace(_position_derive=fused)
    assert install.bind_tail_inputs(model) is fused and model._position_derive is install.tail_inputs
    chain_model = types.SimpleNamespace()  # the class attribute is None: today's composed chain
    assert install.bind_tail_inputs(chain_model) is None and chain_model._position_derive is install.tail_inputs


# ------------------------------------------------------------------------------------------------ production's TAIL, for real
class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))


def tail_model(record, *, position_derive):
    """Stand-ins for everything ``forward_decode_generic_tail`` reads from ``self``; the method itself is production's."""

    def layer(index):
        def forward(residual, layer_state, **kwargs):
            record(f"layer {index}", residual, **kwargs)
            return f"residual after {index}"
        return types.SimpleNamespace(forward_decode_generic=forward, layer_type=KINDS[index])

    model = types.SimpleNamespace(
        layers=[layer(index) for index in range(48)], _position_derive=position_derive,
        _require_generic_decode_inputs=lambda prepared, state: None, _validate_generic_head=lambda head: None,
        _warm_skips=lambda index: False, _validate_residual=lambda tensor, label: None, _validate_hidden=lambda tensor, label: None,
        final_mixer=lambda residual: record("final_mixer", residual) or "hidden",
        model_io=types.SimpleNamespace(lm_head=lambda hidden: record("lm_head", hidden) or "logits"), rope_table=None,
        qsa_position_constants=None)
    model._mark_poisoned = lambda operation, layers, error: (_ for _ in ()).throw(error)
    return model


def test_productions_tail_runs_without_a_position_derivation_once_the_inputs_are_bound(monkeypatch):
    monkeypatch.setattr(model_module, "_deallocate_unique", lambda *tensors: None)
    record = Recorder()
    model = tail_model(record, position_derive=lambda model, state: pytest.fail("today's derivation must not run"))
    install.bind_tail_inputs(model)
    state = generic_state(3, 2)
    advanced = []
    state.position.advance = lambda: advanced.append(len(record.calls))
    head = types.SimpleNamespace(residual="head residual", active=True)
    prepared = types.SimpleNamespace(ple="ple row")
    output = model_module.Qwen38TTNNTextModel.forward_decode_generic_tail(model, head, prepared, state)
    assert output.logits == "logits" and output.rope is None and output.qsa_position is None
    layers = [call for call in record.calls if call[0].startswith("layer ")]
    assert [call[0] for call in layers] == [f"layer {index}" for index in range(1, 48)]
    for name, args, kwargs in layers:
        # every TAIL layer is handed the stand-ins: no RoPE rows, and the residue class the host tracks
        assert kwargs["rope"] == install.TailRope() and kwargs["qsa_position"] == install.TailPosition(2), name
    assert layers[0][1][0] == "head residual" and layers[0][2]["prepared_ple"] == "ple row"
    assert [call[0] for call in record.calls[-2:]] == ["final_mixer", "lm_head"]
    assert advanced == [len(record.calls)]  # the position advance is still the last thing the TAIL does
    assert model.rope_table is None  # nothing was looked up


def layer_self(record, kind, attention):
    """Stand-ins for what ``Qwen38TTNNDecoderLayer.forward_decode_generic`` reads from ``self``; the method is production's."""

    return types.SimpleNamespace(
        layer_type=kind, ple=None, attention=attention, _validate_residual=lambda tensor, label: None,
        _validate_generic_state=lambda state: None, _validate_block=lambda tensor, label: None,
        _apply_ple=lambda residual, state, **kw: (residual, None),
        attention_gr=types.SimpleNamespace(read=lambda residual: ("block input", "gr state")),
        _route_through_gr_and_moe=lambda hidden, gr_state, **kw: record("route", hidden, gr_state) or ("residual out", None))


def test_productions_layer_calls_the_twin_with_the_tail_inputs_and_gets_the_launchs_output(monkeypatch):
    monkeypatch.setattr(layer_module, "_deallocate_unique", lambda *tensors: None)
    record = Recorder()
    step = types.SimpleNamespace(enabled=True, out="step.out", launch=lambda *args: record("launch", *args))
    attention = types.SimpleNamespace(forward_decode_generic=lambda *a, **k: pytest.fail("today's attention must not run"),
                                      _validate_generic_state=lambda state: record("validate", state))
    original = attention.forward_decode_generic
    assert install.install_generic_qsa(step, attention, 4, lambda: "one.block") is original
    layer_state = types.SimpleNamespace(attention=types.SimpleNamespace(packed_kv_cache="kv", compressed_index_cache="keys"), ple=None)
    rope, position = install.TailRope(), install.TailPosition(3)
    residual = layer_module.Qwen38TTNNDecoderLayer.forward_decode_generic(
        layer_self(record, QSA, attention), "residual in", layer_state, prepared_ple=None, rope=rope, qsa_position=position)
    assert residual == "residual out"
    assert record.calls == [("validate", (layer_state.attention,), {}),
                            ("launch", (4, 3, "kv", "keys", "block input"), {}),  # the QSA index, the residue, the caches, the input
                            ("route", ("step.out", "gr state"), {})]  # the route launch reads the attention's output tensor


def test_the_twin_runs_todays_attention_while_the_launch_is_off_and_refuses_todays_inputs_when_it_is_on():
    record = Recorder()
    step = types.SimpleNamespace(enabled=False, out="step.out", launch=lambda *args: record("launch", *args))
    attention = types.SimpleNamespace(forward_decode_generic=lambda hidden, state, **kw: record("today", hidden, state, **kw) or "today's output",
                                      _validate_generic_state=lambda state: None)
    install.install_generic_qsa(step, attention, 0, lambda: "one.block")
    keywords = dict(cos="cos", sin="sin", block_start_cos="bcos", block_start_sin="bsin", position="today's position inputs")
    assert attention.forward_decode_generic("hidden", "state", **keywords) == "today's output"
    assert record.calls == [("today", ("hidden", "state"), keywords)]
    step.enabled = True
    with pytest.raises(RuntimeError, match="install.TailPosition"):
        attention.forward_decode_generic("hidden", "state", **keywords)
    # the body passes the layer's input; a caller that passes none gets the block tensor the launch before wrote
    state = types.SimpleNamespace(packed_kv_cache="kv", compressed_index_cache="keys")
    assert attention.forward_decode_generic(None, state, **{**keywords, "position": install.TailPosition(1)}) == "step.out"
    assert record.calls[-1] == ("launch", (0, 1, "kv", "keys", "one.block"), {})


# ------------------------------------------------------------------------------------------------ the HEAD/TAIL handoff
def tensor(**changes):
    fields = dict(shape=(1, 4, 1, 640), padded_shape=(1, 4, 32, 640), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    fields.update(changes)
    memory = fields.pop("memory", ttnn.DRAM_MEMORY_CONFIG)
    return types.SimpleNamespace(memory_config=lambda: memory, **fields)


def test_the_residual_tensor_must_meet_productions_handoff_contract():
    install.require_head_handoff(types.SimpleNamespace(residual=tensor()))
    for wrong in (tensor(shape=(1, 1, 1, 2560), padded_shape=(1, 1, 32, 2560)), tensor(layout=ttnn.ROW_MAJOR_LAYOUT),
                  tensor(dtype=ttnn.float32), tensor(memory=ttnn.L1_MEMORY_CONFIG)):
        with pytest.raises(install.OptionError, match="layer_0_output_residual"):
            install.require_head_handoff(types.SimpleNamespace(residual=wrong))


def test_the_route_hook_hands_layer_0_a_copy_for_the_handoff():
    """Layer 0's hook returns a copy of the fixed residual tensor (``clone_out``): the HEAD capture then owns a tensor
    of its own, as production's does, and the TAIL's PLE layer may consume or keep it."""

    source = inspect.getsource(install.install)
    assert "clone_out=index in (0, n_layers - 1)" in source
    assert model_module.GENERIC_HEAD_LAYERS == 1  # the HEAD is layer 0 alone: the one copy is the one handoff


# ------------------------------------------------------------------------------------------------ install(body="generic")
def generic_world(monkeypatch, **kw):
    world = World(monkeypatch, step_has_position_source=True, **kw)
    handoffs = []
    monkeypatch.setattr(install, "require_head_handoff", lambda one: handoffs.append(one))
    world.handoffs = handoffs
    world.state = types.SimpleNamespace(position=types.SimpleNamespace(scalar=world.name(object(), "state.position.scalar")))
    return world


def test_install_on_the_generic_body(monkeypatch):
    world = generic_world(monkeypatch)
    seen = {}

    def probe():
        # today's derivation and today's attention are still in place while the probe step runs
        seen.update(derive=world.model.__dict__.get("_position_derive"), enabled=world.step.enabled,
                    left_out=world.one.launch is not world.one.original_launch)

    world.model._position_derive = fused = lambda model, state: ("rope", "position")
    built = install.install(world.model, world.state, preset="best", qsa_position="device", body="generic", probe=probe)
    made = [what for what, _, _ in world.events]
    assert "step.install" not in made  # the eager hook is not installed: the generic body never calls forward_decode
    assert seen == {"derive": fused, "enabled": False, "left_out": True}
    assert world.handoffs == [world.one] and made.index("OneShot") < made.index("QsaStep")
    # every QSA layer's generic attention is the twin; the GDN layers are untouched by it
    for index, layer in enumerate(world.model.layers):
        if index in built.qsa_layers:
            assert layer.attention.forward_decode_generic.__name__ == "forward_decode_generic"
            assert world.labels.get(id(layer.attention.forward_decode_generic)) is None  # no longer today's
        else:
            assert not hasattr(layer.attention, "forward_decode_generic")
    assert world.model._position_derive is install.tail_inputs and built.position_derive is fused
    assert built.step.position_source == "device" and built.step.position_tensor is world.state.position.scalar
    assert built.summary()["body"] == "generic" and built.summary()["qsa_position"] == "device"
    # the twin of QSA layer 7 (the second QSA layer) launches with its index among the QSA layers
    launched = []
    world.step.launch = lambda *args: launched.append(args)
    world.step.enabled = True
    state = types.SimpleNamespace(packed_kv_cache="kv", compressed_index_cache="keys")
    world.model.layers[7].attention._validate_generic_state = lambda s: None
    out = world.model.layers[7].attention.forward_decode_generic("block", state, cos=None, sin=None, block_start_cos=None, block_start_sin=None,
                                                                 position=install.TailPosition(2))
    assert out is world.step.out and launched == [(1, 2, "kv", "keys", "block")]


def test_the_generic_body_differs_from_the_eager_one_only_in_the_qsa_hook(monkeypatch):
    """Everything else ``install`` asks of the launch classes is the same call in the same order."""

    with monkeypatch.context() as patch:
        eager = World(patch, step_has_position_source=True)
        install.install(eager.model, None, preset="best")
    with monkeypatch.context() as patch:
        generic = generic_world(patch)
        install.install(generic.model, generic.state, preset="best", qsa_position="device", body="generic")
    drop = lambda events: [(what, args, {k: v for k, v in kwargs.items() if k != "position"}) for what, args, kwargs in events if what != "step.install"]  # noqa: E731
    assert drop(generic.events) == drop(eager.events)
    assert sum(1 for what, _, _ in eager.events if what == "step.install") == 12


def test_the_generic_body_refuses_what_it_cannot_serve(monkeypatch):
    world = generic_world(monkeypatch)
    best = install.PRESETS["best"]
    with pytest.raises(install.OptionError, match="needs qsa_position='device'"):
        install.install(world.model, world.state, preset="best", body="generic")
    import dataclasses

    refusals = (dict(options=dataclasses.replace(best, qsa_check=True)), dict(collect=lambda q, p, s: None), dict(today_qsa=object()), dict(observe=True))
    for extra in refusals:
        with pytest.raises(install.OptionError, match="takes no checker"):
            install.install(world.model, world.state, qsa_position="device", body="generic", **extra)
    assert world.events == []  # refused before anything is built


def test_the_generic_body_without_the_qsa_launch_keeps_todays_derivation(monkeypatch):
    import dataclasses

    world = generic_world(monkeypatch)
    options = dataclasses.replace(install.PRESETS["best"], qsa=False, fuse=False, one_program=False, helpers=0, split_links=False)
    built = install.install(world.model, world.state, options=options, body="generic")
    assert built.step is None and "_position_derive" not in world.model.__dict__ and built.position_derive is None


# ------------------------------------------------------------------------------------------------ the PLE row
def test_the_full_row_host_tensor_is_the_replicated_tile_of_the_row(monkeypatch):
    made = {}
    monkeypatch.setattr(ttnn, "ShardTensor2dMesh", lambda mesh, **kw: ("mapper", mesh, kw))
    monkeypatch.setattr(ttnn, "from_torch", lambda host, **kw: made.update(host=host, **kw) or "host tensor")
    values = torch.arange(2560, dtype=torch.float32).to(torch.bfloat16)
    payload = bytearray(values.view(torch.int16).numpy().tobytes())
    host, row = install.full_ple_host_row("mesh", payload)
    assert host == "host tensor" and tuple(row.shape) == ple_row.FULL_SHAPE == (1, 1, 1, 2560) and row.dtype == torch.bfloat16
    assert torch.equal(row.reshape(-1), values)
    assert made["dtype"] == ttnn.bfloat16 and made["layout"] == ttnn.TILE_LAYOUT and "device" not in made and "memory_config" not in made
    assert made["mesh_mapper"] == ("mapper", "mesh", {"mesh_shape": (1, 4), "dims": (None, None)})  # the upload's own mapper
    with pytest.raises(install.OptionError, match="5120 bytes"):
        install.full_ple_host_row("mesh", bytearray(1280))


def test_the_host_row_matches_the_upload_the_install_made(monkeypatch):
    """``ple_row.FullRow``'s upload and the per-token host row are built the same way: same shape, type, layout and mapper."""

    upload = inspect.getsource(ple_row.FullRow.install)
    for piece in ("embedding.reshape(FULL_SHAPE)", "dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT", "mesh_shape=pm.MESH_SHAPE, dims=(None, None)"):
        assert piece in upload, piece
    host = inspect.getsource(install.full_ple_host_row)
    for piece in ("reshape(ple_row.FULL_SHAPE)", "dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT", "mesh_shape=pm.MESH_SHAPE, dims=(None, None)"):
        assert piece in host, piece


def test_the_mode_picks_the_host_row_for_the_installed_upload(monkeypatch):
    monkeypatch.setattr(install, "full_ple_host_row", lambda mesh, payload: ("full", mesh, payload))
    monkeypatch.setattr(resident_decode, "ple_host_row", lambda mapper, payload: ("shards", mapper, payload))
    mode = server_mode.PersistentDecodeMode()
    assert mode.ple_host_row("mesh", "mapper", b"row") == ("shards", "mapper", b"row")  # nothing installed yet
    mode.installed = types.SimpleNamespace(full_row=None)
    assert mode.ple_host_row("mesh", "mapper", b"row") == ("shards", "mapper", b"row")
    mode.installed = types.SimpleNamespace(full_row=object())
    assert mode.ple_host_row("mesh", "mapper", b"row") == ("full", "mesh", b"row")


def chain_with(persistent, lookups):
    ple = types.SimpleNamespace(resident_lookup=types.SimpleNamespace(lookup_token=lambda token, context: lookups.append((token, context)) or (b"payload", (token, 9))))
    model = types.SimpleNamespace(layers=[None, types.SimpleNamespace(ple=ple)])
    mesh = object()
    chain = session.Qwen38TracedChain(
        construction=types.SimpleNamespace(builder=types.SimpleNamespace(mesh_device=mesh)), built_target=types.SimpleNamespace(model=model),
        state=None, prepared=types.SimpleNamespace(ple=types.SimpleNamespace(embedding_sharded="prepared row")), token_row_io=None,
        ple_row_mapper="mapper", head_trace_ids=[], tail_trace_ids=[], captures=[], trace_candidates=[], trace_token_rows=[], capture_ms=0.0,
        program_cache_entries=0, open_seconds=0.0, persistent=persistent)
    return chain, mesh


def test_the_chain_writes_the_row_its_mode_gives(monkeypatch):
    writes = []
    monkeypatch.setattr(session.ttnn, "copy_host_to_device_tensor", lambda host, device: writes.append((host, device)))
    monkeypatch.setattr(resident_decode, "ple_host_row", lambda mapper, payload: (("shards", mapper, payload), "row"))
    lookups = []
    chain, _ = chain_with(None, lookups)
    assert chain.refresh_ple_row(11, (1, 2)) == (11, 9) and lookups == [(11, (1, 2))]
    assert writes == [(("shards", "mapper", b"payload"), "prepared row")]
    mode = types.SimpleNamespace(ple_host_row=lambda mesh, mapper, payload: (("full", mesh, mapper, payload), "row"))
    chain, mesh = chain_with(mode, lookups)
    assert chain.refresh_ple_row(12, None) == (12, 9)
    assert writes[-1] == (("full", mesh, "mapper", b"payload"), "prepared row")


def test_the_warm_pass_writes_the_row_the_same_way_and_runs_every_layer_on_a_persistent_chain():
    source = inspect.getsource(session.Qwen38TracedChain.open)
    assert "host_row, row = chain.ple_host_row(payload)" in source and "resident_decode.ple_host_row" not in source
    tree = ast.parse(textwrap.dedent(source))
    forced = [node for node in ast.walk(tree) if isinstance(node, ast.If) and ast.unparse(node.test) == "persistent is not None"
              and any(ast.unparse(statement) == "warm_mode = 'full'" for statement in node.body)]
    assert len(forced) == 1
    read = next(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assign) and ast.unparse(node) == "warm_mode = warm_layer_mode()")
    used = min(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "warm_mode" and isinstance(node.ctx, ast.Load))
    assert read < forced[0].lineno < used


# ------------------------------------------------------------------------------------------------ the probe step
class ProbeModel:
    def __init__(self, calls, fail=False):
        self.calls, self.fail = calls, fail
        self.model_io = types.SimpleNamespace(embedding=types.SimpleNamespace(upload_token_row=lambda token: calls.append(("upload_token_row", token)) or "token row"))
        self.prepared = types.SimpleNamespace(active=True, release=lambda: calls.append("prepared.release"))

    def prepare_generic_decode_inputs(self, token, state, *, device_token):
        self.calls.append(("prepare", token, state, device_token))
        return self.prepared

    def forward_decode_generic(self, prepared, state, *, return_logits=True):
        self.calls.append(("forward_decode_generic", prepared is self.prepared, state, return_logits))
        if self.fail:
            raise RuntimeError("a program does not fit in L1")
        return types.SimpleNamespace(release_tensors=lambda: self.calls.append("output.release_tensors"))

    def reset_generic_state_inplace(self, state):
        self.calls.append(("reset", state))


def test_the_probe_runs_one_generic_step_without_the_lm_head_and_resets_the_state(monkeypatch):
    calls = []
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: calls.append(("deallocate", tensor)))
    server_mode.probe_generic_step(ProbeModel(calls), "state")
    seed = session.SEED_TOKEN_ID
    assert calls == [("upload_token_row", seed), ("prepare", seed, "state", "token row"), ("forward_decode_generic", True, "state", False),
                     "output.release_tensors", "prepared.release", ("deallocate", "token row"), ("reset", "state")]


def test_a_probe_that_fails_releases_its_inputs_and_fails_the_install(monkeypatch):
    calls = []
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: calls.append(("deallocate", tensor)))
    with pytest.raises(RuntimeError, match="does not fit in L1"):
        server_mode.probe_generic_step(ProbeModel(calls, fail=True), "state")
    assert calls[-2:] == ["prepared.release", ("deallocate", "token row")] and ("reset", "state") not in calls


def hook_arguments(monkeypatch, tmp_path, **mode_kwargs):
    seen = {}
    monkeypatch.setattr(install, "install", lambda model, state, **kw: seen.update(kw, model=model, state=state) or types.SimpleNamespace(summary=dict))
    monkeypatch.setattr(server_mode, "require_launch_checkpoint", lambda builder: seen.update(checkpoint_checked=builder))
    probes = []
    monkeypatch.setattr(server_mode, "probe_generic_step", lambda model, state: probes.append((model, state)))
    builder = types.SimpleNamespace(mesh_device="mesh", identity=types.SimpleNamespace(expert_residency="streamed"))
    server_mode.PersistentDecodeMode(**mode_kwargs).install_hook(builder, types.SimpleNamespace(model="model"), "state")
    return seen, probes, builder


def test_the_mode_gives_install_the_generic_probe_unless_it_is_turned_off(monkeypatch, tmp_path):
    seen, probes, builder = hook_arguments(monkeypatch, tmp_path)
    assert seen["checkpoint_checked"] is builder and seen["body"] == "generic" and seen["qsa_position"] == "device"
    seen["probe"]()
    assert probes == [("model", "state")]
    seen, probes, _ = hook_arguments(monkeypatch, tmp_path, probe=False)
    assert seen["probe"] is None


def test_the_launches_and_the_model_must_read_one_checkpoint(monkeypatch, tmp_path):
    from models.demos.blackhole.qwen38_flash_next.persistent import bench

    monkeypatch.setattr(bench, "CHECKPOINT", str(tmp_path / "a"))
    (tmp_path / "a").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "a")
    server_mode.require_launch_checkpoint(types.SimpleNamespace(checkpoint=types.SimpleNamespace(root=tmp_path / "link")))
    with pytest.raises(RuntimeError, match="read their weights from"):
        server_mode.require_launch_checkpoint(types.SimpleNamespace(checkpoint=types.SimpleNamespace(root=tmp_path / "b")))


# ------------------------------------------------------------------------------------------------ the prompt-end snapshot
def test_a_snapshot_is_restorable_only_at_a_block_boundary():
    mode = server_mode.PersistentDecodeMode()
    assert [position for position in range(13) if mode.restorable(position)] == [0, 4, 8, 12]


@pytest.mark.parametrize(("persistent", "prompt_tokens", "plan"), [
    (None, 7, "snapshot"), (None, 8, "snapshot"), ("mode", 8, "snapshot"), ("mode", 7, "reset"), ("mode", 6, "reset"), ("mode", 12, "snapshot")])
def test_the_session_restores_a_snapshot_on_a_persistent_chain_only_where_the_mode_allows(persistent, prompt_tokens, plan):
    mode = None if persistent is None else server_mode.PersistentDecodeMode()
    chain = types.SimpleNamespace(persistent=mode, allocated_context=32768, capture_prompt_snapshot=lambda position: None)
    chat = session.Qwen38ChatSession(chain, template=None)
    assert chat.persistent is mode
    ids = tuple(range(100, 100 + prompt_tokens))
    chat.snapshot = session.Qwen38PromptSnapshot(ids, None, "chunked", ())
    chat.committed = [1, 2, 3]  # another conversation since: the prompt does not extend what is committed
    assert chat.reusable_prefix([*ids, 5, 6]) == ((prompt_tokens, "snapshot") if plan == "snapshot" else (0, "reset"))
    # continuing what the device holds is never a restore: the launch's own state is live
    chat.committed = list(ids)
    assert chat.reusable_prefix([*ids, 5, 6]) == (prompt_tokens, "extends")
