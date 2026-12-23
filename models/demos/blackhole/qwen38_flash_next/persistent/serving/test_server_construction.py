# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The server's construction without the resident experts (``--persistent-decode``), without a device.

Production's construction asks for the resident expert layout in several places; the persistent decode cannot have it
(SERVING.md section 3.5). These tests pin each place: the preparation, the CPU admission that makes it, the chain's
open and close, the agreement between the preparation and the chain, the server's flag and the launcher's.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import os
import subprocess
import textwrap
import types
from pathlib import Path

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.qwen38_flash_next.persistent.serving import install, server_mode  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.tools import live_decode_diagnostic as ldd  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as server  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.tools import runtime_admission  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import Qwen38BF4ResidentSet, Qwen38BF4Streamer  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = MODEL_DIR.parents[3]
LAUNCHER = MODEL_DIR / "tools" / "run_qwen38_chat_server.sh"


# ------------------------------------------------------------------------------------------------ the preparation
def prepared(**changes):
    fields = dict(checkpoint=None, placement=None, mesh_contract=None, provenance=None, cache_roots=None, runtime_extension=Path("/x"),
                  runtime_sha256="0" * 64, tt_metal_sha="0" * 40, qsa_cache_capacity=32768)
    return ldd.Qwen38PreparedLiveDecodeDiagnostic(**{**fields, **changes})


def test_a_preparation_is_resident_unless_asked_and_names_its_residency():
    assert prepared().expert_residency == "resident" and prepared().runtime_profile == "resident-c32768"
    streamed = prepared(expert_residency="streamed")
    assert streamed.runtime_profile == "streamed-c32768"
    assert inspect.signature(ldd.prepare_live_decode_diagnostic).parameters["expert_residency"].default == "resident"


def test_a_preparation_refuses_an_unknown_residency_and_a_corpus_on_a_streamed_build():
    with pytest.raises(ValueError, match="expert_residency"):
        prepared(expert_residency="quartered")
    with pytest.raises(ValueError, match="CPU-staged BF4 corpus"):
        prepared(expert_residency="streamed", corpus=object())
    assert prepared(corpus=object()).corpus is not None  # the resident build still takes one


def test_prepare_refuses_both_before_it_reads_anything(tmp_path):
    arguments = dict(checkpoint_root=tmp_path / "absent", component_cache_root=tmp_path, routed_bf4_scratch_root=tmp_path,
                     model_io_cache_root=tmp_path, tt_metal_sha="0" * 40, runtime_extension=tmp_path / "absent.so", runtime_sha256="0" * 64,
                     allocated_context=32768, physical_ids=(0, 1, 2, 3))
    with pytest.raises(ValueError, match="expert_residency must be one of"):
        ldd.prepare_live_decode_diagnostic(**arguments, expert_residency="quartered")
    with pytest.raises(ValueError, match="CPU-staged BF4 corpus"):
        ldd.prepare_live_decode_diagnostic(**arguments, expert_residency="streamed", bf4_corpus_root=tmp_path, bf4_corpus_verification=tmp_path / "v.json")


@pytest.mark.parametrize(("flag", "residency"), [(None, "resident"), (False, "resident"), (True, "streamed")])
def test_the_cpu_admission_prepares_the_streamed_build_for_the_flag(monkeypatch, flag, residency):
    seen = {}
    monkeypatch.setattr(runtime_admission, "prepare_live_decode_diagnostic", lambda **kw: seen.update(kw) or "prepared")
    monkeypatch.setattr(runtime_admission, "load_retained_cpu_token_oracle", lambda path: "oracle")
    args = argparse.Namespace(checkpoint="c", component_cache_root="a", routed_bf4_scratch_root="b", model_io_cache_root="m", allocated_context=32768)
    if flag is not None:
        args.persistent_decode = flag
    identity = {"tt_metal_sha": "0" * 40, "extension": "/x", "extension_sha256": "0" * 64}
    profile = types.SimpleNamespace(route=(0, 1, 2, 3), lane="test")
    assert runtime_admission.prepare_cpu(args, marker=lambda phase: None, hardware_profile=profile, identity=identity) == ("prepared", "oracle")
    assert seen["expert_residency"] == residency


# ------------------------------------------------------------------------------------------------ the chain
def builder(residency: str, owner):
    return types.SimpleNamespace(expert_streamer=owner, identity=types.SimpleNamespace(expert_residency=residency))


class Resident(Qwen38BF4ResidentSet):
    """The real resident owner's type with a load count, unbuilt: the check reads the type and the count."""

    def __init__(self, loaded: int):
        self.loaded = loaded

    cache_load_success_count = property(lambda self: self.loaded)


def streamer(loaded: int | None = None):
    owner = object.__new__(Qwen38BF4Streamer)  # the builder's single-slot streamer, unbuilt
    if loaded is not None:
        owner.cache_load_success_count = loaded
    return owner


def test_every_other_chain_still_needs_all_48_resident_pairs():
    session.require_expert_residency(builder("resident", Resident(48)), persistent=False)
    with pytest.raises(session.Qwen38ChatChainError, match="resident expert pairs loaded 47, expected 48"):
        session.require_expert_residency(builder("resident", Resident(47)), persistent=False)
    with pytest.raises(session.Qwen38ChatChainError, match="built with streamed experts"):
        session.require_expert_residency(builder("streamed", streamer()), persistent=False)


def test_the_persistent_chain_needs_a_streamed_build_with_no_pair_loaded():
    session.require_expert_residency(builder("streamed", streamer()), persistent=True)
    for bad in (builder("resident", Resident(48)), builder("streamed", Resident(0)),
                builder("streamed", streamer(loaded=3))):
        with pytest.raises(session.Qwen38ChatChainError, match="streamed expert residency and no resident pair"):
            session.require_expert_residency(bad, persistent=True)


def test_open_checks_the_residency_for_its_mode_right_after_the_build():
    tree = ast.parse(textwrap.dedent(inspect.getsource(session.Qwen38TracedChain.open)))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "require_expert_residency"]
    assert [ast.unparse(node) for node in calls] == ["require_expert_residency(builder, persistent=persistent is not None)"]
    build = min(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "builder.build_target")
    state = min(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "model.allocate_generic_state")
    assert build < calls[0].lineno < state
    # the open's own load-count check is gone: the helper is the one place that decides
    assert "cache_load_success_count != resident_decode.EXPECTED_CACHE_LOADS" not in inspect.getsource(session.Qwen38TracedChain.open)


def make_chain(persistent, calls):
    model = types.SimpleNamespace(release_generic_state=lambda state: calls.append("release_generic_state"),
                                  release_generic_snapshot=lambda snapshot: calls.append("release_generic_snapshot"))
    components = types.SimpleNamespace(close_resident_experts=lambda: calls.append("close_resident_experts"))
    mesh = types.SimpleNamespace(set_program_cache_misses_allowed=lambda allowed: calls.append(f"misses_allowed={allowed}"))
    return session.Qwen38TracedChain(
        construction=types.SimpleNamespace(builder=types.SimpleNamespace(mesh_device=mesh)),
        built_target=types.SimpleNamespace(model=model, components=components), state="state",
        prepared=types.SimpleNamespace(active=False), token_row_io="token-row", ple_row_mapper=None, head_trace_ids=[1, 2], tail_trace_ids=[3, 4],
        captures=[], trace_candidates=[], trace_token_rows=[], capture_ms=0.0, program_cache_entries=1, open_seconds=0.0, snapshot="snapshot",
        persistent=persistent)


@pytest.mark.parametrize("persistent", [None, object()])
def test_close_closes_the_resident_experts_only_when_the_chain_has_them(monkeypatch, persistent):
    calls: list[str] = []
    for name in ("synchronize_device", "release_trace", "deallocate"):
        monkeypatch.setattr(session.ttnn, name, lambda *args, _name=name, **kwargs: calls.append(_name))
    chain = make_chain(persistent, calls)
    chain.close()
    assert chain.closed and calls.count("release_trace") == 4 and "release_generic_state" in calls
    assert ("close_resident_experts" in calls) == (persistent is None)
    assert calls[-1] == "synchronize_device"  # the device is drained after the last release either way


def test_construct_chain_wants_the_preparation_and_the_mode_to_agree(monkeypatch):
    seen = {}
    monkeypatch.setattr(session, "construct_live_decode_diagnostic", lambda prepared_, **kw: "construction")
    monkeypatch.setattr(session.Qwen38TracedChain, "open", classmethod(lambda cls, built, **kw: seen.update(kw) or "chain"))
    mode = object()
    marker = lambda phase: None  # noqa: E731
    assert session.construct_chain(prepared(expert_residency="streamed"), object(), marker=marker, persistent=mode) == "chain"
    assert seen["persistent"] is mode
    assert session.construct_chain(prepared(), object(), marker=marker) == "chain" and seen["persistent"] is None
    with pytest.raises(session.Qwen38ChatChainError, match="go together"):
        session.construct_chain(prepared(expert_residency="streamed"), object(), marker=marker)
    with pytest.raises(session.Qwen38ChatChainError, match="go together"):
        session.construct_chain(prepared(), object(), marker=marker, persistent=mode)


# ------------------------------------------------------------------------------------------------ the mode object
def test_the_mode_installs_on_the_generic_body_with_the_position_on_the_device(monkeypatch):
    seen = {}
    built = types.SimpleNamespace(summary=lambda: {"launches": True})
    monkeypatch.setattr(install, "install", lambda model, state, **kw: seen.update(kw, model=model, state=state) or built)
    monkeypatch.setattr(server_mode, "require_launch_checkpoint", lambda builder: None)
    lines = []
    mode = server_mode.PersistentDecodeMode(log=lines.append)
    assert mode.summary() == {"preset": "best", "vision": False, "qsa_position": "device", "expert_residency": "streamed", "probe": True, "installed": None}
    target = types.SimpleNamespace(model="model")
    build = types.SimpleNamespace(mesh_device="mesh", identity=types.SimpleNamespace(expert_residency="streamed"))
    mode.install_hook(build, target, "generic-state")
    assert callable(seen.pop("probe"))
    assert seen == {"model": "model", "state": "generic-state", "preset": "best", "qsa_position": "device", "body": "generic", "mesh": "mesh",
                    "log": lines.append}
    assert mode.installed is built and mode.summary()["installed"] == {"launches": True}
    with pytest.raises(RuntimeError, match="already installed"):
        mode.install_hook(build, target, "generic-state")


def test_the_mode_refuses_a_resident_build_and_an_unknown_preset_or_position(monkeypatch):
    monkeypatch.setattr(install, "install", lambda *a, **k: pytest.fail("must not install"))
    resident = types.SimpleNamespace(mesh_device="mesh", identity=types.SimpleNamespace(expert_residency="resident"))
    with pytest.raises(RuntimeError, match="streamed experts, got resident"):
        server_mode.PersistentDecodeMode().install_hook(resident, types.SimpleNamespace(model="model"), "state")
    with pytest.raises(install.OptionError):
        server_mode.PersistentDecodeMode(preset="fastest")
    with pytest.raises(install.OptionError):
        server_mode.PersistentDecodeMode(qsa_position="host")


# ------------------------------------------------------------------------------------------------ the server and the launcher
def test_the_server_takes_the_flag_and_it_is_off_by_default():
    parser = server._parser()
    action = next(action for action in parser._actions if "--persistent-decode" in action.option_strings)
    assert action.default is False and action.const is True


def test_main_opens_the_chain_with_the_mode_and_its_install_hook():
    tree = ast.parse(textwrap.dedent(inspect.getsource(server.main)))
    call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "construct_chain")
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
    assert keywords["persistent"] == "persistent_mode"
    assert keywords["install_hook"] == "None if persistent_mode is None else persistent_mode.install_hook"
    # the mode object exists before the CPU preparation, which reads the flag for the residency
    made = next(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "persistent_mode"
                and "PersistentDecodeMode" in ast.unparse(node.value))
    prepare = next(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "runtime_admission.prepare_cpu")
    assert made < prepare
    # production's server does not import the mode's module: the import sits under the flag
    assert "server_mode" not in {name for name in vars(server) if not name.startswith("__")}


STUB_PYTHON = f"""#!/usr/bin/env bash
if [[ "$1" == -c ]]; then printf '%s\\n' "{REPO_ROOT}/ttnn/ttnn/__init__.py"; exit 0; fi
printf 'arg=%s\\n' "$@"
"""


def launcher_args(tmp_path, *flags):
    if subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], stdout=subprocess.DEVNULL).returncode:
        pytest.skip("the launcher records the checkout's head: not a git checkout")
    stub = tmp_path / "python"
    stub.write_text(STUB_PYTHON)
    stub.chmod(0o755)
    (tmp_path / "checkpoint").mkdir(exist_ok=True)
    run = subprocess.run(
        ["bash", str(LAUNCHER), "--profile", "p150-line", "--checkpoint", str(tmp_path / "checkpoint"), "--cache-root", str(tmp_path / "cache"),
         "--python", str(stub), "--validate-only", *flags],
        cwd=tmp_path, env={**os.environ, "TT_METAL_HOME": str(REPO_ROOT)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    return run, [line[len("arg="):] for line in run.stdout.splitlines() if line.startswith("arg=")]


def test_the_launcher_passes_the_flag_and_leaves_it_out_by_default(tmp_path):
    run, args = launcher_args(tmp_path)
    assert run.returncode == 0, run.stderr
    assert "--persistent-decode" not in args
    run, args = launcher_args(tmp_path, "--persistent-decode")
    assert run.returncode == 0, run.stderr
    assert "--persistent-decode" in args
    help_text = subprocess.run(["bash", str(LAUNCHER), "--help"], capture_output=True, text=True, timeout=60).stderr
    assert "--persistent-decode" in help_text


def test_vision_uses_live_device_shift_and_restores_rings(monkeypatch):
    import contextlib
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import draft_room
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import prefill

    ns = types.SimpleNamespace
    events = []
    union = ns(qsa_defines=[("OTHER", "1")])
    built = ns(layer_route=ns(union=union))
    monkeypatch.setattr(install, "install", lambda *a, **kw: built)
    monkeypatch.setattr(server_mode, "require_launch_checkpoint", lambda builder: None)
    monkeypatch.setattr(prefill, "prepare", lambda builder: None)

    @contextlib.contextmanager
    def freed():
        events.append("free")
        try:
            yield
        finally:
            events.append("restore")

    room = ns(mesh="mesh", one=None, step=None, freed=freed)
    monkeypatch.setattr(prefill, "install", lambda *a, **kw: ns(room=room))
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: events.append("sync"))
    ops = ns(read_rings=lambda: events.append("save") or b"open block", write_rings=events.append)
    monkeypatch.setattr(draft_room, "TtnnRoomOps", lambda *args: ops)
    mode = server_mode.PersistentDecodeMode(vision=True, chunked=True)
    state = ns(position=ns(shift=ns(buffer_address=lambda: 512)))
    mode.install_hook(ns(mesh_device="mesh", identity=ns(expert_residency="streamed")), ns(model="model"), state)
    assert union.qsa_defines == [("OTHER", "1"), ("PD_ROPE_SHIFT", "512")]
    with pytest.raises(ValueError, match="image"):
        with mode.vision_workspace():
            raise ValueError("image")
    assert events == ["sync", "save", "free", "restore", b"open block"]
