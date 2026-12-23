# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What the persistent mode refuses or turns off (SERVING.md section 5.2, S5), without a device: MTP, the chunked
prefill, prefill slabs, the snapshot cache, lanes and vision, in the server and in the launcher."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.qwen38_flash_next.persistent.serving import server_mode  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as server  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = MODEL_DIR.parents[3]
LAUNCHER = MODEL_DIR / "tools" / "run_qwen38_chat_server.sh"


def required_arguments() -> list[str]:
    """The server's required options, each with a placeholder path."""

    out = []
    for action in server._parser()._actions:
        if action.required:
            out += [action.option_strings[0], "/placeholder"]
    return out


def parse(*flags: str):
    return server._parser().parse_args([*required_arguments(), "--persistent-decode", *flags])


# ------------------------------------------------------------------------------------------------ the server's limits
def test_the_chunked_prefill_is_kept_and_said():
    args = parse()
    assert args.prefill_mode == "chunked"  # the server's default
    notes = server_mode.apply_mode_limits(args)
    assert args.prefill_mode == "chunked"  # the chunk bodies run with the routed experts on the launches' banks
    assert len(notes) == 2 and "expert_rows" in notes[0] and "block boundary" in notes[0]
    assert notes[1].startswith("vision is off") and "text only" in notes[1]


def test_an_explicit_teacher_forced_prefill_needs_no_note():
    args = parse("--prefill-mode", "teacher_forced")
    notes = server_mode.apply_mode_limits(args)
    assert args.prefill_mode == "teacher_forced" and len(notes) == 1 and notes[0].startswith("vision is off")


@pytest.mark.parametrize(("flags", "named"), [
    (("--mtp", "4"), "--mtp"),
    (("--prefill-slab", "2048"), "--prefill-slab"),
    (("--prefill-tail-slabs", "256,512"), "--prefill-tail-slabs"),
    (("--snapshot-cache-gb", "64"), "--snapshot-cache-gb"),
    (("--snapshot-cache-reserve-gb", "1"), "--snapshot-cache-reserve-gb"),
    (("--lanes", "4"), "--lanes"),
    (("--lanes-prefix-reuse",), "--lanes-prefix-reuse"),
    (("--lanes-conversations", "8"), "--lanes-conversations"),
    (("--serve-device-socket", "/tmp/device.sock"), "--serve-device-socket"),
    (("--bf4-corpus", "/corpus"), "--bf4-corpus"),
])
def test_what_was_asked_for_by_name_is_refused_with_its_reason(flags, named):
    args = parse(*flags)
    before = dict(vars(args))
    with pytest.raises(server_mode.ModeLimitError) as refused:
        server_mode.apply_mode_limits(args)
    message = str(refused.value)
    assert message.startswith("--persistent-decode does not combine with: ") and named in message
    assert vars(args) == before  # refused, not adjusted


def test_every_refusal_is_listed_at_once():
    args = parse("--mtp", "4", "--prefill-slab", "2048", "--snapshot-cache-gb", "64", "--lanes", "2", "--bf4-corpus", "/corpus")
    with pytest.raises(server_mode.ModeLimitError) as refused:
        server_mode.apply_mode_limits(args)
    message = str(refused.value)
    for named in ("--mtp", "--prefill-slab", "--snapshot-cache-gb", "--lanes", "--bf4-corpus"):
        assert named in message
    assert message.count(";") == 4


def test_main_refuses_before_it_checks_or_opens_anything(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["qwen38_chat_server.py", *required_arguments(), "--persistent-decode", "--mtp", "4", "--lanes", "2"])
    monkeypatch.setattr(server.hardware_profiles, "resolve_hardware_profile", lambda name: pytest.fail("the refusal comes first"))
    with pytest.raises(SystemExit) as stopped:
        server.main()
    assert "--persistent-decode does not combine with: --mtp" in str(stopped.value) and "--lanes" in str(stopped.value)


def test_main_applies_the_limits_first_and_only_under_the_flag():
    tree = ast.parse(textwrap.dedent(inspect.getsource(server.main)))
    limits = next(node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "persistent_server_mode.apply_mode_limits")
    first_check = min(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Attribute) and ast.unparse(node) == "args.prefill_tail_slabs")
    long_chunks = next(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "args.long_chunks")
    assert limits.lineno < first_check < long_chunks  # the prefill mode is settled before anything derives from it
    guard = next(node for node in ast.walk(tree) if isinstance(node, ast.If) and ast.unparse(node.test) == "args.persistent_decode")
    assert guard.lineno < limits.lineno < guard.end_lineno


# ------------------------------------------------------------------------------------------------ vision
def test_an_image_request_is_refused_with_the_modes_reason():
    refusal = server.Qwen38ChatHTTPServer.vision_refusal
    assert refusal(types.SimpleNamespace(vision=None, vision_off_reason=server_mode.VISION_OFF), ["image"]) == server_mode.VISION_OFF
    assert "--persistent-decode" in server_mode.VISION_OFF and "text only" in server_mode.VISION_OFF
    # the served default's refusal is what it was, with or without the attribute
    assert refusal(types.SimpleNamespace(vision=None, vision_off_reason=None), ["image"]) == "the vision tower is not resident in this process"
    assert refusal(types.SimpleNamespace(vision=None), ["image"]) == "the vision tower is not resident in this process"


def test_the_tower_is_opt_in_in_persistent_mode():
    tree = ast.parse(textwrap.dedent(inspect.getsource(server.main)))
    composed = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node) == "compose_warm_hooks(warm_hook, vision_warm_hook)"]
    assert len(composed) == 1
    guard = next(node for node in ast.walk(tree) if isinstance(node, ast.If) and ast.unparse(node.test) == "persistent_mode is None or persistent_mode.vision"
                 and node.lineno < composed[0].lineno <= node.end_lineno)
    in_mode = ast.unparse(ast.Module(body=guard.orelse, type_ignores=[]))
    assert "persistent_server_mode.VISION_OFF" in in_mode and "server.vision_off_reason" in in_mode and "summary['vision']" in in_mode


# ------------------------------------------------------------------------------------------------ the session
def test_a_chain_without_the_chunk_trace_prefills_through_the_decode_step_and_refuses_a_chunked_request():
    chain = types.SimpleNamespace(allocated_context=32768, chunk_trace_id=None, persistent=server_mode.PersistentDecodeMode())
    chat = session.Qwen38ChatSession(chain, template=None, prefill_mode="teacher_forced")
    assert chat.prefill_mode == "teacher_forced" and not chat.chunk_trace_available and chat.mtp is None
    with pytest.raises(session.Qwen38ChatRequestError, match="did not capture the chunk trace"):
        chat.resolve_prefill_mode("chunked")
    assert chat.resolve_prefill_mode(None) == "teacher_forced"


# ------------------------------------------------------------------------------------------------ the launcher
STUB_PYTHON = f"""#!/usr/bin/env bash
if [[ "$1" == -c ]]; then printf '%s\\n' "{REPO_ROOT}/ttnn/ttnn/__init__.py"; exit 0; fi
printf 'arg=%s\\n' "$@"
"""


def launch(tmp_path, *flags):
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


def test_the_launcher_sets_the_teacher_forced_prefill_in_the_mode(tmp_path):
    run, args = launch(tmp_path, "--persistent-decode")
    assert run.returncode == 0, run.stderr
    assert "--persistent-decode" in args and args[args.index("--prefill-mode") + 1] == "teacher_forced"
    run, args = launch(tmp_path, "--persistent-decode", "--prefill-mode", "teacher_forced", "--no-sampling")
    assert run.returncode == 0 and args[args.index("--prefill-mode") + 1] == "teacher_forced" and "--sampling" not in args
    run, args = launch(tmp_path)  # without the flag the default prefill is the chunked one, as it was
    assert run.returncode == 0 and args[args.index("--prefill-mode") + 1] == "chunked"


@pytest.mark.parametrize(("flags", "named"), [
    (("--mtp", "4"), "--mtp"),
    (("--prefill-slab", "2048"), "--prefill-slab"),
    (("--prefill-slab", "2048", "--snapshot-cache-gb", "64"), "--prefill-slab"),
    (("--mtp", "4", "--lanes", "2"), "--mtp"),
    (("--bf4-corpus", "corpus", "--bf4-corpus-verification", "verification.json"), "--bf4-corpus"),
])
def test_the_launcher_refuses_what_the_mode_cannot_serve(tmp_path, flags, named):
    run, args = launch(tmp_path, "--persistent-decode", *flags)
    assert run.returncode == 2 and not args, run.stdout
    assert run.stderr.startswith("run_qwen38_chat_server: --persistent-decode") and named in run.stderr


def test_the_launcher_passes_an_explicit_chunked_prefill_in_the_mode(tmp_path):
    run, args = launch(tmp_path, "--persistent-decode", "--prefill-mode", "chunked", "--no-sampling")
    assert run.returncode == 0 and args[args.index("--prefill-mode") + 1] == "chunked" and "--persistent-decode" in args


def test_persistent_decode_keeps_sampling_off_the_hub_workspace():
    args = types.SimpleNamespace(sampling=True, device_sampler=None, mtp=None, persistent_decode=True)
    assert not server.effective_device_sampler(args)
    args.device_sampler = False
    assert not server.effective_device_sampler(args)
    args.device_sampler = True
    with pytest.raises(SystemExit, match="host sampler"):
        server.effective_device_sampler(args)
    args.persistent_decode = False
    args.device_sampler = None
    assert server.effective_device_sampler(args)

def test_persistent_vision_needs_chunked_prefill():
    args = parse()
    args.persistent_vision = True
    assert "resident tower admission" in server_mode.apply_mode_limits(args)[1]
    args.prefill_mode = "teacher_forced"
    with pytest.raises(server_mode.ModeLimitError, match="chunked"):
        server_mode.apply_mode_limits(args)
