# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``run_test_server.sh`` without a device and without starting a server.

Every run here is either ``--dry-run`` (the checks, then the command printed) or goes through the real launcher to a
stand-in interpreter that prints what it was given. ``systemctl`` and ``sudo`` are stand-ins on the PATH, and the
device nodes are files in a temporary directory, so the script's two refusals can be provoked.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parents[1]
REPO_ROOT = MODEL_DIR.parents[3]
SCRIPT = HERE / "run_test_server.sh"
LAUNCHER = MODEL_DIR / "tools" / "run_qwen38_chat_server.sh"

STUB_PYTHON = f"""#!/usr/bin/env bash
if [[ "$1" == -c ]]; then printf '%s\\n' "{REPO_ROOT}/ttnn/ttnn/__init__.py"; exit 0; fi
printf 'arg=%s\\n' "$@"
for name in QWEN38_FUSED TT_METAL_HOME PYTHONPATH TT_METAL_MOCK_CLUSTER_DESC_PATH TT_VISIBLE_DEVICES TT_METAL_CACHE QWEN38_HARDWARE_MODE TTNN_CONFIG_OVERRIDES PD_SCRATCH; do
    printf 'env %s=%s\\n' "$name" "${{!name-<unset>}}"
done
"""


@pytest.fixture
def box(tmp_path):
    """A sandbox: stand-in systemctl, sudo and interpreter, a checkpoint directory, a device directory, a cache root."""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "systemctl").write_text('#!/usr/bin/env bash\n# is-active UNIT: the state named for that unit, or inactive\n'
                                       'if [[ "$1" == is-active ]]; then var="FAKE_STATE_${2//[^a-zA-Z0-9]/_}"; state=${!var:-inactive}; echo "$state"; '
                                       '[[ "$state" == active ]]; exit $?; fi\nexit 1\n')
    (bin_dir / "sudo").write_text("#!/usr/bin/env bash\nexit 1\n")  # no passwordless sudo here: the /proc scan decides
    (tmp_path / "python").write_text(STUB_PYTHON)
    for path in (bin_dir / "systemctl", bin_dir / "sudo", tmp_path / "python"):
        path.chmod(0o755)
    (tmp_path / "checkpoint").mkdir()
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "0").write_text("a device node's stand-in")
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "QWEN38_TEST_CACHE_ROOT": str(tmp_path / "cache"),
        "QWEN38_CHECKPOINT": str(tmp_path / "checkpoint"),
        "QWEN38_TEST_PYTHON": str(tmp_path / "python"),
        "QWEN38_TEST_DEVICE_GLOB": str(tmp_path / "dev" / "*"),
        "TT_METAL_MOCK_CLUSTER_DESC_PATH": "/a/lane/mock.yaml",  # a lane's environment must not leak into a real start
        "TT_METAL_HOME": "/some/other/checkout",
    }
    env.pop("QWEN38_TEST_BF4_CACHE", None)

    def run(*args, **extra):
        return subprocess.run(["bash", str(SCRIPT), *args], env={**env, **extra}, cwd=tmp_path, capture_output=True, text=True, timeout=120)

    run.tmp = tmp_path
    return run


def test_the_script_is_executable_and_has_its_launcher():
    assert os.access(SCRIPT, os.X_OK) and LAUNCHER.is_file()


def test_a_dry_run_prints_the_test_builds_command_and_starts_nothing(box):
    done = box("--dry-run")
    assert done.returncode == 0, done.stderr
    command = shlex.split(done.stdout.strip())
    assert command[0] == str(LAUNCHER)
    options = command[1:]
    expected = {"--profile": "qb2", "--host": "127.0.0.1", "--port": "8012", "--allocated-context": "32768",
                "--checkpoint": str(box.tmp / "checkpoint"), "--cache-root": str(box.tmp / "cache"), "--python": str(box.tmp / "python")}
    for flag, value in expected.items():
        assert options[options.index(flag) + 1] == value, flag
    assert "--persistent-decode" in options and options[-1] == "--no-sampling"
    for refused in ("--mtp", "--prefill-slab", "--snapshot-cache-gb", "--lanes"):
        assert refused not in options
    assert (box.tmp / "cache" / "caches").is_dir()
    assert "is empty: this start converts the 49 expert layers" in done.stderr  # the cache root's own BF4 cache, unfilled


def test_it_refuses_while_productions_unit_is_active(box):
    for state in ("active", "activating", "deactivating", "reloading"):
        refused = box("--dry-run", FAKE_STATE_qwen38_server_256k=state)
        assert refused.returncode == 2 and refused.stdout == ""
        assert f"the unit qwen38-server-256k is {state}" in refused.stderr and "stops no unit" in refused.stderr
    other = box("--dry-run", FAKE_STATE_qwen38_server="active")  # the six-lane production server holds the chips too
    assert other.returncode == 2 and "the unit qwen38-server is active" in other.stderr
    for state in ("inactive", "failed", "unknown"):
        assert box("--dry-run", FAKE_STATE_qwen38_server_256k=state).returncode == 0


def test_it_refuses_while_another_process_holds_a_device(box):
    with open(box.tmp / "dev" / "0") as node:
        holder = subprocess.Popen(["sleep", "60"], stdin=node)
        try:
            refused = box("--dry-run")
            assert refused.returncode == 2 and refused.stdout == ""
            assert "a process holds a Tenstorrent device" in refused.stderr and f" {holder.pid} (sleep 60" in refused.stderr
        finally:
            holder.kill()
            holder.wait()
    assert box("--dry-run").returncode == 0  # the holder is gone


def test_what_the_script_decides_is_not_an_option(box):
    for option in ("--port", "--host", "--allocated-context", "--profile", "--cache-root", "--checkpoint", "--python", "--persistent-decode"):
        refused = box("--dry-run", option, "x")
        assert refused.returncode == 2 and f"{option} is set by this script" in refused.stderr
    refused = box("--dry-run", QWEN38_TEST_CACHE_ROOT="/data/qwen38-cache")
    assert refused.returncode == 2 and "is production's" in refused.stderr


def test_launcher_options_pass_through_and_sampling_is_opt_in(box):
    done = box("--dry-run", "--with-sampling", "--acceptance", "--serve-seconds", "600")
    assert done.returncode == 0, done.stderr
    options = shlex.split(done.stdout.strip())
    assert "--no-sampling" not in options and options[-3:] == ["--acceptance", "--serve-seconds", "600"]


def test_an_existing_bf4_cache_can_be_linked(box):
    source = box.tmp / "experts"
    (source / "identity").mkdir(parents=True)
    (source / "identity" / "manifest.json").write_text("{}")
    done = box("--dry-run", QWEN38_TEST_BF4_CACHE=str(source))
    assert done.returncode == 0, done.stderr
    link = box.tmp / "cache" / "caches" / "bf4-experts"
    assert link.is_symlink() and link.resolve() == source.resolve()
    assert "linked the BF4 expert cache" in done.stderr and "is empty" not in done.stderr
    again = box("--dry-run", QWEN38_TEST_BF4_CACHE=str(box.tmp / "elsewhere"))  # the cache root has one now: left alone
    assert again.returncode == 0 and link.resolve() == source.resolve()


def test_through_the_real_launcher_the_server_gets_the_mode_and_a_clean_environment(box):
    if subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], stdout=subprocess.DEVNULL).returncode:
        pytest.skip("the launcher records the checkout's head: not a git checkout")
    done = box("--validate-only")  # the launcher's own no-device mode; the interpreter is the stand-in
    assert done.returncode == 0, done.stderr
    args = [line[4:] for line in done.stdout.splitlines() if line.startswith("arg=")]
    env = dict(line[4:].split("=", 1) for line in done.stdout.splitlines() if line.startswith("env "))
    assert args[0] == str(MODEL_DIR / "tools" / "qwen38_chat_server.py") and "--persistent-decode" in args and "--validate-only" in args
    assert args[args.index("--hardware-profile") + 1] == "tt-quietbox-2"
    assert (args[args.index("--port") + 1], args[args.index("--host") + 1], args[args.index("--allocated-context") + 1]) == ("8012", "127.0.0.1", "32768")
    assert args[args.index("--prefill-mode") + 1] == "teacher_forced" and "--sampling" not in args and "--mtp" not in args
    assert args[args.index("--stall-seconds") + 1] == "300"
    cache = box.tmp / "cache"
    assert Path(args[args.index("--component-cache-root") + 1]) == cache / "caches" / "c32768-tt-quietbox-2" / "components"
    assert Path(args[args.index("--routed-bf4-scratch-root") + 1]) == cache / "caches" / "bf4-experts"
    assert Path(args[args.index("--evidence") + 1]).is_relative_to(cache / "runs")
    # the validated build's fused switch; this checkout first on the path; nothing of a lane's environment
    assert env["QWEN38_FUSED"] == "final_mixer" and env["TT_METAL_HOME"] == str(REPO_ROOT)
    assert env["PYTHONPATH"].split(":")[:3] == [str(REPO_ROOT), f"{REPO_ROOT}/ttnn", f"{REPO_ROOT}/tools"]
    assert env["TT_METAL_MOCK_CLUSTER_DESC_PATH"] == "<unset>" and env["TT_VISIBLE_DEVICES"] == "0,1,2,3"
    assert env["TT_METAL_CACHE"] == str(cache / "jit-cache") and str(cache) in env["TTNN_CONFIG_OVERRIDES"]
    assert env["PD_SCRATCH"] == str(cache / "scratch") and (cache / "scratch").is_dir()
