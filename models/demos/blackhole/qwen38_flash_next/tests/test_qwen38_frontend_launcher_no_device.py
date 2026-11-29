# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The two-process server's launchers without a device: ``run_qwen38_chat_server.sh --device-socket PATH`` starts the
lanes server as the device daemon (``--serve-device-socket``, the caller's relative path made absolute; refused
without ``--lanes``), and ``run_qwen38_chat_frontend.sh`` starts the front end from the repository root with its own
``q38-chat-frontend-*`` run directory (which ``tools/reset_if_needed.py`` never reads as a device run)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

MODEL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_DIR.parents[3]
SERVER_LAUNCHER = MODEL_DIR / "tools" / "run_qwen38_chat_server.sh"
FRONTEND_LAUNCHER = MODEL_DIR / "tools" / "run_qwen38_chat_frontend.sh"
STUB_PYTHON = f"""#!/usr/bin/env bash
if [[ "$1" == -c ]]; then printf '%s\\n' "{REPO_ROOT}/ttnn/ttnn/__init__.py"; exit 0; fi
printf 'cwd=%s\\n' "$PWD"
printf 'arg=%s\\n' "$@"
"""


def _run(launcher: Path, cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(launcher), *args],
        cwd=cwd,
        env={**os.environ, "TT_METAL_HOME": str(REPO_ROOT)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )


def _arguments(run: subprocess.CompletedProcess) -> list[str]:
    assert run.returncode == 0, run.stderr
    return [line[len("arg=") :] for line in run.stdout.splitlines() if line.startswith("arg=")]


@pytest.fixture
def stub(tmp_path) -> Path:
    if subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], stdout=subprocess.DEVNULL).returncode:
        pytest.skip("the launchers record the checkout's head: not a git checkout")
    python = tmp_path / "python"
    python.write_text(STUB_PYTHON)
    python.chmod(0o755)
    (tmp_path / "checkpoint").mkdir()
    return python


def test_the_server_launcher_starts_the_device_daemon_on_a_socket(tmp_path, stub) -> None:
    common = ("--profile", "qb2", "--checkpoint", "checkpoint", "--cache-root", "cache", "--python", str(stub))
    daemon = _arguments(
        _run(
            SERVER_LAUNCHER,
            tmp_path,
            *common,
            "--mtp",
            "4",
            "--lanes",
            "6",
            "--device-socket",
            "run/d.sock",
            "--validate-only",
        )
    )
    assert daemon[daemon.index("--serve-device-socket") + 1] == str(tmp_path / "run" / "d.sock")
    assert daemon[daemon.index("--lanes") + 1] == "6"
    single = _arguments(_run(SERVER_LAUNCHER, tmp_path, *common, "--mtp", "4", "--lanes", "6", "--validate-only"))
    assert "--serve-device-socket" not in single
    refused = _run(SERVER_LAUNCHER, tmp_path, *common, "--mtp", "4", "--device-socket", "d.sock", "--validate-only")
    assert refused.returncode == 2 and "--device-socket needs --lanes" in refused.stderr and refused.stdout == ""


def test_the_frontend_launcher_runs_the_frontend_from_the_repository_root(tmp_path, stub) -> None:
    run = _run(
        FRONTEND_LAUNCHER,
        tmp_path,
        "--device-socket",
        "run/d.sock",
        "--checkpoint",
        "checkpoint",
        "--cache-root",
        "cache",
        "--port",
        "8012",
        "--allow-lan",
        "--host",
        "0.0.0.0",
        "--connect-timeout-seconds",
        "30",
        "--python",
        str(stub),
    )
    arguments = _arguments(run)
    assert run.stdout.splitlines()[0] == f"cwd={REPO_ROOT}"
    assert arguments[0].endswith("tools/qwen38_chat_frontend.py")
    flags = {"--allow-lan"}  # the value-less flags
    values, rest = {}, iter(arguments[1:])
    for argument in rest:
        values[argument] = True if argument in flags else next(rest)
    assert values["--device-socket"] == str(tmp_path / "run" / "d.sock")
    assert values["--checkpoint"] == str(tmp_path / "checkpoint")
    assert (values["--host"], values["--port"], values["--connect-timeout-seconds"]) == ("0.0.0.0", "8012", "30")
    assert values["--allow-lan"] is True
    evidence = Path(values["--evidence"])
    assert evidence.parent == tmp_path / "cache" / "runs" and evidence.is_dir()
    assert re.fullmatch(r"q38-chat-frontend-\d{8}T\d{6}Z-\d+", evidence.name)
    # the reset helper's run pattern (tools/reset_if_needed.py) never matches a front end's run
    assert not re.fullmatch(r"q38-chat-server-.+-(\d{8}T\d{6}Z)-(\d+)", evidence.name)
    missing = _run(FRONTEND_LAUNCHER, tmp_path, "--checkpoint", "checkpoint", "--cache-root", "cache")
    assert missing.returncode == 2 and missing.stdout == ""
