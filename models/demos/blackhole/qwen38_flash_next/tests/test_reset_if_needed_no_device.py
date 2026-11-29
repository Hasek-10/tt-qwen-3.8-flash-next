"""reset_if_needed.py's decision and its tt-smi call, on fake run records (no device, no tt-smi)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess

import pytest

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "reset_if_needed.py"


def _load():
    spec = importlib.util.spec_from_file_location("reset_if_needed", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rin = _load()


def _run(root, stamp, pid, *, stopped=None, result=None, extra=()):
    path = root / "runs" / f"q38-chat-server-tt-quietbox-2-{stamp}-{pid}"
    (path / "tmp").mkdir(parents=True)
    if stopped is not None:
        (path / "STOPPED").write_text(json.dumps({"pid": pid, "utc": "2026-11-29T00:00:00Z", "status": stopped}))
    if result is not None:
        (path / "result.json").write_text(json.dumps(result))
    for name in extra:
        (path / name).write_text("{}")
    return path


CLEAN = {"status": "stopped", "error": None, "cleanup_errors": []}


class Runner:
    def __init__(self, returncode=0):
        self.calls = []
        self.returncode = returncode

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        return subprocess.CompletedProcess(argv, self.returncode)


def _main(root, *args, runner=None, proc_root=None, tmp_path=None):
    runner = runner or Runner()
    decision = (tmp_path or root) / "decision"
    argv = ["--cache-root", str(root), "--smi", "/fake/tt-smi", "--decision-file", str(decision), *args]
    code = rin.main(argv, runner=runner, proc_root=proc_root or (root / "no-proc"))
    return code, runner, decision.read_text().strip() if decision.exists() else None


def test_a_clean_stop_skips_the_reset(tmp_path):
    _run(tmp_path, "20261129T013703Z", 3550260, stopped="stopped", result=CLEAN, extra=("READY",))
    code, runner, decision = _main(tmp_path)
    assert (code, decision, runner.calls) == (0, "skip", [])


@pytest.mark.parametrize(
    "stopped, result, why",
    [
        (None, None, "no STOPPED"),
        ("fail", {"status": "fail", "error": "Device 0 init: failed to initialize FW!", "cleanup_errors": []}, "fail"),
        ("stopped", None, "no readable result.json"),
        ("stopped", {"status": "fail", "error": None, "cleanup_errors": []}, "result status"),
        ("stopped", {"status": "stopped", "error": "boom", "cleanup_errors": []}, "error"),
        ("stopped", {"status": "stopped", "error": None, "cleanup_errors": ["lanes_close: x"]}, "cleanup"),
    ],
)
def test_an_unclean_last_run_resets(tmp_path, stopped, result, why, capsys):
    _run(tmp_path, "20261129T000058Z", 3529511, stopped=stopped, result=result)
    code, runner, decision = _main(tmp_path)
    assert (code, decision) == (0, "reset")
    assert runner.calls == [["/fake/tt-smi", "-r"]]
    assert why in capsys.readouterr().out


def test_no_run_record_resets(tmp_path):
    code, runner, decision = _main(tmp_path)
    assert (code, decision, len(runner.calls)) == (0, "reset", 1)


def test_the_newest_run_decides(tmp_path):
    _run(tmp_path, "20261128T215358Z", 3501646, stopped="fail", result={"status": "fail", "error": "x"})
    _run(tmp_path, "20261129T013703Z", 3550260, stopped="stopped", result=CLEAN)
    assert _main(tmp_path)[2] == "skip"
    _run(tmp_path, "20261129T020000Z", 3560000)  # newer, killed: no STOPPED
    assert _main(tmp_path)[2] == "reset"


def test_names_that_are_not_run_records_are_ignored(tmp_path):
    _run(tmp_path, "20261129T013703Z", 3550260, stopped="stopped", result=CLEAN)
    (tmp_path / "runs" / "scratch").mkdir()
    (tmp_path / "runs" / "q38-chat-server-broken-name").mkdir()
    assert _main(tmp_path)[2] == "skip"


def test_modes(tmp_path):
    _run(tmp_path, "20261129T013703Z", 3550260, stopped="stopped", result=CLEAN)
    code, runner, decision = _main(tmp_path, "--mode", "always")
    assert (code, decision, len(runner.calls)) == (0, "reset", 1)
    _run(tmp_path, "20261129T020000Z", 3560000)
    code, runner, decision = _main(tmp_path, "--mode", "never")
    assert (code, decision, runner.calls) == (0, "skip", [])
    assert _main(tmp_path, "--mode", "sometimes")[0] == 3


def test_environment_defaults(monkeypatch):
    monkeypatch.delenv("Q38_RESET", raising=False)
    monkeypatch.delenv("Q38_NO_RESET", raising=False)
    assert rin.default_mode() == "auto"
    monkeypatch.setenv("Q38_RESET", "always")
    assert rin.default_mode() == "always"
    monkeypatch.setenv("Q38_NO_RESET", "1")
    assert rin.default_mode() == "never"


def test_dry_run_does_not_reset(tmp_path, capsys):
    code, runner, decision = _main(tmp_path, "--dry-run")
    assert (code, decision, runner.calls) == (0, "reset", [])
    assert "would reset" in capsys.readouterr().out


def test_a_failed_reset_is_reported(tmp_path):
    code, runner, decision = _main(tmp_path, runner=Runner(returncode=1))
    assert (code, decision, len(runner.calls)) == (1, "reset", 1)


def test_a_running_server_refuses(tmp_path):
    _run(tmp_path, "20261129T020000Z", 4242)  # no STOPPED yet
    proc = tmp_path / "proc" / "4242"
    proc.mkdir(parents=True)
    (proc / "cmdline").write_bytes(b"python\0models/.../tools/qwen38_chat_server.py\0--port\0008011\0")
    code, runner, decision = _main(tmp_path, proc_root=tmp_path / "proc")
    assert (code, decision, runner.calls) == (2, None, [])


def test_a_recycled_pid_is_not_a_running_server(tmp_path):
    _run(tmp_path, "20261129T020000Z", 4242)
    proc = tmp_path / "proc" / "4242"
    proc.mkdir(parents=True)
    (proc / "cmdline").write_bytes(b"/usr/bin/sleep\0100\0")
    code, runner, decision = _main(tmp_path, proc_root=tmp_path / "proc")
    assert (code, decision, len(runner.calls)) == (0, "reset", 1)


def test_it_runs_from_the_command_line_without_the_repository(tmp_path):
    _run(tmp_path, "20261129T013703Z", 3550260, stopped="stopped", result=CLEAN)
    out = subprocess.run(
        ["python3", "-I", str(TOOL), "--cache-root", str(tmp_path), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    assert "no reset" in out.stdout
