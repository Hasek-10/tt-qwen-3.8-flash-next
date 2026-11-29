# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""tools/reset_retry.sh: one reset and one more start after a start whose reset was skipped fails before READY.

No device: a fake server writes run records the way the chat server does and fails its first FAIL_UNTIL starts
before READY (without a STOPPED record, as the device-1 power-state failure does); the real reset_if_needed.py runs
against a fake tt-smi that only logs its calls.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

import pytest

TOOLS = pathlib.Path(__file__).resolve().parents[1] / "tools"

FAKE_SERVER = r"""#!/bin/bash
# Called as: fake_server --evidence RUN_DIR
evidence=""
while [ $# -gt 0 ]; do [ "$1" = --evidence ] && evidence=$2; shift; done
mkdir -p "$evidence"
n=$(( $(cat "$CACHE_ROOT/attempts" 2>/dev/null || echo 0) + 1 )); echo $n > "$CACHE_ROOT/attempts"
echo "$evidence" >> "$CACHE_ROOT/evidence"
if [ "$n" -le "${FAIL_UNTIL:-0}" ]; then
    if [ -n "${FAIL_AFTER_READY:-}" ]; then echo '{}' > "$evidence/READY"; fi
    echo "fake server: NOC0 is hung on PCIe device ID 1." >&2
    exit 1
fi
stop() {
    echo '{"status": "stopped"}' > "$evidence/STOPPED"
    echo '{"status": "stopped", "error": null, "cleanup_errors": []}' > "$evidence/result.json"
    echo "$1" >> "$CACHE_ROOT/signals"
    exit 0
}
trap 'stop TERM' TERM
trap 'stop INT' INT
echo '{}' > "$evidence/READY"
while true; do sleep 0.05; done
"""


@pytest.fixture
def box(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("reset_retry.sh", "reset_if_needed.py"):
        shutil.copy(TOOLS / name, tools / name)
    server = tmp_path / "fake_server"
    server.write_text(FAKE_SERVER)
    server.chmod(0o755)
    smi = tmp_path / "tt-smi"
    smi.write_text('#!/bin/bash\necho "$@" >> "$SMI_LOG"\n')
    smi.chmod(0o755)
    cache = tmp_path / "cache"
    (cache / "runs").mkdir(parents=True)
    return tmp_path, tools, server, smi, cache


def _start(box, *, decision: str | None, fail_until: int, age: float = 0.0, extra_env=None):
    tmp_path, tools, server, smi, cache = box
    if decision is not None:
        decision_file = cache / "runs" / ".reset-decision"
        decision_file.write_text(decision + "\n")
        if age:
            past = time.time() - age
            os.utime(decision_file, (past, past))
    # Named for a pid that cannot exist (above the kernel's pid_max limit): the helper's live-server check reads the
    # named pid's command line, and a test runner's may name the server's test files.  (In service the run is named for
    # the wrapper's own pid, which --exited-pid covers; see the helper test below.)
    run_dir = cache / "runs" / "q38-chat-server-tt-quietbox-2-20261129T120000Z-4194305"
    env = {
        **os.environ,
        "CACHE_ROOT": str(cache),
        "FAIL_UNTIL": str(fail_until),
        "SMI_LOG": str(tmp_path / "smi.log"),
        "QWEN38_RESET_SMI": str(smi),
        **(extra_env or {}),
    }
    process = subprocess.Popen(
        ["bash", str(tools / "reset_retry.sh"), str(run_dir), str(cache), str(server), "--evidence", str(run_dir)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return process, run_dir


def _wait_ready(cache, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        lines = (cache / "evidence").read_text().split() if (cache / "evidence").exists() else []
        if lines and (pathlib.Path(lines[-1]) / "READY").exists():
            return pathlib.Path(lines[-1])
        time.sleep(0.05)
    raise AssertionError("no attempt reached READY")


def _stop(process, sig=signal.SIGTERM):
    process.send_signal(sig)
    out, err = process.communicate(timeout=20)
    return process.returncode, out, err


def test_a_failure_after_a_skipped_reset_resets_and_starts_once_more_in_a_new_run(box) -> None:
    tmp_path, _, _, _, cache = box
    process, run_dir = _start(box, decision="skip", fail_until=1)
    ready = _wait_ready(cache)
    status, _, err = _stop(process)
    assert status == 0, err
    assert (tmp_path / "smi.log").read_text().split() == ["-r"]
    assert ready != run_dir and ready.parent == run_dir.parent and ready.name.endswith(f"-{process.pid}")
    assert ready.name.startswith("q38-chat-server-tt-quietbox-2-")
    assert (cache / "attempts").read_text().strip() == "2" and (cache / "signals").read_text().split() == ["TERM"]
    assert "resetting the boards and starting once more" in err


@pytest.mark.parametrize(
    "decision, age, extra",
    (
        ("reset", 0.0, {}),  # the unit's helper already reset: a failure is not this mode's
        (None, 0.0, {}),  # no decision for this start
        ("skip", 3600.0, {}),  # a decision from an earlier start
        ("skip", 0.0, {"FAIL_AFTER_READY": "1"}),  # it reached READY first: not a start the reset is for
    ),
)
def test_other_failures_exit_with_the_servers_status(box, decision, age, extra) -> None:
    tmp_path, _, _, _, cache = box
    process, _ = _start(box, decision=decision, fail_until=1, age=age, extra_env=extra)
    status = process.wait(timeout=20)
    assert status == 1
    assert not (tmp_path / "smi.log").exists() and (cache / "attempts").read_text().strip() == "1"


def test_a_stop_is_forwarded_once_and_never_retried(box) -> None:
    tmp_path, _, _, _, cache = box
    process, run_dir = _start(box, decision="skip", fail_until=0)
    assert _wait_ready(cache) == run_dir
    status, _, _ = _stop(process, signal.SIGINT)
    assert status == 0 and (cache / "signals").read_text().split() == ["TERM"]  # SIGINT arrives as SIGTERM
    assert not (tmp_path / "smi.log").exists() and (cache / "attempts").read_text().strip() == "1"


def test_the_helper_does_not_mistake_the_wrapper_for_a_live_server(tmp_path) -> None:
    """The failed start's run directory is named for the wrapper's pid, alive and naming the server in its arguments,
    with no STOPPED record: --exited-pid lets the reset run (without it the helper refuses with exit 2)."""

    sys.path.insert(0, str(TOOLS))
    try:
        import reset_if_needed
    finally:
        sys.path.pop(0)
    pid = 4242
    (tmp_path / "runs" / f"q38-chat-server-tt-quietbox-2-20261129T120000Z-{pid}").mkdir(parents=True)
    proc = tmp_path / "proc" / str(pid)
    proc.mkdir(parents=True)
    (proc / "cmdline").write_bytes(b"bash\0reset_retry.sh\0python\0tools/qwen38_chat_server.py\0")
    calls = []

    def runner(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    common = ["--cache-root", str(tmp_path), "--mode", "always", "--smi", "tt-smi"]
    assert reset_if_needed.main(common, runner=runner, proc_root=tmp_path / "proc") == 2 and calls == []
    assert reset_if_needed.main(common + ["--exited-pid", str(pid)], runner=runner, proc_root=tmp_path / "proc") == 0
    assert calls == [["tt-smi", "-r"]]


def test_the_launcher_execs_the_wrapper_only_when_asked() -> None:
    source = (TOOLS / "run_qwen38_chat_server.sh").read_text(encoding="utf-8")
    tail = source[source.index('if [[ "${QWEN38_LAUNCHER_RESET_RETRY:-}" == 1 ]]; then') :]
    assert 'exec "$HERE/reset_retry.sh" "$run_dir" "$cache_root" "$python" "$SERVER" "${args[@]}"' in tail
    assert tail.rstrip().endswith('exec "$python" "$SERVER" "${args[@]}"')
    assert os.access(TOOLS / "reset_retry.sh", os.X_OK)
