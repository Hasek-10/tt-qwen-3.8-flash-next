"""time_warm_start.fish's reset decision and its single retry, end to end against a fake launcher and a fake tt-smi.

No device: the fake launcher writes run records the way run_qwen38_chat_server.sh's server does (STOPPED, result.json,
READY, phase-markers.jsonl) and fails its first FAIL_UNTIL starts before READY; the fake tt-smi only logs its calls.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess

import pytest

PACKAGE = pathlib.Path(__file__).resolve().parents[1]
REL = pathlib.Path("models/demos/blackhole/qwen38_flash_next")

pytestmark = pytest.mark.skipif(shutil.which("fish") is None, reason="time_warm_start.fish needs fish")

FAKE_LAUNCHER = r"""#!/bin/bash
cache_root=""
while [ $# -gt 0 ]; do [ "$1" = --cache-root ] && cache_root=$2; shift; done
run=$cache_root/runs/q38-chat-server-tt-quietbox-2-$(date -u +%Y%m%dT%H%M%SZ)-$$
mkdir -p "$run/tmp"
n=$(( $(cat "$cache_root/attempts" 2>/dev/null || echo 0) + 1 )); echo $n > "$cache_root/attempts"
now() { date -u +%Y-%m-%dT%H:%M:%S.%6NZ; }
echo "{\"phase\": \"before-cpu-preparation\", \"utc\": \"$(now)\"}" > "$run/phase-markers.jsonl"
if [ "$n" -le "${FAIL_UNTIL:-0}" ]; then
    echo "{\"pid\": $$, \"utc\": \"$(now)\", \"status\": \"fail\"}" > "$run/STOPPED"
    echo '{"status": "fail", "error": "Device 0 init: failed to initialize FW!", "cleanup_errors": []}' > "$run/result.json"
    echo "fake launcher: failing start $n" >&2
    exit 1
fi
: > "${TT_PARALLEL_LOAD_REPORT:-/dev/null}"
echo "{\"phase\": \"chat-server-ready\", \"utc\": \"$(now)\"}" >> "$run/phase-markers.jsonl"
stop() {
    echo "{\"pid\": $$, \"utc\": \"$(now)\", \"status\": \"stopped\"}" > "$run/STOPPED"
    echo '{"status": "stopped", "error": null, "cleanup_errors": []}' > "$run/result.json"
    exit 0
}
trap stop TERM
echo '{}' > "$run/READY"
while true; do sleep 0.1; done
"""

FAKE_SMI = '#!/bin/bash\necho "$@" >> "$SMI_LOG"\n'


@pytest.fixture
def box(tmp_path):
    repo = tmp_path / "repo"
    tools = repo / REL / "tools"
    (tools / "load_timing").mkdir(parents=True)
    for name in ("time_warm_start.fish", "chips_free.py", "summarize.py"):
        shutil.copy(PACKAGE / "tools" / "load_timing" / name, tools / "load_timing" / name)
    shutil.copy(PACKAGE / "tools" / "reset_if_needed.py", tools / "reset_if_needed.py")
    launcher = tools / "run_qwen38_chat_server.sh"
    launcher.write_text(FAKE_LAUNCHER)
    launcher.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tt-smi").write_text(FAKE_SMI)
    (bin_dir / "tt-smi").chmod(0o755)
    cache = tmp_path / "cache"
    (cache / "runs").mkdir(parents=True)
    return {"tmp": tmp_path, "repo": repo, "cache": cache, "bin": bin_dir, "smi_log": tmp_path / "smi.log"}


def _previous_run(box, *, clean: bool):
    run = box["cache"] / "runs" / "q38-chat-server-tt-quietbox-2-20200101T000000Z-1"
    (run / "tmp").mkdir(parents=True)
    if clean:
        (run / "STOPPED").write_text(json.dumps({"pid": 1, "utc": "2020-01-01T00:00:00Z", "status": "stopped"}))
        (run / "result.json").write_text(json.dumps({"status": "stopped", "error": None, "cleanup_errors": []}))


def _start(box, label, *, fail_until=0, **env):
    environ = {
        "PATH": f"{box['bin']}:{os.environ['PATH']}",
        "HOME": str(box["tmp"]),
        "Q38_CACHE_ROOT": str(box["cache"]),
        "Q38_TIMING_DIR": str(box["tmp"] / "timing"),
        "Q38_CHECKPOINT": str(box["tmp"] / "checkpoint"),
        "Q38_NO_CHIP_CHECK": "1",
        "FAIL_UNTIL": str(fail_until),
        "SMI_LOG": str(box["smi_log"]),
        **env,
    }
    script = box["repo"] / REL / "tools" / "load_timing" / "time_warm_start.fish"
    done = subprocess.run(
        ["fish", str(script), label], cwd=box["repo"], env=environ, capture_output=True, text=True, timeout=120
    )
    decision_file = box["tmp"] / "timing" / f"{label}.reset-decision"
    decision = decision_file.read_text().strip() if decision_file.exists() else None
    resets = box["smi_log"].read_text().splitlines() if box["smi_log"].exists() else []
    return done, decision, resets


def test_after_a_clean_stop_there_is_no_reset(box):
    _previous_run(box, clean=True)
    done, decision, resets = _start(box, "clean")
    assert done.returncode == 0, done.stderr
    assert (decision, resets) == ("skip", [])
    assert "no reset" in done.stdout
    assert (box["tmp"] / "timing" / "clean.json").exists()


def test_after_an_unclean_run_it_resets(box):
    _previous_run(box, clean=False)
    done, decision, resets = _start(box, "unclean")
    assert done.returncode == 0, done.stderr
    assert (decision, resets) == ("reset", ["-r"])


def test_a_failed_start_without_a_reset_is_retried_once_after_a_reset(box):
    _previous_run(box, clean=True)
    done, decision, resets = _start(box, "retry", fail_until=1)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (decision, resets) == ("retried", ["-r"])
    assert "retrying once" in done.stderr
    assert (box["tmp"] / "timing" / "retry.log.no-reset-attempt").exists()
    assert (box["cache"] / "attempts").read_text().strip() == "2"


def test_a_start_that_fails_after_a_reset_is_not_retried(box):
    _previous_run(box, clean=False)
    done, decision, resets = _start(box, "noretry", fail_until=1)
    assert done.returncode == 1
    assert (decision, resets) == ("reset", ["-r"])
    assert (box["cache"] / "attempts").read_text().strip() == "1"


def test_never_means_never_even_when_the_start_fails(box):
    _previous_run(box, clean=True)
    done, decision, resets = _start(box, "never", fail_until=1, Q38_RESET="never")
    assert done.returncode == 1
    assert (decision, resets) == ("skip", [])
    assert (box["cache"] / "attempts").read_text().strip() == "1"


def test_always_resets_after_a_clean_stop(box):
    _previous_run(box, clean=True)
    done, decision, resets = _start(box, "always", Q38_RESET="always")
    assert done.returncode == 0, done.stderr
    assert (decision, resets) == ("reset", ["-r"])
