#!/usr/bin/env python3
"""Reset the Tenstorrent boards before a chat-server start only when the last start left them dirty.

``tt-smi -r`` costs about 43 s on the QuietBox 2: about 4 s of reset, then about 38 s while the Ethernet links
retrain.  The retraining is physical: with ``--eth_train_skip`` it only moves into the next server's topology
discovery (34.7 s there, 2026-11-29).  A server stopped with SIGTERM closes its mesh and leaves the boards ready for
the next one: a warm start of perf/startup-cuts reached READY in 92.2 s straight after a clean stop and in 91.2 s
after a reset, so skipping the reset saves the whole 43 s.

Policy (``--mode auto``, the default): read the newest run record under ``CACHE_ROOT/runs`` and reset unless that run
stopped cleanly, meaning STOPPED and result.json both say ``"status": "stopped"`` with no error and no cleanup errors.
A run killed mid-start leaves no STOPPED and a failed start says ``"fail"``; either one resets.  A device dirtied by
something that writes no run record here (a killed test, another runtime, a server on another cache root) is not seen:
that start fails at device init, its record says ``"fail"``, and the next start resets.  time_warm_start.fish retries
such a start once after a reset; the systemd unit restarts on failure.  ``--mode always`` resets every time (the old
behaviour) and ``--mode never`` never does.

Exit status: 0 the boards are ready (reset done, or not needed); 1 the reset failed; 2 the newest run's server is
still running; 3 bad arguments.  Prints one line saying what it decided and why.  Standard library only, so the
service can run it with the system python3 before anything else is loaded.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

RUN_PATTERN = re.compile(r"^q38-chat-server-.+-(\d{8}T\d{6}Z)-(\d+)$")
SERVER_MARK = "qwen38_chat_server"
MODES = ("auto", "always", "never")


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def newest_run(runs_root: Path) -> Path | None:
    """The most recently started run directory, by the start time in its name (then mtime)."""

    try:
        candidates = [p for p in runs_root.iterdir() if p.is_dir() and RUN_PATTERN.match(p.name)]
    except FileNotFoundError:
        return None

    def order(path: Path):
        match = RUN_PATTERN.match(path.name)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        return (match.group(1), mtime)

    return max(candidates, key=order, default=None)


def run_pid(run: Path) -> int | None:
    match = RUN_PATTERN.match(run.name)
    return int(match.group(2)) if match else None


def server_running(pid: int | None, proc_root: Path = Path("/proc")) -> bool:
    """True when ``pid`` is alive and is a qwen38 chat server (a recycled pid running something else is not)."""

    if pid is None:
        return False
    try:
        cmdline = (proc_root / str(pid) / "cmdline").read_bytes()
    except OSError:
        return False
    return SERVER_MARK.encode() in cmdline


def assess(run: Path | None) -> tuple[bool, str]:
    """(clean, reason) for the newest run record."""

    if run is None:
        return False, "no previous run record"
    stopped = _read_json(run / "STOPPED")
    if stopped is None:
        return False, f"{run.name} has no STOPPED record (killed, or never got that far)"
    if stopped.get("status") != "stopped":
        return False, f"{run.name} stopped with status {stopped.get('status')!r}"
    result = _read_json(run / "result.json")
    if result is None:
        return False, f"{run.name} has no readable result.json"
    if result.get("status") != "stopped":
        return False, f"{run.name} result status {result.get('status')!r}"
    if result.get("error"):
        first = str(result["error"]).splitlines()[0][:160]
        return False, f"{run.name} recorded an error: {first}"
    if result.get("cleanup_errors"):
        return False, f"{run.name} recorded {len(result['cleanup_errors'])} cleanup error(s)"
    return True, f"{run.name} stopped cleanly at {stopped.get('utc', '?')}"


def default_smi() -> str | None:
    found = shutil.which("tt-smi")
    if found:
        return found
    venv = Path.home() / ".tenstorrent-venv" / "bin" / "tt-smi"
    return str(venv) if os.access(venv, os.X_OK) else None


def default_mode(environ=os.environ) -> str:
    if environ.get("Q38_NO_RESET"):
        return "never"
    return environ.get("Q38_RESET", "auto") or "auto"


def main(argv: list[str] | None = None, *, runner=subprocess.run, proc_root: Path = Path("/proc")) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-root", type=Path, default=Path(os.environ.get("Q38_CACHE_ROOT", "/data/qwen38-cache")))
    parser.add_argument("--mode", default=default_mode(), help="auto (default; env Q38_RESET), always, never")
    parser.add_argument("--smi", default=None, help="tt-smi to run (default: on PATH, else ~/.tenstorrent-venv)")
    parser.add_argument("--log", type=Path, default=None, help="append tt-smi's output here")
    parser.add_argument("--decision-file", type=Path, default=None, help="write 'reset' or 'skip' here")
    parser.add_argument("--dry-run", action="store_true", help="decide and print, but do not reset")
    parser.add_argument(
        "--exited-pid",
        type=int,
        default=None,
        help="a pid whose server has exited (tools/reset_retry.sh passes its own): a run record named for it is not live",
    )
    args = parser.parse_args(argv)
    if args.mode not in MODES:
        print(f"reset_if_needed: unknown mode {args.mode!r} (expected one of {', '.join(MODES)})", file=sys.stderr)
        return 3

    run = newest_run(args.cache_root / "runs")
    if (
        run is not None
        and _read_json(run / "STOPPED") is None
        and run_pid(run) != args.exited_pid
        and server_running(run_pid(run), proc_root)
    ):
        print(
            f"reset_if_needed: {run.name}'s server (pid {run_pid(run)}) is still running; stop it first",
            file=sys.stderr,
        )
        return 2
    clean, reason = assess(run)
    if args.mode == "never":
        decision, why = "skip", f"mode never ({reason})"
    elif args.mode == "always":
        decision, why = "reset", f"mode always ({reason})"
    else:
        decision, why = ("skip", reason) if clean else ("reset", reason)
    if args.decision_file is not None:
        args.decision_file.write_text(decision + "\n", encoding="utf-8")
    if decision == "skip":
        print(f"reset_if_needed: no reset: {why}")
        return 0
    if args.dry_run:
        print(f"reset_if_needed: would reset: {why}")
        return 0
    smi = args.smi or default_smi()
    if not smi:
        print("reset_if_needed: tt-smi not found (pass --smi, or --mode never)", file=sys.stderr)
        return 1
    print(f"reset_if_needed: resetting ({smi} -r): {why}", flush=True)
    started = time.monotonic()
    if args.log is not None:
        with open(args.log, "a", encoding="utf-8") as log:
            completed = runner([smi, "-r"], stdout=log, stderr=subprocess.STDOUT, check=False)
    else:
        completed = runner([smi, "-r"], check=False)
    if completed.returncode != 0:
        print(f"reset_if_needed: {smi} -r failed with exit status {completed.returncode}", file=sys.stderr)
        return 1
    print(f"reset_if_needed: reset done in {time.monotonic() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
