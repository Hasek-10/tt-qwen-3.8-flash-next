# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Summaries for the load-timing scripts (standard library only).

summarize.py record LABEL STARTED READY_AT RUN_DIR PARALLEL_REPORT OUT_JSON
summarize.py table TIMING_DIR
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path


def _phases(run_dir: Path) -> dict[str, float]:
    phases: dict[str, float] = {}
    for line in (run_dir / "phase-markers.jsonl").read_text().splitlines():
        record = json.loads(line)
        phases.setdefault(record["phase"], datetime.fromisoformat(record["utc"].replace("Z", "+00:00")).timestamp())
    return phases


def record(label: str, started: str, ready_at: str, run_dir: str, report: str, out: str) -> None:
    phases = _phases(Path(run_dir))

    def span(first: str, last: str) -> float | None:
        return round(phases[last] - phases[first], 1) if first in phases and last in phases else None

    try:
        loads = [json.loads(line) for line in Path(report).read_text().splitlines() if line.strip()]
    except OSError:
        loads = []
    result = {
        "label": label,
        "run_dir": run_dir,
        "ready_s": round(float(ready_at) - float(started), 1),
        "target_build_s": span("before-chat-target-build", "after-chat-target-build"),
        "mtp_build_s": span("before-chat-mtp-build", "after-chat-mtp-build"),
        "parallel_load": loads,
    }
    Path(out).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"[{label}] READY {result['ready_s']} s, target build {result['target_build_s']} s, "
        f"MTP build {result['mtp_build_s']} s"
    )
    for load in loads:
        print(f"    workers {load.get('workers')}, lookahead {load.get('lookahead')}, parallel {load.get('parallel')}")
        print("    stage (seconds summed across threads; *_wall is wall clock)")
        for stage, numbers in load.get("stages", {}).items():
            gib = numbers["bytes"] / (1 << 30)
            print(f"      {stage:22} {numbers['seconds']:9.1f} s {gib:8.1f} GiB  x{numbers['count']}")


def table(timing_dir: str) -> None:
    rows = [json.loads(path.read_text()) for path in sorted(Path(timing_dir).glob("*.json"))]
    print(f"{'label':30} {'READY s':>8} {'target s':>9} {'MTP s':>7}")
    for row in rows:
        cells = ["-" if row.get(key) is None else row[key] for key in ("ready_s", "target_build_s", "mtp_build_s")]
        print(f"{row['label']:30} {cells[0]:>8} {cells[1]:>9} {cells[2]:>7}")


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    {"record": record, "table": table}[command](*arguments)
