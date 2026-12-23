"""Run a probe with its fabric connections logged and, for a bisection, given other links.

Every ttnn.setup_fabric_connection call is logged: the caller, the source and destination chip (FabricNodeId), forward or
backward (to the next chip of the line or the one before), the link, the worker core, the router channel and the semaphore
ids it returns (its arguments: the channel, then the core's semaphore ids).  A program whose connections put two on one
router of a chip (a router's worker channel takes one core) is reported as FABRIC SHARED and refused.

--links SPEC=F,B gives the connections made under SPEC forward link F and backward link B; SPEC is matched against
"path:function" of the four frames above the call, e.g. qsa_rows/op.py:program for the QSA rows probe's launch at R rows
(its one-row references, qsa_rows/op.py:one_program, keep theirs).  Print and remap only: the probe runs as it would.

usage: rows_program_fabric_wrap.py [--links SPEC=F,B ...] [--log OUT.json] -- PROBE.py [PROBE ARGS...]
Exit: the probe's, or 6 on a shared router.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import runpy
import sys

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]  # under python -I, as the probes
import ttnn  # noqa: E402

LOG: list[dict] = []
SEEN: dict[int, dict] = {}  # id(program descriptor) -> {(chip, router): [(core, caller)]}
REMAP: list[tuple[str, int, int]] = []
_setup = ttnn.setup_fabric_connection


def chip(node) -> int:
    return int(re.search(r"D(\d+)", str(node)).group(1))


def logged(src, dst, link, desc, core):
    frames = inspect.stack()[1:5]
    where = [f"{f.filename}:{f.function}" for f in frames]
    forward = chip(dst) > chip(src)
    for spec, f, b in REMAP:
        if any(spec in w for w in where):
            link = f if forward else b
            break
    args = [int(v) for v in _setup(src, dst, link, desc, core)]
    caller = f"{frames[0].filename.split('/')[-2]}/{frames[0].filename.split('/')[-1]}:{frames[0].lineno}"
    rec = {"caller": caller, "src": chip(src), "dst": chip(dst), "direction": "forward" if forward else "backward", "link": int(link),
           "core": [int(core.x), int(core.y)], "router": args[0], "semaphores": args[1:]}
    LOG.append(rec)
    print(f"FABRIC {caller}: chip D{rec['src']} -> D{rec['dst']} {rec['direction']} link {rec['link']}, core {tuple(rec['core'])}, "
          f"router channel {rec['router']}, semaphores {rec['semaphores']}", flush=True)
    users = SEEN.setdefault(id(desc), {}).setdefault((rec["src"], rec["router"]), [])
    users.append((tuple(rec["core"]), caller))
    if len(users) > 1:
        print(f"FABRIC SHARED: chip D{rec['src']} router channel {rec['router']} taken by {users} in one program", flush=True)
        sys.exit(6)
    return args


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit(__doc__)
    cut = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", action="append", default=[])
    ap.add_argument("--log", default="")
    a = ap.parse_args(argv[:cut])
    for spec in a.links:
        key, fb = spec.rsplit("=", 1)
        f, b = (int(v) for v in fb.split(","))
        REMAP.append((key, f, b))
    probe = argv[cut + 1]
    ttnn.setup_fabric_connection = logged
    sys.argv = [probe] + argv[cut + 2 :]
    code = 0
    try:
        runpy.run_path(probe, run_name="__main__")
    except SystemExit as e:
        code = e.code
    finally:
        if a.log:
            with open(a.log, "w") as fh:
                json.dump(LOG, fh, indent=0)
    sys.exit(code)


if __name__ == "__main__":
    main()
