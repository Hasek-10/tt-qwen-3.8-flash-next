"""Every route hub build gdn_rows_launch_probe can make at five rows, built on the mock cluster, with the kernel-config ring each
program takes (b1/config_ring.py).  The table it writes (ring5.json beside it) is what test_stage3.py's
``test_route_hub_builds_fit_at_five_rows`` checks: every build fits the 70,656-byte buffer or the probe refuses it.

Which builds.  The route hub's kernel group sets the ring's code and runtime arguments in every build of the table (its five
RISCs' binaries are 61.6 to 68.7 KB at five rows), and its code depends on the ROUTE_REDUCE bits it reads (union, x4, turn, h1,
one, group, join, link and two; it reads no w2 bit), on the finer stamps (fine) and on the rebased layout's offsets (rebase).
So the table has every combination of those at five rows: the issuer forms (none, turn, one, and one with group, join, link and
two as route_reduce.parse takes them), union, x4 and h1 each on or off, fine and rebase each on or off: 320 builds, 32 of which
the probe refuses (fine with two).  The other switches are the kept build's (s4+fused+lean+sender+ring+tile, w2, ids, links and
vhub) without rect: one rectangle has fewer runtime arguments than two, and the same binaries.  ``FORMS`` adds the head forms
and the rows program's options at two hub builds (``FORMS_AT``: one with two, one with fine), so that the test sees each of them
change no part of the ring but its own kernels' (their arguments and code stay under the route hub's).

usage: ring_builds.py OUT.json [--jobs 3] [--batch 24]   (under bin/offchip LANE: the mock cluster)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE / "gdn_rows_launch_probe.py"
ROWS = 5
ISSUERS = ("", "turn", "one", "one+group", "one+join", "one+group+join", "one+link", "one+join+link", "one+link+two", "one+join+link+two")
BITS = ("union", "x4", "h1")  # the other ROUTE_REDUCE bits the route hub reads
BASE = "s4+fused+lean+sender+ring+tile+w2+ids+links+vhub"
# the head forms and the rows program's options, each at two hub builds (FORMS_AT): their own kernels' parts of the ring
FORMS = ("scan+tile+w2+ids+links+vhub", "s2+fused+lean+sender+ring+tile+w2+ids+links+vhub", "s4+tile+w2+ids+links+vhub",
         "s4+fused+lean+sender+reader+ring+tile+w2+ids+links+vhub", "s4+fused+lean+sender+ring+d5+tile+w2+ids+links+vhub",
         "s4+fused+lean+sender+ring+w2", "s4+fused+lean+sender+ring+tile+w2+rect")
FORMS_AT = ("one+join+link+two+union+x4+h1+rebase", "one+join+link+union+x4+h1+rebase+fine")  # as hub_builds names them
SOURCES = ("b1/unified_kernels/route_hub.hpp", "b1/unified_kernels/route_reduce.hpp", "b1/unified_kernels/route_rows.hpp",
           "b1/fused_ops/gdn_rows/op.py", "b1/route_reduce.py")


def hub_builds() -> list:
    """Every route hub build of the table: (name, fine, two)."""

    out = []
    for issuer in ISSUERS:
        for k in range(1 << len(BITS)):
            for rebase in (False, True):
                for fine in (False, True):
                    toks = [BASE, issuer, *[b for i, b in enumerate(BITS) if k >> i & 1], "rebase" if rebase else "", "fine" if fine else ""]
                    out.append(("+".join(t for t in toks if t), fine, "two" in issuer.split("+")))
    return out


def form_builds() -> list:
    return [f"{form}+{at}" for at in FORMS_AT for form in FORMS]


def sources() -> dict:
    """md5 of the sources the route hub's code and the ring come from (persistent/-relative): the table is for these."""

    root = HERE.parent.parent
    return {s: hashlib.md5((root / s).read_bytes()).hexdigest() for s in SOURCES}


def batch(names: list, rows: int, log: Path) -> dict:
    """One probe process on the mock building ``names`` (the command line's build is the kept one) -> its ring JSON's rings."""

    cache = tempfile.mkdtemp(prefix="ringb-")
    out = Path(cache) / "rings.json"
    cmd = [sys.executable, "-I", str(PROBE), "--tokens", ",".join(str(t) for t in range(rows)), "--layer", "2", "--repeats", "1",
           "--head", "rows", "--split", "4", "--fused-carry", "--lean-gates", "--sender-gates", "--row-tile", "--reduce",
           "x4,w2,h1,one,join,link", "--union-ids", "--split-links", "--v-hub", "--ring-history", "--rebase-hub", "--alternate", "1",
           "--builds", ",".join(names), "--ring-out", str(out)]
    env = {**os.environ, "TT_METAL_CACHE": cache}
    with open(log, "w") as f:
        rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    rings = json.loads(out.read_text())["rings"] if out.is_file() else None
    subprocess.run(["rm", "-rf", cache], check=False)
    if rings is None:
        raise RuntimeError(f"the probe wrote no rings (exit {rc}; {log})")
    return {name: rings[f"{rows} rows, {name}"] for name in names}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=24)
    a = ap.parse_args(argv)
    names = [n for n, fine, two in hub_builds() if not (fine and two)] + form_builds()
    chunks = [names[k : k + a.batch] for k in range(0, len(names), a.batch)]
    logs = Path(a.out).with_suffix(".logs")
    logs.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        parts = list(ex.map(lambda kc: batch(kc[1], ROWS, logs / f"batch{kc[0]}.log"), enumerate(chunks)))
    rings = {k: v for p in parts for k, v in p.items()}
    Path(a.out).write_text(json.dumps({"rows": ROWS, "sources": sources(), "rings": rings}, indent=1, sort_keys=True))
    over = [n for n, r in rings.items() if r["total"] > 69 * 1024]
    print(f"RINGBUILDS {len(rings)} builds at {ROWS} rows; the largest {max(r['total'] for r in rings.values())} B; over the buffer: "
          f"{over or 'none'}", flush=True)
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
