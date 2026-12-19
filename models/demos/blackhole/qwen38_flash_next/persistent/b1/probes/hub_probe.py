"""Stage 3's chip probe for the hub blocks (lane 4; written, not yet run): the whole model's decode with every launch's hub
kernels replaced by the RouteHub and QsaHub blocks, against today's, bit for bit.

Every GDN layer's launch (b1/fused_ops/gdn_route) and every QSA layer's launch (b1/fused_ops/attention_route) is built by those
ops' ``program``.  This probe swaps that function for b1/fused_ops/stage3_hubs's ``gdn_program`` / ``attention_program``, which
build the same program with only the hub cores' kernels replaced, then runs full.py unchanged.  Run it three times on the same
command and compare the saved arrays:

    today   the ops' own programs (the reference)
    blocks  the blocks built for each launch's own variant (has = on = the launch's flags: the code a launch runs is today's, moved)
    all     the blocks built with every variant (has = every flag but F_SIGNAL, on = 0): the stage-3 build, each variant a runtime
            branch on the step's flags word

    hub_probe.py run MODE OUT [full.py arguments]    one decode, writes OUT/<path>.npz (full.py's) and OUT/hub_probe.json
    hub_probe.py compare A B                         A/hybrid.npz against B/hybrid.npz: ids, logits, hidden, final, every layer

Pass with --observe so every layer's residual is saved: a difference then names its first layer and token.  The comparison is on
bit patterns (float32 viewed as uint32); "moved" checks that the reference is not trivially equal (the residual changes from layer
to layer, and the launches really were replaced: OUT/hub_probe.json counts them).
"""

from __future__ import annotations

import atexit
import json
import os
import sys
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v] + ([os.environ["R"]] if "R" in os.environ else [])

MODES = ("today", "blocks", "all")


def install(mode: str) -> dict:
    """Replace the fused ops' ``program`` for this process; -> the launch counters (filled as the decode runs)."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.attention_route import op as aop
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_route import op as gop
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop

    count = {"mode": mode, "gdn": 0, "attention": 0, "gdn_variants": {}, "attention_variants": {}}
    if mode == "today":
        return count
    kw = {} if mode == "blocks" else {"has": hop.F_ALL & ~hop.F_SIGNAL, "on": 0}

    def note(kind, r):
        key = str(hop.route_flags(dict(r.hub_defines)))
        count[kind] += 1
        count[f"{kind}_variants"][key] = count[f"{kind}_variants"].get(key, 0) + 1

    def gdn_program(g, r, i=None, *, hold: str = ""):
        note("gdn", r)
        return hop.gdn_program(g, r, i, hold=hold, **kw)

    def attention_program(a, r, i=None, *, hold: bool = False):
        note("attention", r)
        return hop.attention_program(a, r, i, hold=hold, **kw)

    gop.program, aop.program = gdn_program, attention_program
    return count


def run(mode: str, out: Path, rest: list[str]) -> None:
    if mode not in MODES:
        raise SystemExit(f"mode is one of {MODES}, not {mode!r}")
    out.mkdir(parents=True, exist_ok=True)
    count = install(mode)
    atexit.register(lambda: (out / "hub_probe.json").write_text(json.dumps(count, indent=1)))
    from models.demos.blackhole.qwen38_flash_next.persistent import full

    print(f"HUBPROBE run {mode} -> {out}: full.py {' '.join(rest)}", flush=True)
    full.main(["--out", str(out), *rest])  # exits through sys.exit; the counters are written at exit


def compare(a: Path, b: Path) -> bool:
    import numpy as np

    def load(d):
        files = sorted(d.glob("*.npz"))
        main = [f for f in files if f.stem in ("hybrid", "today")]
        if len(main) != 1:
            raise SystemExit(f"{d}: expected one hybrid.npz or today.npz, found {[f.name for f in files]}")
        return dict(np.load(main[0]))

    x, y = load(a), load(b)
    ok = True
    for key in ("ids", "logits", "hidden", "final", "layers"):
        if key not in x or key not in y:
            print(f"HUBPROBE {key}: missing ({'reference' if key not in x else 'probe'})" + (" (run with --observe)" if key == "layers" else ""), flush=True)
            ok &= key != "layers" or ("layers" not in x and "layers" not in y)
            continue
        p, q = x[key], y[key]
        if p.shape != q.shape:
            print(f"HUBPROBE {key}: shapes {p.shape} and {q.shape}", flush=True)
            ok = False
            continue
        if p.dtype.kind == "f":
            same = p.view(np.uint32 if p.itemsize == 4 else np.uint16) == q.view(np.uint32 if q.itemsize == 4 else np.uint16)
        else:
            same = p == q
        diff = float(np.abs(p.astype(np.float64) - q.astype(np.float64)).max()) if p.size else 0.0
        line = f"HUBPROBE {key} {tuple(p.shape)}: {'bit-equal' if same.all() else f'{int((~same).sum())} values differ'}; max |difference| {diff:.3e}"
        if key == "layers" and not same.all():  # [tokens, layers, ...]: the first (token, layer) that differs
            bad = np.argwhere(~same.reshape(same.shape[0], same.shape[1], -1).all(-1))
            line += f"; first at token {bad[0][0]}, layer {bad[0][1]}"
        if key == "layers":  # moved: the reference's residual changes from layer to layer
            steps = np.abs(np.diff(p.astype(np.float64), axis=1)).reshape(p.shape[0], p.shape[1] - 1, -1).max(-1)
            line += f"; smallest change from one layer to the next {steps.min():.3e}"
            ok &= bool(steps.min() > 0)
        print(line, flush=True)
        ok &= bool(same.all())
    for d in (a, b):
        f = d / "hub_probe.json"
        if f.exists():
            c = json.loads(f.read_text())
            print(f"HUBPROBE {d.name}: mode {c['mode']}, {c['gdn']} GDN and {c['attention']} QSA launches replaced; "
                  f"route flags {c['gdn_variants']} / {c['attention_variants']}", flush=True)
            ok &= c["mode"] == "today" or (c["gdn"] > 0 and c["attention"] > 0)
    print("HUBPROBE PASS" if ok else "HUBPROBE FAIL", flush=True)
    return ok


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 3 and argv[0] == "run":
        run(argv[1], Path(argv[2]), argv[3:])
        return 0
    if len(argv) == 3 and argv[0] == "compare":
        return 0 if compare(Path(argv[1]), Path(argv[2])) else 4
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
