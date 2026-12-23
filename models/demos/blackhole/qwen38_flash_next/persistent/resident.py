# SPDX-License-Identifier: Apache-2.0
"""A resident test process: today's model and its weights stay on the mesh, and each request installs, checks and times one
or more variants from ANY code tree, then tears them down (``variants.Session`` on a tree at a time).

    full.py BASE --resident DIR --load-state SNAPSHOT --reference NPZ [--resident-idle S]

Requests are files ``DIR/req/<id>.json``: ``{"id": ..., "tree": "/path/to/a/worktree", "variants": [["name", ["--flag", ...]], ...]}``.
The answer is ``DIR/res/<id>.json``.  ``DIR/ready.json`` exists while the process serves; ``DIR/stop`` ends it cleanly.

A request may name another kind (``KINDS``), which the request's own tree serves (its module's ``serve(req, ctx, say)``), on
the same model and weight pool, each taking down what it built:

    {"kind": "rows", "tree": ..., "rows": 3, "flags": [rows_full.py's switches], "repeats": 30}   resident_rows.py: the verify
        pass at R rows (P_R), compared and timed as ``rows_full.py --time-verify`` does
    {"kind": "long", "tree": ..., "state": SNAPSHOT_DIR, "reference": QSA_COMPARE_NPZ, "flags": [...]}   resident_long.py: the
        long-context check from a snapshot (``full.py --corpus-item ... --qsa-compare 40 --qsa-check --time 120 --load-state``)

What a request's tree changes: the whole ``persistent`` package (Python and kernels), imported afresh from that tree.  What it
does not: the model itself (``qwen38_flash_next/ttnn``), tt-metal, and the harness objects built at the start, which stay
the starting tree's.  So a winner found here is confirmed in a process of its own before it is accepted.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

MODEL = "models.demos.blackhole.qwen38_flash_next"
PKG = f"{MODEL}.persistent"
PKG_REL = Path("models/demos/blackhole/qwen38_flash_next/persistent")
OWN_FLAGS = {"--resident": 1, "--resident-idle": 1}
KINDS = {"variants": None, "rows": "resident_rows", "long": "resident_long"}  # a request's kind -> the module of its tree that serves it


def strip_own(argv: list[str]) -> list[str]:
    """The command line without this module's flags: a request's tree may be older than they are."""
    out, i = [], 0
    while i < len(argv):
        name = argv[i].split("=", 1)[0]
        if name in OWN_FLAGS:
            i += 1 if "=" in argv[i] else 1 + OWN_FLAGS[name]
            continue
        out.append(argv[i])
        i += 1
    return out


def swap(tree: str | os.PathLike) -> Path:
    """Import the ``persistent`` package afresh from ``tree`` (every module of it but this one).  -> the package's directory."""
    package = (Path(tree) / PKG_REL).resolve()
    if not (package / "__init__.py").is_file() or not (package / "variants.py").is_file():
        raise FileNotFoundError(f"{tree} has no {PKG_REL}/variants.py")
    for name in [n for n in sys.modules if (n == PKG or n.startswith(PKG + ".")) and n != __name__]:
        del sys.modules[name]
    importlib.invalidate_caches()
    spec = importlib.util.spec_from_file_location(PKG, package / "__init__.py", submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = module
    spec.loader.exec_module(module)
    setattr(sys.modules[MODEL], "persistent", module)
    bench = importlib.import_module(f"{PKG}.bench")
    bench.KDIR = str(package / "kernels")  # root-relative otherwise: tt-metal would read the starting tree's kernels
    return package


def serve_kind(req: dict, ctx: dict, say, package: Path) -> dict:
    """A request of another kind than the variants': the request's tree's own module serves it, with the weight pool in place."""

    kind = str(req["kind"])
    if not (package / f"{KINDS[kind]}.py").is_file():
        raise FileNotFoundError(f"{req['tree']} has no {PKG_REL}/{KINDS[kind]}.py: its commit is older than the {kind} requests")
    V = importlib.import_module(f"{PKG}.variants")
    wc = importlib.import_module(f"{PKG}.weight_cache")
    handler = importlib.import_module(f"{PKG}.{KINDS[kind]}")
    wc.POOL = ctx["pool"]
    wc.POOL_STATS.update(ctx.get("pool_stats") or {})
    undo = V.pool_qsa_strips()
    try:
        answer = handler.serve(req, ctx, say)
    finally:
        ctx["pool"], ctx["pool_stats"] = wc.POOL, dict(wc.POOL_STATS)
        undo()
    return {"id": req.get("id"), "kind": kind, "tree": str(req["tree"]), "package": str(package), **answer}


def serve_one(req: dict, ctx: dict, say) -> dict:
    kind = str(req.get("kind") or "variants")
    if kind not in KINDS:
        raise ValueError(f"a request of kind {kind!r}: {', '.join(KINDS)}")
    package = swap(req["tree"])
    if KINDS[kind] is not None:
        return serve_kind({**req, "kind": kind}, ctx, say, package)
    V = importlib.import_module(f"{PKG}.variants")
    F = importlib.import_module(f"{PKG}.full")
    ss = importlib.import_module(f"{PKG}.state_snapshot")
    wc = importlib.import_module(f"{PKG}.weight_cache")
    install = importlib.import_module(f"{PKG}.serving.install")
    wc.POOL = ctx["pool"]  # the weights on the mesh, from one request to the next
    wc.POOL_STATS.update(ctx.get("pool_stats") or {})
    undo = V.pool_qsa_strips()
    try:
        parser = F.parser()
        base = parser.parse_args(ctx["argv"])
        a = ctx["a"]
        rig = V.ChipRig(base, mesh=ctx["mesh"], harness=ctx["harness"], model=ctx["model"], ids=ctx["ids"], snapshot=ss.Snapshot(a.load_state),
                        reference=ctx["reference"], out=ctx["out"], log=say, started=ctx["t0"], watchdog=ctx["watchdog"],
                        ignore=tuple(v for v in a.state_ignore.split(",") if v))
        rig.l1_after_first = ctx.get("l1")
        session = V.Session(rig, [], parser=parser, base_argv=ctx["argv"], base=base,
                            option_fields={f.name for f in dataclasses.fields(install.Options)}, log=say,
                            option_error=(install.OptionError, ss.Refused))
        results = []
        for name, flags in req["variants"]:
            rec = session.one(str(name), [str(f) for f in flags])
            say(V.result_line(rec))
            if rec.get("compare") is not None:
                rec["bit_equal"] = bool(ss.all_equal(rec["compare"]))
            results.append(rec)
        ctx["l1"], ctx["pool"], ctx["pool_stats"] = rig.l1_after_first, wc.POOL, dict(wc.POOL_STATS)
        return {"id": req.get("id"), "tree": str(req["tree"]), "package": str(package), "results": results, "dead": session.dead}
    finally:
        undo()


def main(a, argv: list[str]) -> int:
    """``full.py ... --resident DIR`` (full.main calls this).  -> the exit code (0 stopped or idle, 6 it can no longer serve)."""
    import numpy as np

    from models.demos.blackhole.qwen38_flash_next.persistent import bench, full
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss
    from models.demos.blackhole.qwen38_flash_next.persistent import variants as V0
    from models.demos.blackhole.qwen38_flash_next.persistent import weight_cache as wc

    say = lambda message: print(message, flush=True)  # noqa: E731
    if a.path != "hybrid" or a.corpus_item or not a.load_state or not a.reference:
        raise SystemExit("--resident is the captured prompt's on --path hybrid, with --load-state and --reference")
    bench.require_clone_ttnn()
    root = os.path.realpath(os.environ["QWEN38_CACHE_ROOT"])
    if "flash-next-persistent" not in root:
        raise SystemExit(f"QWEN38_CACHE_ROOT={root} is not the spike's own cache")
    d, out = Path(a.resident), Path(a.out)
    for sub in (d / "req", d / "res", out):
        sub.mkdir(parents=True, exist_ok=True)
    (d / "stop").unlink(missing_ok=True)
    ids = np.load(a.oracle)["ids"].tolist()[: a.tokens]
    with np.load(a.reference) as z:
        reference = {name: z[name] for name in ss.ARRAYS if name in z.files}
    mesh, pool_before = osh.open_mesh(), wc.POOL
    ready, code = d / "ready.json", 0
    try:
        t0 = time.time()
        h, _builder, model = full.build_model(mesh, out, "streamed", a.allocated_context or None)
        watchdog = V0.Watchdog(a.launch_timeout, record=out / "hang.json", log=say)
        ctx = {"a": a, "argv": strip_own(argv), "mesh": mesh, "harness": h, "model": model, "ids": ids, "reference": reference, "out": out,
               "reference_path": a.reference, "t0": t0, "watchdog": watchdog, "pool": {}, "l1": None}
        ready.write_text(json.dumps({"pid": os.getpid(), "tree": os.environ.get("TT_METAL_HOME", ""), "since": time.strftime("%m-%dT%H:%MZ", time.gmtime()),
                                     "state": a.load_state}))
        say(f"== resident: today's model built at {time.time() - t0:.0f} s; serving {d} (idle limit {a.resident_idle:.0f} s)")
        last = time.time()
        while True:
            if (d / "stop").exists():
                say("== resident: stop requested")
                break
            pending = sorted((d / "req").glob("*.json"))
            if not pending:
                if time.time() - last > a.resident_idle:
                    say(f"== resident: idle for {a.resident_idle:.0f} s, leaving")
                    break
                time.sleep(0.3)
                continue
            path = pending[0]
            try:
                req = json.loads(path.read_text())
            finally:
                path.unlink(missing_ok=True)
            t1 = time.time()
            try:
                answer = serve_one(req, ctx, say)
            except Exception as error:  # noqa: BLE001 - a request's failure is its answer
                say(f"resident: request {req.get('id')} failed:\n{traceback.format_exc()}")
                answer = {"id": req.get("id"), "results": [], "error": f"{type(error).__name__}: {error}", "dead": None}
            answer["seconds"] = round(time.time() - t1, 1)
            tmp = d / "res" / f"{req.get('id')}.tmp"
            tmp.write_text(json.dumps(answer, indent=1, default=str))
            tmp.replace(d / "res" / f"{req.get('id')}.json")
            say(f"== resident: request {req.get('id')} answered in {answer['seconds']} s")
            last = time.time()
            if answer.get("dead"):
                say(f"== resident: cannot serve further ({answer['dead']})")
                code = 6
                break
        return code
    finally:
        ready.unlink(missing_ok=True)
        wc.POOL = pool_before
        osh.close_mesh(mesh)
