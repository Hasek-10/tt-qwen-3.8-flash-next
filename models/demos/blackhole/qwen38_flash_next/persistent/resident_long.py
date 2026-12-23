# SPDX-License-Identifier: Apache-2.0
"""A long request of the resident test process (resident.py): the long-context check from a snapshot, in the process that
keeps today's model loaded (its allocated context is the long check's too: a long context is a state, not another model).

    {"kind": "long", "id": ..., "tree": "/path/to/a/worktree", "state": "/path/to/state8k", "reference": "/path/to/qsa-compare.npz",
     "flags": ["--flag", "!--flag", ...], "today": true, "name": "8k",
     "corpus_item": "long-moby-dick-32704", "context": 8192, "compare": 40, "time": 120}

What runs is ``full.py BASE --qsa-check --corpus-item ITEM --context N --qsa-compare K --time T --load-state STATE FLAGS``
(kt-templates/long.fish's second process), step for step as full.main runs it, where BASE is the resident process's own
command line without ``--observe``, ``--reference``, ``--load-state``, ``--time`` and ``--time-batches`` (the long check
runs unobserved) and FLAGS go over it as a variant's do (``!--flag`` takes one out):

  1. the launches installed with the request's options, the checker sized for the context (variants.ChipRig's teardown later);
  2. the first token on today's QSA attention, then the snapshot restored over that state (read back and compared, as
     ``--load-state``), and the checker's mirrors read back;
  3. ``today`` (default true): K tokens on today's QSA attention from the restored state, rolled back through today's snapshot;
  4. the same K tokens on the QSA launch, every launch checked (``--qsa-check``), its outputs and selected blocks collected;
  5. ``qsa-compare.npz`` written as full.py writes it and compared array by array, bit for bit, with ``reference``;
  6. the step at context N + K captured as a trace and timed, three batches of T (full.traced_step);
  7. today's mask-row cache trimmed to its usual size (the check keeps every row, as full.main does), the install and the
     state taken down as after a variant, the L1 map compared with the first teardown's.

Against today's long check this leaves out one thing: the layers timed alone after the step (full.layers_alone, the run's
``hybrid.json``), which no verdict reads.  With ``"today": false`` step 3 is left out too: the file then holds the launch's
arrays alone (ids, logits_launch, out_launch_*, blocks_launch_*: 962 of the reference's 1,926), which are compared, and
today's arrays and the three difference tables are reported as not made; a tree is accepted on the whole file.

The answer's one result: ``{"name", "context": N + K, "us": [a batch's us a step, ...], "arrays": {"of": the reference's
count, "bit_equal": n, "different": [names], "not_made": n, "not_in_reference": [names]}, "qsa_checks": {"passed", "launches"},
"top1_equal", "bit_equal": every compared array equal and every launch consistent, "status", "why", "teardown", "seconds"}``.

Nothing here imports ttnn when the module is imported."""

from __future__ import annotations

import dataclasses
import gc
import importlib
import json
import time
import traceback
import types
from pathlib import Path

PKG = __name__.rsplit(".", 1)[0]
DEFAULTS = {"corpus_item": "long-moby-dick-32704", "context": 8192, "compare": 40, "time": 120}
BASE_DROPS = ("--observe", "--reference", "--load-state", "--time", "--time-batches")  # the short prompt's session's, not the long check's
TOKEN_ALLOWANCE = 30.0  # seconds a teacher-forced token may take beyond the watchdog's own (today's attention at a long context, the checks)


class Refused(RuntimeError):
    """A request that cannot run as asked (nothing was installed)."""


def plan(req: dict) -> dict:
    """The request's own values: {"name", "state", "reference", "corpus_item", "context", "compare", "time", "today", "flags", "long"}
    (``long``: full.py's flags of the long check)."""

    state = str(req.get("state") or "")
    if not state:
        raise Refused("a long request names its snapshot: \"state\": DIR (a full.py --save-state directory at the context)")
    try:
        context, compare, timed = (int(req.get(k, DEFAULTS[k])) for k in ("context", "compare", "time"))
    except (TypeError, ValueError) as error:
        raise Refused(f"context, compare and time are integers ({error})") from error
    if context < 4 or context % 4:
        raise Refused(f"a context of {context} tokens: the launch takes over at a block boundary (a multiple of 4)")
    if compare < 1 or timed < 1:
        raise Refused(f"compare {compare} and time {timed}: 1 or more (the timed step is the last compared token's)")
    item = str(req.get("corpus_item") or DEFAULTS["corpus_item"])
    long = ["--qsa-check", "--corpus-item", item, "--context", str(context), "--qsa-compare", str(compare), "--time", str(timed), "--load-state", state]
    return {"name": str(req.get("name") or f"long{context}"), "state": state, "reference": str(req.get("reference") or ""), "corpus_item": item,
            "context": context, "compare": compare, "time": timed, "today": bool(req.get("today", True)),
            "flags": [str(f) for f in req.get("flags") or []], "long": long}


def arguments(V, parser, base_argv: list[str], p: dict, option_fields):
    """full.py's arguments of the long check on the resident process's base, with the request's flags over them."""

    base = list(base_argv)
    for flag in BASE_DROPS:
        base = V.strip_flag(parser, base, flag)
    base += p["long"]
    try:
        plain = parser.parse_args(base)
    except SystemExit as error:
        raise Refused(f"full.py's parser rejects the long check's flags {p['long']}") from error
    args = V.parse_variant(parser, base, p["flags"])
    why = V.new_process_reasons(plain, args, option_fields)
    if why:
        raise Refused("needs a new process (full.py ... --load-state): " + ", ".join(why))
    if not args.qsa or args.path != "hybrid":
        raise Refused("the long check compares the QSA launch with today's attention: --path hybrid --qsa")
    return args


def corpus_ids(F, item_id: str, n: int) -> list[int]:
    """The reference corpus item's first ``n`` tokens (full.main's)."""

    corpus = Path(F.__file__).resolve().parents[1] / "tools/reference/corpus-q38-ref-v1.jsonl"
    with open(corpus) as lines:
        for line in lines:
            record = json.loads(line)
            if record["item_id"] == item_id:
                ids = [int(v) for v in record["token_ids"][:n]]
                if len(ids) < n:
                    raise Refused(f"corpus item {item_id} has {len(ids)} tokens, not {n}")
                return ids
    raise Refused(f"no corpus item {item_id} in {corpus}")


def compare_npz(want, got: dict) -> dict:
    """tmp/cmp_npz.py's comparison of two runs' arrays, bit for bit: ``want`` (the reference: an open npz or a dict) and
    ``got``.  -> {"of", "bit_equal", "different": [names], "not_made": the reference's arrays ``got`` lacks, "not_in_reference"}."""

    import numpy as np

    names = list(want.files) if hasattr(want, "files") else list(want)
    out = {"of": len(names), "bit_equal": 0, "different": [], "not_made": 0, "not_in_reference": sorted(set(got) - set(names))}
    for k in sorted(names):
        if k not in got:
            out["not_made"] += 1
            continue
        x, y = np.asarray(want[k]), np.asarray(got[k])
        same = x.shape == y.shape and x.dtype == y.dtype and (
            np.array_equal(x.view(np.uint8), y.view(np.uint8)) if x.dtype.kind == "f" else np.array_equal(x, y))
        if same:
            out["bit_equal"] += 1
        else:
            out["different"].append(k)
    return out


def compare_file(mine: dict, today: dict | None, more: list[int], lx, ly, first: int, n_q: int) -> dict:
    """``qsa-compare.npz``'s arrays as full.main saves them; without today's branch (``today`` None) the launch's alone."""

    import numpy as np

    arrays = {"ids": np.array(more), "logits_launch": ly.astype(np.float32)}
    arrays.update({f"out_launch_p{p}_q{q}": v["out"] for (p, q), v in mine.items()})
    arrays.update({f"blocks_launch_p{p}_q{q}": v["blocks"] for (p, q), v in mine.items()})
    if today is None:
        return arrays
    positions = range(first, first + len(more))
    arrays["logits_today"] = lx.astype(np.float32)
    arrays["out_rel"] = np.array([[float(np.sqrt(((mine[(p, q)]["out"] - today[(p, q)]["out"]) ** 2).mean())
                                         / max(np.sqrt((today[(p, q)]["out"] ** 2).mean()), 1e-30)) for q in range(n_q)] for p in positions])
    arrays["blocks_not_in_todays"] = np.array([[len(np.setdiff1d(mine[(p, q)]["blocks"], today[(p, q)]["blocks"])) for q in range(n_q)] for p in positions])
    arrays["kept_minus_todays"] = np.array([[len(mine[(p, q)]["blocks"]) - len(today[(p, q)]["blocks"]) for q in range(n_q)] for p in positions])
    arrays.update({f"out_today_p{p}_q{q}": v["out"] for (p, q), v in today.items()})
    arrays.update({f"blocks_today_p{p}_q{q}": v["blocks"] for (p, q), v in today.items()})
    return arrays


def verdict(arrays: dict, checks: dict | None, today: bool) -> bool:
    """Every compared array bit-equal (all of the reference's with today's branch) and every launch consistent."""

    if arrays["different"] or arrays["not_in_reference"] or not arrays["bit_equal"] or (today and arrays["not_made"]):
        return False
    return checks is None or checks.get("passed") == checks.get("launches")


def serve(req: dict, ctx: dict, say) -> dict:
    """One long request on the resident process's model (resident.serve_one calls this with the weight pool in place).
    -> {"results": [the result], "dead": why the process cannot serve further or None}."""

    V = importlib.import_module(f"{PKG}.variants")
    F = importlib.import_module(f"{PKG}.full")
    ss = importlib.import_module(f"{PKG}.state_snapshot")
    install = importlib.import_module(f"{PKG}.serving.install")

    t0 = time.time()
    rec: dict = {"name": str(req.get("name") or "long"), "flags": list(req.get("flags") or [])}

    def done(dead=None) -> dict:
        rec["seconds"] = round(time.time() - t0, 1)
        say(result_line(rec))
        return {"results": [rec], "dead": dead}

    try:
        p = plan(req)
        parser = F.parser()
        args = arguments(V, parser, ctx["argv"], p, {f.name for f in dataclasses.fields(install.Options)})
        if args.gates or args.qsa_capture or args.save_state or args.capture_scores or args.state_selfcheck or args.time_phases:
            raise Refused("a long request is the comparison, the checks and the timed step: not --gates, --qsa-capture, --save-state, "
                          "--capture-scores, --state-selfcheck or --time-phases")
        snapshot = ss.Snapshot(p["state"])
        if snapshot.position != p["context"]:
            raise Refused(f"the snapshot is at position {snapshot.position}; this request's context is {p['context']} tokens")
        tokens = corpus_ids(F, p["corpus_item"], p["context"] + p["compare"])
        if p["reference"] and not Path(p["reference"]).is_file():
            raise Refused(f"no reference {p['reference']}")
        if p["reference"] and Path(p["reference"]).resolve() == (Path(ctx["out"]) / "long" / f"{p['name']}-qsa-compare.npz").resolve():
            raise Refused(f"the reference {p['reference']} is the file this request writes: give the request another name")
    except (Refused, V.Refused, ss.Refused) as error:
        rec.update(status="refused", why=str(error))
        return done()
    rec.update(name=p["name"], context=p["context"] + p["compare"], today=p["today"])
    ids, more = tokens[: p["context"]], tokens[p["context"]:]
    out = Path(ctx["out"]) / "long"
    out.mkdir(parents=True, exist_ok=True)
    answer = run(p, args, snapshot, ids, more, out, ctx, say, rec, V, F, ss, install)
    return done(answer)


def run(p, args, snapshot, ids, more, out, ctx, say, rec, V, F, ss, install):
    """The check itself and its teardown (``serve``'s body once the request is known to be runnable).  -> ``dead``."""

    import numpy as np
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module

    osh = importlib.import_module(f"{PKG}.oneshot")
    wc = importlib.import_module(f"{PKG}.weight_cache")
    mesh, model, h = ctx["mesh"], ctx["model"], ctx["harness"]
    name = p["name"]
    rig = V.ChipRig(args, mesh=mesh, harness=h, model=model, ids=ids, snapshot=None, reference=None, out=out, log=say, started=ctx["t0"],
                    watchdog=ctx["watchdog"], ignore=tuple(v for v in args.state_ignore.split(",") if v))
    rig.l1_after_first = ctx.get("l1")
    rig.name, rig.args, rig.partial, rig.state = name, args, [], None
    rig.pool0 = (dict(wc.POOL_STATS), len(wc.POOL or {}))
    today_qsa, hooks = F.TodayQsa(), types.SimpleNamespace(collect=None)
    row_cache = qsa_module.SHARED_ROW_CACHE

    def collect(q, position, state):  # full.main's
        if hooks.collect is not None:
            step = rig.partial[0].step
            ttnn.synchronize_device(mesh)
            hooks.collect[(position, q)] = {"out": osh.download_sharded(step.out).reshape(-1).astype(np.float32), "blocks": step.selected()}

    def forced(tokens, state, first_retains, what):  # full.forced, a token at a time under the watchdog
        rows = []
        for t, token in enumerate(tokens):
            with rig.wd.watch(f"{name}: {what}, token {t} of {len(tokens)}", extra=TOKEN_ALLOWANCE, detail=rig.detail):
                lx, state = F.forced(model, [token], state, bool(first_retains and t == 0))
            rows.append(lx[0])
        return np.stack(rows), state

    try:
        rig.t_install = time.time()
        built = install.install(model, None, options=install.Options.from_args(args, launches=True), mesh=mesh, harness=h, probe=rig.probe,
                                observe=args.observe, checker_rows=len(ids) + len(more) + 96, collect=collect, today_qsa=today_qsa, log=say,
                                started=ctx["t0"], partial=rig.partial)
        step, checker, qsa_layers = built.step, built.checker, built.qsa_layers
        if step is None:
            raise Refused("the long check needs the QSA launch (--qsa)")
        t_installed = time.time()
        state = rig.state = model.allocate_state()
        # full.main's: today's eager body never refreshes its mask rows' cache on use; in this check only, never evict
        qsa_module.SHARED_ROW_CACHE = 1 << 30
        step.enabled = False  # the first token's QSA attention is today's, as the fill's was; the launch takes over after the restore
        with rig.wd.watch(f"{name}: the warm-up step (token 0)", extra=TOKEN_ALLOWANCE, detail=rig.detail):
            prepared = model.prepare_decode_inputs(int(ids[0]), state)
            output = model.forward_decode(prepared.input_token_id, state, return_logits=False, retain_hidden=False, retain_hyper_residual=False,
                                          _prepared_inputs=prepared)
            state = rig.state = output.state
            output.release_tensors()
            prepared.release()
        now = ss.made_with(options=built.options, allocated_context=int(model.allocated_context), context=len(ids), corpus_item=args.corpus_item,
                           path=args.path, identity=rig.identity)
        state = rig.state = ss.restore(snapshot, model=model, state=state, built=built, ops=rig.ops, now=now, ids=ids, ignore=rig.ignore,
                                       verify=not args.state_no_verify, log=say)
        if checker is not None:
            for q, l in enumerate(qsa_layers):
                checker.mirror(q, state.layers[l].attention, len(ids))
        t_restored = time.time()
        lx = None
        if p["today"]:
            # both branches from the same restored state: today's QSA attention first, rolled back through today's snapshot
            rollback = model.snapshot_state(state)
            today_qsa.active, real = True, ttnn.experimental.topk_large_indices
            ttnn.experimental.topk_large_indices = today_qsa.topk(real)
            try:
                lx, sx = forced(more, state, True, "today's QSA attention")
            finally:
                ttnn.experimental.topk_large_indices = real
                today_qsa.active = False
            state = rig.state = model.restore_state(sx, rollback)
        t_today = time.time()
        step.enabled = True
        hooks.collect = mine = {}
        ly, state = forced(more, state, False, "the QSA launch")
        rig.state = state
        hooks.collect = None
        arrays = compare_file(mine, today_qsa.records if p["today"] else None, more, lx, ly, len(ids), len(qsa_layers))
        np.savez(out / f"{name}-qsa-compare.npz", **arrays)
        rec["file"] = str(out / f"{name}-qsa-compare.npz")
        if lx is not None:
            rec["top1_equal"] = int((lx.argmax(1) == ly.argmax(1)).sum())
        if p["reference"]:
            with np.load(p["reference"]) as want:
                rec["arrays"] = compare_npz(want, arrays)
            rec["arrays"]["different"] = rec["arrays"]["different"][:8] + ([f"... {len(rec['arrays']['different']) - 8} more"] if len(rec["arrays"]["different"]) > 8 else [])
        checks = None
        if checker is not None:
            checks = checker.summary()
            (out / f"{name}-qsa-checks.json").write_text(json.dumps({"summary": checks, "records": checker.records}, indent=1, default=str))
            rec["qsa_checks"] = {"passed": int(checks["passed"]), "launches": int(checks["launches"])}
            checker.active = False
        t_compared = time.time()
        batches = args.time_batches or 3
        with rig.wd.watch(f"{name}: the step captured as a trace and {batches} x {args.time} timed launches", extra=TOKEN_ALLOWANCE + 0.05 * batches * args.time,
                          detail=rig.detail):
            runs, state, untraced, traced = F.traced_step(mesh, model, state, int(more[-1]), args.time, batches)
        rig.state = state
        rec.update(us=[float(v) for v in runs], top1_untraced=int(untraced.argmax()), top1_traced=int(traced.argmax()),
                   traced_equals_untraced=bool(np.array_equal(untraced, traced)))
        rec["bit_equal"] = verdict(rec["arrays"], rec.get("qsa_checks"), p["today"]) if "arrays" in rec else None
        rec["status"] = "ran"
        rec["phases"] = (f"install {t_installed - rig.t_install:.0f} s, restore {t_restored - t_installed:.0f} s, today's attention "
                         f"{t_today - t_restored:.0f} s, the launch and its checks {t_compared - t_today:.0f} s, timing {time.time() - t_compared:.0f} s")
    except (Refused, V.Refused, ss.Refused, install.OptionError) as error:
        rec.update(status="refused", why=str(error))
    except Exception as error:  # noqa: BLE001 - a request's failure is its result
        rec.update(status="failed", why=f"{type(error).__name__}: {error}")
        say(f"long request {name} failed:\n{traceback.format_exc()}")
    finally:
        hooks.collect = None
        qsa_module.SHARED_ROW_CACHE = row_cache
        try:  # the mask rows the check kept beyond today's cache size go now (the cache is the QSA layers' together)
            for l in (rig.partial[0].qsa_layers or [])[:1] if rig.partial else []:
                model.layers[l].attention._release_shared_rows(keep=row_cache)
        except Exception as error:  # noqa: BLE001 - DRAM left behind, not a wrong answer
            say(f"long request {name}: today's mask rows were not trimmed ({type(error).__name__}: {error})")

    dead = None
    if getattr(model, "_active_snapshot", None) is not None:
        return f"the long request {name} left today's snapshot open ({rec.get('why')}); run the rest in a new process"
    try:
        gc.collect()
        rig.teardown()  # its own note compares with the same baseline; resident_rows.settle_l1 decides (four-byte buffers: a warning)
        rr = importlib.import_module(f"{PKG}.resident_rows")
        rec["teardown"], why = rr.after_teardown(ctx, rig, ctx["mesh"], say, f"the long request {name}")
        if "l1_left" in rec["teardown"]:
            rec["l1_left"] = rec["teardown"]["l1_left"]
        if why:
            dead = f"after the long request {name}: {why}; run the rest in a new process"
    except Exception as error:  # noqa: BLE001
        dead = f"the teardown after the long request {name} failed ({type(error).__name__}: {error}); run the rest in a new process"
        say(f"long request {name}: the teardown failed:\n{traceback.format_exc()}")
    if dead is None:
        unhealthy = rig.healthy()
        if unhealthy:
            dead = f"after the long request {name}: {unhealthy}; run the rest in a new process"
    ctx["l1"] = rig.l1_after_first
    return dead


def result_line(rec: dict) -> str:
    """LONG 8k: 6.422 ms a step at a context of 8232 (6.423, 6.422, 6.422); 1926 of 1926 arrays bit-equal; 480 of 480 ..."""

    head = f"LONG {rec.get('name')}:"
    if rec.get("status") != "ran":
        return f"{head} {rec.get('status')}: {rec.get('why')}"
    us, arrays, checks = sorted(rec["us"]), rec.get("arrays"), rec.get("qsa_checks")
    compared = "no reference to compare with"
    if arrays:
        compared = f"{arrays['bit_equal']} of {arrays['of']} arrays bit-equal, {len(arrays['different'])} different, {arrays['not_made']} not made"
        if arrays["different"]:
            compared += f" ({', '.join(arrays['different'][:4])})"
    return (f"{head} {us[len(us) // 2] / 1000:.3f} ms a step at a context of {rec['context']} ({', '.join(f'{v / 1000:.3f}' for v in rec['us'])}); "
            f"{compared}; " + (f"{checks['passed']} of {checks['launches']} launches consistent; " if checks else "")
            + (f"top-1 equal on {rec['top1_equal']} tokens; " if "top1_equal" in rec else "today's branch not run; ")
            + f"{rec.get('phases', '')}; teardown: L1 {(rec.get('teardown') or {}).get('l1', '?')}")
