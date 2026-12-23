# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A variant session: ``full.py BASE --variants FILE``.  Today's model is built once; then, for each line of FILE (a name
and extra flags over BASE), the persistent launches are installed with that option set, the state is restored from a
snapshot (``--load-state``), the tokens after the snapshot's position are teacher-forced and compared with a reference run
(``--reference``), one further step is captured as a trace and timed (``--time``), and the install is taken down again.
One result line a variant:

    VARIANT control: 6.088 ms a step (6.088); bit-equal (5 arrays: ids, layers, hidden, final, logits); ...
    VARIANT wrong:   6.022 ms a step (6.022); 4 bit-equal, 1 DIFFERENT: layers DIFFERENT from token 48 on ...
    VARIANT odd:     refused: --qsa-pack requires --qsa-relay

FILE: one variant a line, ``name: flags``; ``#`` starts a comment.  A flag written ``!--flag`` takes that flag (and its
value) out of BASE for the variant.  ``--time N`` and ``--time-batches B`` may differ from line to line.

What can change from one variant to the next, and what cannot:

  * Every field of ``serving.install.Options`` can: each variant is a whole ``install.install`` on the model, as a new process
    would run it (the probe step included), after a whole teardown of the one before (``teardown``).  A kernel's C++ selected
    by a define or a runtime argument is compiled when its variant first launches it.
  * The weights are not loaded again unless they must be: ``weight_cache.POOL`` keeps the expert tensors (they depend on the
    layer alone), each fixed-weight strip by (layer, launch kind, helpers, format) and each QSA strip by (layer, format).
    A variant whose option set changes a launch kind (``--tail``, ``--proj``, ``--outproj``, ``--qsa-tail-proj``), the
    helpers' count or ``--fixed`` loads the strips it lacks, beside the ones already there; the result line counts them.
  * A new process is needed for anything that is not an Options field (``--path``, ``--tokens``, ``--allocated-context``, a
    long context: the model's own build and state), for the environment (``QWEN38_FUSED``, ``QWEN38_QSA_POS``, ...), for a
    change to Python source, and for a change to a kernel's source that no define or argument selects.  Those run as
    ``full.py ... --load-state DIR --reference NPZ``: a new process that skips the fill.  A variant that differs from BASE
    in such an argument is refused, and the session goes on.

A variant that is refused or fails does not stop the others, with two exceptions the device forces: a failure inside a
trace capture exits 3 (``full.traced_step``: closing the mesh then hangs), and a failed step can leave today's model
poisoned (``Qwen38TTNNModelPoisonedError``), after which every later variant is reported "skipped" for a new process.
After every teardown the mesh's live L1 buffers are compared with those after the first: the launches allocate L1 in
lockstep, and a buffer left behind would move every later variant's.  A difference is reported on every later line.

``--launch-timeout S`` (``Watchdog``): a device step that has not returned S seconds after the host last had a compiler
running for it is recorded (the variant, the step, the launches enqueued) in OUT/hang.json and the process exits 3.  No
recovery is tried: the chips need a reset.

The loop (``Session``) runs over an adapter (``ChipRig`` on the chips; a fake in ``test_variants.py``).  Nothing here
imports ttnn when the module is imported."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import json
import os
import shlex
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

VARIANT_ARGS = ("time", "time_batches")  # besides Options' fields: what a variant's line may change
EXIT_OK, EXIT_HANG, EXIT_DIFFERENT, EXIT_SKIPPED = 0, 3, 4, 6


class Refused(RuntimeError):
    """A variant this process cannot run (its line, or an argument that needs a new process)."""


# ------------------------------------------------------------------------------------------------ the variants' file
def read_variants(path: str | os.PathLike) -> list[tuple[str, list[str]]]:
    """FILE's variants in order: (name, extra flags)."""

    out, seen = [], set()
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, colon, flags = line.partition(":")
        name = name.strip()
        if not colon or not name or any(c.isspace() for c in name):
            raise Refused(f"{path}, line {number}: a variant is 'name: flags'")
        if name in seen:
            raise Refused(f"{path}, line {number}: variant {name!r} is there twice")
        seen.add(name)
        out.append((name, shlex.split(flags)))
    if not out:
        raise Refused(f"{path} names no variant")
    return out


def strip_flag(parser, argv: list[str], flag: str) -> list[str]:
    """``argv`` without ``flag`` and its value."""

    action = parser._option_string_actions.get(flag)
    if action is None:
        raise Refused(f"!{flag}: full.py has no such flag")
    out, i = [], 0
    while i < len(argv):
        if argv[i] != flag:
            out.append(argv[i])
            i += 1
            continue
        i += 1
        if action.nargs == 0:
            continue
        if action.nargs == "?":
            i += int(i < len(argv) and not argv[i].startswith("--"))
        else:
            i += 1
    return out


def variant_argv(parser, base: list[str], flags: list[str]) -> list[str]:
    """BASE with a variant's flags: ``!--flag`` taken out, the rest appended (a later value replaces an earlier one)."""

    argv = list(base)
    for flag in [f[1:] for f in flags if f.startswith("!")]:
        argv = strip_flag(parser, argv, flag)
    return argv + [f for f in flags if not f.startswith("!")]


def parse_variant(parser, base: list[str], flags: list[str]):
    """The variant's arguments as full.py parses them.  A line full.py's parser rejects is refused (argparse exits)."""

    try:
        return parser.parse_args(variant_argv(parser, base, flags))
    except SystemExit as error:
        raise Refused(f"full.py's parser rejects the variant's flags {flags}") from error


def new_process_reasons(base, variant, option_fields) -> list[str]:
    """Why ``variant`` (parsed) cannot run in the process built for ``base``: the arguments that differ and are neither an
    Options field nor one of ``VARIANT_ARGS``."""

    out = []
    for name in sorted(vars(base)):
        if name in option_fields or name in VARIANT_ARGS:
            continue
        if getattr(base, name) != getattr(variant, name):
            out.append(f"--{name.replace('_', '-')} ({getattr(base, name)!r} -> {getattr(variant, name)!r})")
    return out


# ------------------------------------------------------------------------------------------------ the watchdog
def children(pid: int | None = None) -> int:
    """The live child processes of ``pid`` (this process): a kernel compile is one (the JIT build runs the compiler)."""

    me, n = str(os.getpid() if pid is None else pid), 0
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                stat = f.read()
        except OSError:
            continue
        fields = stat.rsplit(")", 1)[-1].split()
        if len(fields) > 1 and fields[1] == me:
            n += 1
    return n


class Watchdog:
    """``with watchdog.watch(label):`` around a device step.  If the step has not returned after ``timeout`` seconds in
    which this process ran no child (no compiler), the hang is recorded and the process exits 3.  ``timeout`` 0: off."""

    def __init__(self, timeout: float, *, record: Path | None = None, log: Callable[[str], None] = print, leave: Callable[[int], None] = os._exit,
                 clock: Callable[[], float] = time.monotonic, busy: Callable[[], bool] | None = None, poll: float = 0.25, thread: bool = True):
        self.timeout, self.record, self.log, self.leave, self.clock, self.poll = float(timeout), record, log, leave, clock, poll
        if busy is None and self.timeout > 0:
            idle = children()
            busy = lambda: children() > idle  # noqa: E731
        self.busy = busy
        self.lock = threading.Lock()
        self.armed = None  # (label, allowance, detail, quiet seconds so far)
        self.last = self.clock()
        self.fired = None
        if self.timeout > 0 and thread:
            threading.Thread(target=self._loop, daemon=True, name="launch-watchdog").start()

    def _loop(self) -> None:
        while True:
            time.sleep(self.poll)
            self.tick()

    def tick(self) -> None:
        """One look: the quiet time of the armed step moves on unless a compiler is running; past the allowance, the exit."""

        now = self.clock()
        with self.lock:
            dt, self.last = now - self.last, now
            if self.armed is None or self.fired is not None:
                return
            label, allowance, detail, quiet = self.armed
            if self.busy is not None and self.busy():
                return
            quiet += dt
            self.armed = (label, allowance, detail, quiet)
            if quiet <= allowance:
                return
            self.fired = label
        rec = {"hang": label, "seconds_without_a_compiler": round(quiet, 2), "allowance": allowance}
        try:
            rec["detail"] = detail() if detail is not None else None
        except Exception as error:  # noqa: BLE001 - the record goes out with what it has
            rec["detail"] = repr(error)
        self.log(f"WATCHDOG: {label} has not returned after {quiet:.1f} s (allowance {allowance:.1f} s; {rec['detail']}); exiting "
                 f"{EXIT_HANG} for a board reset")
        if self.record is not None:
            try:
                self.record.write_text(json.dumps(rec, indent=1))
            except OSError:
                pass
        self.leave(EXIT_HANG)

    @contextlib.contextmanager
    def watch(self, label: str, extra: float = 0.0, detail: Callable[[], Any] | None = None):
        if self.timeout <= 0:
            yield
            return
        with self.lock:
            self.armed, self.last = (label, self.timeout + extra, detail, 0.0), self.clock()
        try:
            yield
        finally:
            with self.lock:
                self.armed = None


# ------------------------------------------------------------------------------------------------ the loop
class Session:
    """The variants in turn on ``rig``:

        rig.install(name, args)   the launches installed with the variant's options
        rig.run()                 -> {"us": [a batch's us a step, ...], "compare": {array: "BIT-EQUAL" | what differs} | None, ...}
        rig.teardown()            -> a note ("" if the process is as it was before the install); raises if it cannot be undone
        rig.healthy()             -> why later variants cannot run in this process, or None
    """

    def __init__(self, rig, variants, *, parser, base_argv: list[str], base, option_fields, only=(), log: Callable[[str], None] = print,
                 results: Path | None = None, option_error: tuple = ()):
        self.rig, self.variants, self.parser, self.base_argv, self.base = rig, list(variants), parser, list(base_argv), base
        self.option_fields, self.only, self.log, self.results_path = set(option_fields), set(only), log, results
        self.refusals = (Refused, *option_error)
        self.dead: str | None = None
        self.results: list[dict] = []

    def one(self, name: str, flags: list[str]) -> dict:
        rec: dict = {"name": name, "flags": flags}
        if self.dead is not None:
            return {**rec, "status": "skipped", "why": self.dead}
        t0 = time.time()
        installed = False
        try:
            args = parse_variant(self.parser, self.base_argv, flags)
            why = new_process_reasons(self.base, args, self.option_fields)
            if why:
                raise Refused("needs a new process (full.py ... --load-state): " + ", ".join(why))
            installed = True
            self.rig.install(name, args)
            rec.update(self.rig.run())
            rec["status"] = "ran"
        except self.refusals as error:
            rec.update(status="refused", why=str(error))
        except Exception as error:  # noqa: BLE001 - a variant's failure is its result
            rec.update(status="failed", why=f"{type(error).__name__}: {error}")
            self.log(f"variant {name} failed:\n{traceback.format_exc()}")
        if installed:
            try:
                note = self.rig.teardown()
                if note:
                    rec["teardown"] = note
            except Exception as error:  # noqa: BLE001
                self.dead = f"the teardown after variant {name} failed ({type(error).__name__}: {error}); run the rest in a new process"
                self.log(f"variant {name}: the teardown failed:\n{traceback.format_exc()}")
            if self.dead is None:
                unhealthy = self.rig.healthy()
                if unhealthy:
                    self.dead = f"after variant {name}: {unhealthy}; run the rest in a new process"
        rec["seconds"] = round(time.time() - t0, 1)
        return rec

    def run(self) -> int:
        for name, flags in self.variants:
            if self.only and name not in self.only:
                continue
            rec = self.one(name, flags)
            self.results.append(rec)
            self.log(result_line(rec))
            if self.results_path is not None:
                self.results_path.write_text(json.dumps(self.results, indent=1, default=str))
        return exit_code(self.results)


def result_line(rec: dict) -> str:
    """A variant's one line."""

    head = f"VARIANT {rec['name']}: "
    if rec["status"] != "ran":
        return head + f"{rec['status']}: {rec.get('why', '')}"
    us = rec.get("us") or []
    parts = []
    if us:
        ordered = sorted(us)
        parts.append(f"{ordered[len(ordered) // 2] / 1000:.3f} ms a step ({', '.join(f'{v / 1000:.3f}' for v in us)})")
    else:
        parts.append("not timed")
    parts.append(rec.get("compare_line") or "not compared (no --reference)")
    for key in ("weights", "phases", "teardown"):
        if rec.get(key):
            parts.append(str(rec[key]))
    return head + "; ".join(parts)


def exit_code(results: list[dict]) -> int:
    """0: every variant ran and none differed from the reference; 6: some were skipped for a new process; 4: one was
    refused, failed or differed."""

    if any(r["status"] == "skipped" for r in results):
        return EXIT_SKIPPED
    bad = any(r["status"] != "ran" or (r.get("compare") is not None and any(v != "BIT-EQUAL" for v in r["compare"].values())) for r in results)
    return EXIT_DIFFERENT if bad else EXIT_OK


# ------------------------------------------------------------------------------------------------ taking an install down
# What serving.install and the launches' hooks replace on today's model, by the object they replace it on: the attributes
# a teardown puts back as they were before the first install (``Baseline``).
PATCHED = {
    "model": ("_position_derive",),
    "model_io": ("lm_head",),
    "layer": ("_route_through_gr_and_moe",),
    "attention": ("forward_decode", "forward_decode_generic", "_validate_state", "_all_gather_hidden", "_project", "_out_project", "_step"),
    "attention_gr": ("read",),
    "ple": ("_upload_embedding", "_validate_prepared_row"),
}
MODEL = "models.demos.blackhole.qwen38_flash_next"
PATCHED_MODULES = (
    (f"{MODEL}.ttnn.layer", "_deallocate_unique"), (f"{MODEL}.ttnn.gdn", "_deallocate"), (f"{MODEL}.ttnn.fused.gdn_step", "ttnn"),
    (f"{MODEL}.ttnn.fused.gdn_step", "HEAD_EARLY"), (f"{MODEL}.ttnn.fused.ple", "HOIST_GATE"), (f"{MODEL}.ttnn.fused.ple", "GATE_ROW_SFPU"),
    (f"{MODEL}.ttnn.fused.ple", "FOLD_STATS"), (f"{MODEL}.ttnn.fused.ple", "FOLD_NORMS"),
    (f"{MODEL}.ttnn.fused.ple", "_body"), (f"{MODEL}.persistent.ple_row", "PROJECT"),
)
_ABSENT = object()


def patched_objects(model) -> list[tuple[str, Any, tuple]]:
    """(label, object, attribute names) for every object of ``model`` an install patches."""

    out = [("model", model, PATCHED["model"])]
    if getattr(model, "model_io", None) is not None:
        out.append(("model_io", model.model_io, PATCHED["model_io"]))
    for index, layer in enumerate(model.layers):
        out.append((f"layer {index}", layer, PATCHED["layer"]))
        for role in ("attention", "attention_gr", "ple"):
            obj = getattr(layer, role, None)
            if obj is not None:
                out.append((f"layer {index} {role}", obj, PATCHED[role]))
    return out


class Baseline:
    """The patched attributes as they are now (before the first install); ``restore`` puts them back."""

    def __init__(self, model, modules=PATCHED_MODULES, importer: Callable[[str], Any] | None = None):
        import importlib

        self.saved, self.modules = [], []
        for label, obj, names in patched_objects(model):
            own = getattr(obj, "__dict__", {})
            for name in names:
                self.saved.append((label, obj, name, own.get(name, _ABSENT)))
        for module_name, name in modules:
            module = (importer or importlib.import_module)(module_name)
            self.modules.append((module, name, getattr(module, name, _ABSENT)))

    def differing(self) -> list[str]:
        """What is not as it was."""

        out = [f"{label}.{name}" for label, obj, name, value in self.saved if getattr(obj, "__dict__", {}).get(name, _ABSENT) is not value]
        return out + [f"{module.__name__}.{name}" for module, name, value in self.modules if getattr(module, name, _ABSENT) is not value]

    def restore(self) -> None:
        for _, obj, name, value in self.saved:
            if value is _ABSENT:
                getattr(obj, "__dict__", {}).pop(name, None)
            elif getattr(obj, "__dict__", {}).get(name, _ABSENT) is not value:
                setattr(obj, name, value)
        for module, name, value in self.modules:
            if value is _ABSENT:
                if hasattr(module, name):
                    delattr(module, name)
            else:
                setattr(module, name, value)


def teardown(built, model, baseline: Baseline, *, free: Callable[[Any], None], kept=()) -> None:
    """Take down what ``serving.install.install`` built (``built``: its ``Installed``, whole or as far as it got): the
    launches' hooks off today's model, the module switches as they were, and every tensor the install allocated freed,
    but the ones in ``kept`` (the pool's weights).  ``free(tensor)`` deallocates (None and a freed tensor are skipped by it)."""

    keep = {id(t) for t in kept}

    def drop(*tensors):
        for t in tensors:
            if t is not None and id(t) not in keep:
                free(t)

    one, step = built.one, built.step
    if built.lm_head is not None:
        head = getattr(getattr(model, "model_io", None), "lm_head", None)
        regions = getattr(head, "_regions", None)
        built.lm_head.uninstall()
        if regions is not None:
            drop(regions.hub_t, regions.xchg_t, None if one is not None and regions.act_t is getattr(one, "act_t", None) else regions.act_t)
            regions.xsem = None
        drop(getattr(head, "_token", None), getattr(head, "_candidates", None))
    if built.ple_proj is not None:
        built.ple_proj.uninstall()
        for s in built.ple_proj._state.values():
            drop(*s.weights, *s.outputs)
        built.ple_proj._state = {}
    if built.full_row is not None:
        built.full_row.uninstall()
    if built.lead_tail is not None:
        built.lead_tail.uninstall()
    if built.layer_route is not None:
        built.layer_route.uninstall()
    if built.gdn_route is not None:
        built.gdn_route.held = built.gdn_route.pending = None
        if built.gdn_route._installed is not None:
            built.gdn_route.uninstall()
        drop(built.gdn_route.early)
    if built.attention_route is not None and built.attention_route._route_launch is not None:
        built.attention_route.uninstall()
    baseline.restore()
    if step is not None:
        drop(step.zeros, step.out, step.wstore, step.position_tensor if getattr(step, "_own_position", False) else None)
        drop(*(strip["tensor"] for strip in step.strips.values()))
        step.strips, step.sems = {}, None
    table = built.rope_table
    if table is not None and getattr(model, "rope_table", None) is not table:
        drop(table.cos_table, table.sin_table)
    if one is not None:
        drop(one.hub_t, one.act_t, one.residual, one.block, one.proj, one.full_hidden, getattr(one, "spare_t", None))
        for t in one.t.values():
            drop(t["gamma"], t["f"], t["w"])
        for t in one.lead_t.values():
            drop(t["gamma"], t["f"])
        one.t, one.lead_t, one.sems = {}, {}, None
    for name in ("one", "step", "checker", "attention_route", "gdn_route", "layer_route", "lead_tail", "full_row", "ple_proj", "lm_head",
                 "rope_table", "undo_keep", "position_derive"):
        setattr(built, name, None)
    gc.collect()


def pool_qsa_strips() -> Callable[[], None]:
    """While a session runs: ``qlayer.load_strip`` through ``weight_cache``'s pool (a QSA strip by layer and format).
    -> the undo.  Done here and not in qlayer.py, whose source is part of the weight cache's key for the tail-projection
    strips (``weight_cache.Fixed``): an edit there would convert those again."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qlayer
    from models.demos.blackhole.qwen38_flash_next.persistent import weight_cache as wc

    original = qlayer.load_strip
    qlayer.load_strip = lambda mesh, layer, fixed: wc.pooled(("qsa-strip", int(layer), fixed), lambda: original(mesh, layer, fixed))

    def undo() -> None:
        qlayer.load_strip = original

    return undo


# ------------------------------------------------------------------------------------------------ the chips
class ChipRig:
    """``Session``'s adapter on today's model on a mesh: full.py's teacher-forced run, a variant at a time."""

    def __init__(self, a, *, mesh, harness, model, ids, snapshot, reference, out: Path, log, started: float, watchdog: Watchdog, ignore=()):
        from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss

        self.a, self.mesh, self.h, self.model, self.ids = a, mesh, harness, model, list(ids)
        self.snapshot, self.reference, self.out, self.log, self.t0, self.wd, self.ignore = snapshot, reference, out, log, started, watchdog, ignore
        self.first = snapshot.position if snapshot is not None else 0
        self.ops = ss.TtnnOps(mesh)
        self.identity = ss.code_identity()
        self.baseline = Baseline(model)
        self.partial: list = []
        self.state, self.args, self.name = None, None, ""
        self.l1_after_first = None
        self.pool0 = None

    # ---- what a hang record says
    def detail(self) -> dict:
        built = self.partial[0] if self.partial else None
        count = lambda obj: getattr(obj, "launches", None) if obj is not None else None  # noqa: E731
        return {"variant": self.name, "route_launches_enqueued": count(getattr(built, "one", None)),
                "qsa_launches_enqueued": count(getattr(built, "step", None)), "lead_launches_enqueued": count(getattr(built, "lead_tail", None)),
                "note": "with --observe the host reads every layer's residual after its launch, so the last launch enqueued is the one that hung"}

    def probe(self) -> None:
        # full.py's: one step of today's eager body with the hooks in place and the launches left out, on a state of its own
        model = self.model
        probe_state = model.allocate_state()
        prepared = model.prepare_decode_inputs(int(self.ids[0]), probe_state)
        output = model.forward_decode(prepared.input_token_id, probe_state, return_logits=False, retain_hidden=False, retain_hyper_residual=False,
                                      _prepared_inputs=prepared)
        probe_state = output.state
        output.release_tensors()
        prepared.release()
        model.release_state(probe_state)

    def install(self, name: str, args) -> None:
        from models.demos.blackhole.qwen38_flash_next.persistent import full
        from models.demos.blackhole.qwen38_flash_next.persistent import weight_cache as wc
        from models.demos.blackhole.qwen38_flash_next.persistent.serving import install

        self.name, self.args, self.partial, self.state = name, args, [], None
        self.pool0 = (dict(wc.POOL_STATS), len(wc.POOL or {}))
        self.t_install = time.time()
        # not under the watchdog: an install is mostly host work (the strips it loads), and its one device step, the probe,
        # runs today's programs with the launches left out
        install.install(self.model, None, options=install.Options.from_args(args, launches=True), mesh=self.mesh, harness=self.h,
                        probe=self.probe, observe=self.a.observe, checker_rows=len(self.ids) + 96, collect=lambda q, p, state: None,
                        today_qsa=full.TodayQsa(), log=self.log, started=self.t0, partial=self.partial)

    def run(self) -> dict:
        import numpy as np

        from models.demos.blackhole.qwen38_flash_next.persistent import full
        from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss
        from models.demos.blackhole.qwen38_flash_next.persistent import weight_cache as wc

        a, args, model, h, ids, name = self.a, self.args, self.model, self.h, self.ids, self.name
        built = self.partial[0]
        t_installed = time.time()
        self.state = model.allocate_state()
        if self.snapshot is not None:
            # as full.py --load-state: the first token (lead.LeadTail.ready), then the snapshot over that state
            with self.wd.watch(f"{name}: the warm-up step (token 0)", detail=self.detail):
                self.state, _ = full.forced_row(model, h, self.state, int(ids[0]), a.observe, built.gdn_route)
            now = ss.made_with(options=built.options, allocated_context=int(model.allocated_context), context=len(ids), path=a.path, identity=self.identity)
            self.state = ss.restore(self.snapshot, model=model, state=self.state, built=built, ops=self.ops, now=now, ids=ids, ignore=self.ignore,
                                    verify=not a.state_no_verify, log=self.log)
            if built.checker is not None:
                for q, l in enumerate(built.qsa_layers):
                    built.checker.mirror(q, self.state.layers[l].attention, self.first)
        t_restored = time.time()
        rows = []
        for t in range(self.first, len(ids)):
            with self.wd.watch(f"{name}: token {t} (position {t})", detail=self.detail):
                self.state, row = full.forced_row(model, h, self.state, int(ids[t]), a.observe, built.gdn_route)
            rows.append(row)
        arrays = {"ids": np.array(ids[self.first:])}
        if rows:
            arrays.update({key: np.stack([row[key] for row in rows]) for key in rows[0]})
            arrays["logits"] = arrays["logits"].astype(np.float32)
        rec: dict = {"compare": None, "tokens": [self.first, len(ids)]}
        if self.reference is not None:
            rec["compare"] = ss.compare_arrays(self.reference, arrays, self.first)
            rec["compare_line"] = ss.compare_line(rec["compare"]) + f" on tokens {self.first} to {len(ids) - 1}"
            if not ss.all_equal(rec["compare"]):
                np.savez(self.out / f"{name}.npz", **arrays, first_token=np.array(self.first))
        t_checked = time.time()
        if args.time:
            if built.one is not None and args.skip_rout:
                built.one.skip_rout = True  # the timed step reads no layer's residual from DRAM but 0's and 47's
            batches = args.time_batches or 1
            chain_rec: dict = {}
            chain = full.chain_log(args, built, chain_rec, lambda message: self.log(f"[{name}] {message}"))
            with self.wd.watch(f"{name}: the step captured as a trace and {batches} x {args.time} timed launches", detail=self.detail,
                               extra=0.05 * batches * args.time + (0.05 * args.chain_log + 5.0 if chain else 0.0)):
                runs, self.state, untraced, traced = full.traced_step(self.mesh, model, self.state, int(ids[-1]), args.time, batches,
                                                                      **chain)
            rec.update(chain_rec)
            rec.update(us=[float(v) for v in runs], top1_untraced=int(untraced.argmax()), top1_traced=int(traced.argmax()),
                       traced_equals_untraced=bool(np.array_equal(untraced, traced)), programs=int(self.mesh.num_program_cache_entries()))
            if getattr(args, "time_phases", ""):
                # last, as full.py --time-phases: a layer timed alone leaves its state at a point of its own, and the variant's
                # state is released next
                with self.wd.watch(f"{name}: the phase timelines (layers alone, 3 x 200 launches each)", extra=5.0, detail=self.detail):
                    alone = full.layers_alone(self.mesh, h, model, self.state, built, args, int(ids[-1]), full.oracle_residual(a.oracle, len(ids)),
                                              lambda message: self.log(f"[{name}] {message}"))
                rec["layers_timed"] = alone
        hits = {k: wc.POOL_STATS[k] - self.pool0[0][k] for k in ("hit", "miss")}
        rec["weights"] = f"weights: {hits['hit']} tensors kept from the pool, {hits['miss']} loaded"
        rec["phases"] = (f"install {t_installed - self.t_install:.0f} s, restore {t_restored - t_installed:.0f} s, {len(rows)} tokens "
                         f"{t_checked - t_restored:.0f} s, timing {time.time() - t_checked:.0f} s")
        return rec

    def teardown(self) -> str:
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import weight_cache as wc
        from models.demos.blackhole.qwen38_flash_next.persistent.serving import prefill

        def free(tensor):
            if tensor.is_allocated():
                ttnn.deallocate(tensor)

        built, state, self.state = (self.partial[0] if self.partial else None), self.state, None
        ttnn.synchronize_device(self.mesh)
        try:
            if state is not None:
                self.model.release_state(state)  # with the hooks still in: a state of the launches is theirs to check
        finally:
            if built is not None:
                teardown(built, self.model, self.baseline, free=free, kept=wc.pool_tensors())
            self.partial = []
            gc.collect()
        ttnn.synchronize_device(self.mesh)
        left = self.baseline.differing()
        if left:
            raise RuntimeError(f"hooks are still on the model after the teardown: {left[:6]}")
        l1 = prefill.l1_map(self.mesh)
        if self.l1_after_first is None:
            self.l1_after_first = l1
            self.log(f"variants: after the first teardown, {prefill.l1_map_text(self.mesh)}")
            return ""
        if l1 != self.l1_after_first:
            gone, new = sorted(set(self.l1_after_first) - set(l1)), sorted(set(l1) - set(self.l1_after_first))
            return f"L1 NOT AS AFTER THE FIRST TEARDOWN (new buffers {new[:6]}, gone {gone[:6]}): later variants' L1 addresses may differ"
        return ""

    def healthy(self) -> str | None:
        error = getattr(self.model, "_poisoned_error", None)
        return None if error is None else f"today's model is poisoned ({error})"


def main(a, argv: list[str]) -> int:
    """``full.py ... --variants FILE`` (full.main calls this).  -> the exit code."""

    import numpy as np

    from models.demos.blackhole.qwen38_flash_next.persistent import bench, full
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss
    from models.demos.blackhole.qwen38_flash_next.persistent import weight_cache as wc
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import install

    say = lambda message: print(message, flush=True)  # noqa: E731
    if a.path != "hybrid" or a.corpus_item or a.gates or a.save_state or a.state_selfcheck or a.time_layers:
        raise SystemExit("a variant session is the captured prompt's on --path hybrid: not with a long context, --gates, --save-state, "
                         "--state-selfcheck or --time-layers")
    try:
        variants = read_variants(a.variants)
        snapshot = ss.Snapshot(a.load_state) if a.load_state else None
    except (Refused, ss.Refused) as error:
        raise SystemExit(str(error)) from error
    only = {v for v in a.variant_only.split(",") if v}
    unknown = only - {name for name, _ in variants}
    if unknown:
        raise SystemExit(f"--variant-only names {sorted(unknown)}, which {a.variants} does not")
    bench.require_clone_ttnn()
    root = os.path.realpath(os.environ["QWEN38_CACHE_ROOT"])
    if "flash-next-persistent" not in root:
        raise SystemExit(f"QWEN38_CACHE_ROOT={root} is not the spike's own cache")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = np.load(a.oracle)["ids"].tolist()[: a.tokens]
    if snapshot is not None and not 0 < snapshot.position <= len(ids):
        raise SystemExit(f"the snapshot is at position {snapshot.position}; this run has {len(ids)} tokens")
    reference = None
    if a.reference:
        with np.load(a.reference) as z:
            reference = {name: z[name] for name in ss.ARRAYS if name in z.files}
    option_fields = {f.name for f in dataclasses.fields(install.Options)}
    mesh, pool_before, unpool = osh.open_mesh(), wc.POOL, pool_qsa_strips()
    try:
        t0 = time.time()
        h, builder, model = full.build_model(mesh, out, "streamed", a.allocated_context or None)
        say(f"today's model built at {time.time() - t0:.0f} s (hybrid), allocated context {model.allocated_context}; a session of "
            f"{len(variants)} variants{f' from the snapshot at position {snapshot.position}' if snapshot else ' (no snapshot: every variant fills)'}"
            f"{f', watchdog {a.launch_timeout:.0f} s' if a.launch_timeout else ''}")
        wc.POOL = {}  # the weights stay on the mesh from one variant's install to the next
        watchdog = Watchdog(a.launch_timeout, record=out / "hang.json", log=say)  # made here: the child processes alive now are not compilers
        rig = ChipRig(a, mesh=mesh, harness=h, model=model, ids=ids, snapshot=snapshot, reference=reference, out=out, log=say, started=t0,
                      watchdog=watchdog, ignore=tuple(v for v in a.state_ignore.split(",") if v))
        session = Session(rig, variants, parser=full.parser(), base_argv=argv, base=a, option_fields=option_fields, only=only, log=say,
                          results=out / "variants.json", option_error=(install.OptionError, ss.Refused))
        code = session.run()
        ran = [r for r in session.results if r["status"] == "ran"]
        say(f"== variants: {len(ran)} of {len(session.results)} ran, {sum(1 for r in ran if r.get('compare') and ss.all_equal(r['compare']))} bit-equal "
            f"to the reference; exit {code}; results in {out / 'variants.json'}; {time.time() - t0:.0f} s after the mesh opened")
        return code
    finally:
        unpool()
        wc.POOL = pool_before
        osh.close_mesh(mesh)
