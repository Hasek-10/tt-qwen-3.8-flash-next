# SPDX-License-Identifier: Apache-2.0
"""A rows request of the resident test process (resident.py): the verify pass at R rows (P_R), checked and timed in the
process that keeps today's model loaded, and taken down again.

    {"kind": "rows", "id": ..., "tree": "/path/to/a/worktree", "rows": 3, "flags": ["--rectangles", "--launch-qkv", ...],
     "repeats": 30, "start": 22, "tail": 1, "parts": false, "pool_strips": true, "name": "rows3", "state": "/dir/state22"}

``flags`` are rows_full.py's own switches (its ``parser``): what ``rows_full.py --rows R --start S --tokens S+R+tail --observe
--outer both --time-verify REPEATS FLAGS`` would run is what runs here, on the resident model:

  1. P_1 is installed as rows_full.ChipBackend.served installs it (``rows_full.SERVED``, with ``--rectangles`` its two
     switches), through variants.ChipRig, so the weights come from the resident pool;
  2. the state at ``start`` (22 by default, the position of wt/rows78-tmp/lean78.fish's times) comes from a snapshot of its
     own (``to_start``): ``state`` (default: ``state<start>`` under the process's output directory) is restored if it holds
     one, as full.py --load-state restores (the first token, then the snapshot over that state, read back and compared; a
     second or so in place of a second a token).  If it holds none, the tokens before ``start`` run as one-row steps from an
     empty state, are compared with the reference, and the state is saved there for the requests after.  The snapshot is
     P_1's (``rows_full.SERVED``) at that position; another tree takes it under state_snapshot's own rules (a build that
     differs in arithmetic is refused; the commit is not compared);
  3. one group of R rows at ``start`` on P_R: the observed pass, then rows_time.verify's traced replays of the whole verify
     body (three batches of ``repeats``; with ``parts`` rows_time.parts' pieces first, layers1-47 among them), which compare
     every replay's rows with the observed pass, then the commit;
  4. ``tail`` one-row steps after the restore program (default 1: the switch back to P_1 and the committed state are then
     part of the comparison);
  5. every token's arrays (ids, logits, hidden, final, layers) are compared with the reference's, as rows_full does at its
     end: the group's and the tail's, and the tokens before them when they ran here (``tokens`` in the result);
  6. P_R is taken down: ``leave`` if it is still in, then every device tensor that P_R alone holds is freed
     (``release_rows``, and the launches' module caches: ``release_caches``), its global semaphores are let go by name
     (``drop_semaphores``: L1, which no tensor walk sees), and P_1's install and the state are taken down as after a variant (variants.ChipRig.teardown, whose
     L1 comparison with the first teardown's map says whether the process is as it was).

The answer's one result: ``{"name", "rows", "start", "us": [a batch's us a replay, ...], "parts": {piece: us} (with parts),
"bit_equal", "compare": {array: "BIT-EQUAL" | what differs}, "status": "ran" | "refused" | "failed", "why", "teardown":
{...}, "seconds"}``; the answer's ``dead`` is why the process cannot serve further (None if it can).

What makes the process leave (``dead``, exit 6; the next request starts a new one): a failure after P_R was built (its
launches' state is then unknown; nothing is taken down by hand), a teardown that raises, an L1 map after the teardown that is
not the baseline's in more than four-byte buffers (``settle_l1``: new four-byte buffers alone are a warning, ``l1_left``, up to
64 a process), a poisoned model.  A launch that hangs, or a replay that differs from the observed pass inside a
trace capture, exits 3 as in rows_full.py (the board needs a reset).

P_R's fixed-weight strips without helpers (rows_served.rows_strips: about 800 MiB a chip, about 20 s) stay on the mesh from
one request to the next (``pool_rows_strips``; ``"pool_strips": false`` lays them out anew), keyed as weight_cache keys a
strip: by the layer, the launch kind and the sources the strip's bytes come from, so a tree that changes those gets its own.

Nothing here imports ttnn when the module is imported."""

from __future__ import annotations

import functools
import gc
import importlib
import json
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any, Callable

PKG = __name__.rsplit(".", 1)[0]
DEFAULT_START, DEFAULT_REPEATS, DEFAULT_TAIL = 22, 30, 1
_SKIP_MODULES = ("numpy", "torch")
# the rows launches' module-level caches of device tensors (module under the package, attribute: a dict): P_R's own copies
# beside references to the model's tensors they were made from (head_rows.taps_tensor: a GDN layer's packed taps)
MODULE_CACHES = (("b1.fused_ops.gdn_rows.head_rows", "_TAPS"),)
L1_LEFT_BOUND = 64  # the four-byte L1 buffers a process may gather over its requests before it leaves


class Refused(RuntimeError):
    """A request that cannot run as asked (nothing was installed)."""


# ------------------------------------------------------------------------------------------------ the request
def plan(req: dict, tokens: int, out, reference) -> dict:
    """The request as rows_full.py's command line: {"name", "rows", "start", "tail", "tokens", "repeats", "parts", "argv"}."""

    try:
        rows, start = int(req.get("rows", 0)), int(req.get("start", DEFAULT_START))
        repeats, tail = int(req.get("repeats", DEFAULT_REPEATS)), int(req.get("tail", DEFAULT_TAIL))
    except (TypeError, ValueError) as error:
        raise Refused(f"rows, start, repeats and tail are integers ({error})") from error
    if not 2 <= rows <= 5:
        raise Refused(f"{rows} rows: 2 to 5")
    if repeats < 1:
        raise Refused(f"{repeats} repeats: 1 or more")
    if start < 0 or start + rows > tokens:
        raise Refused(f"a group of {rows} from token {start}: the reference has {tokens} tokens")
    if tail < 0:
        raise Refused(f"a tail of {tail} one-row steps: 0 or more")
    tail = min(tail, rows - 1, tokens - start - rows)  # a tail of R tokens would be a second group
    flags = [str(f) for f in req.get("flags") or []]
    parts = bool(req.get("parts"))
    n = start + rows + tail
    argv = ["--rows", str(rows), "--start", str(start), "--tokens", str(n), "--observe", "--outer", "both", "--out", str(out),
            "--reference", str(reference), "--time-verify-parts" if parts else "--time-verify", str(repeats), *flags]
    state = str(req.get("state") or "") or str(Path(out) / f"state{start}")
    return {"name": str(req.get("name") or f"rows{rows}"), "state": state, "rows": rows, "start": start, "tail": tail, "tokens": n, "repeats": repeats,
            "parts": parts, "argv": argv, "flags": flags}


def parse(RF, p: dict):
    """``plan``'s command line through rows_full's own parser and checks -> (the arguments, --time-verify-layers' layers)."""

    ap = RF.parser()

    def error(message):
        raise Refused(f"rows_full: {message}")

    ap.error = error
    try:
        a, part_layers, accepts, _units = RF.parse(p["argv"], ap)
    except SystemExit as stop:  # --help and the like
        raise Refused(f"rows_full's command line ended the parse ({stop.code})") from stop
    timed = a.time_verify_parts if p["parts"] else a.time_verify
    if (a.rows, a.start, a.tokens, timed) != (p["rows"], p["start"], p["tokens"], p["repeats"]) or bool(a.time_verify_parts) != p["parts"]:
        raise Refused("the flags may not change --rows, --start, --tokens or the timer: they are the request's rows, start, tail, repeats and parts")
    if a.switch or accepts is not None or a.layers != RF.N_LAYERS or a.snap or a.head_stamps:
        raise Refused("a rows request is one whole group and its commit: no --switch, --accept-schedule, --layers, --snap or --head-stamps "
                      "(rows_full.py runs those in a process of its own)")
    return a, part_layers


# ------------------------------------------------------------------------------------------------ what P_R alone holds
def tensors_of(roots, is_tensor: Callable[[Any], bool], stop=()) -> list:
    """Every tensor reachable from ``roots`` through containers, attributes (``__dict__`` and slots), bound methods, partials
    and closures; modules, classes and numpy and torch objects are not entered, nor the objects in ``stop``."""

    seen, out, stack = {id(s) for s in stop}, [], list(roots)
    while stack:
        x = stack.pop()
        if x is None or isinstance(x, (str, bytes, bytearray, int, float, complex, types.ModuleType, type)) or id(x) in seen:
            continue
        seen.add(id(x))
        if is_tensor(x):
            out.append(x)
        elif isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, (list, tuple, set, frozenset)):
            stack.extend(x)
        elif type(x).__module__.split(".")[0] in _SKIP_MODULES:
            continue
        elif isinstance(x, types.MethodType):
            stack += [x.__self__, x.__func__]
        elif isinstance(x, functools.partial):
            stack += [x.func, x.args, x.keywords]
        elif isinstance(x, types.FunctionType):
            stack.extend(c.cell_contents for c in x.__closure__ or () if _filled(c))
        else:
            own = getattr(x, "__dict__", None)
            if isinstance(own, dict):
                stack.extend(own.values())
            for cls in type(x).__mro__:
                for slot in getattr(cls, "__slots__", ()) if isinstance(getattr(cls, "__slots__", ()), (tuple, list)) else ():
                    if isinstance(slot, str) and slot not in ("__dict__", "__weakref__"):
                        try:
                            stack.append(getattr(x, slot))
                        except AttributeError:
                            pass
    return out


def _filled(cell) -> bool:
    try:
        cell.cell_contents
    except ValueError:
        return False
    return True


def release_rows(rows, keep_roots, *, is_tensor, allocated, free, place=lambda t: None) -> dict:
    """Free every device tensor that ``rows`` (a ServedRows that has left) reaches and ``keep_roots`` do not: P_R's own (its
    hubs' rows, the heads' q|k|v tensors, the grouped PLE's state, strips that are not pooled).  A tensor is kept if a keep
    root reaches it, or if it lies where a kept tensor lies (``place(t)``: its buffer's kind and address, None if unknown: two
    objects of one buffer).  A doubt keeps: what is kept by mistake is DRAM left behind, which the answer's numbers show; what
    is freed by mistake would be the model's.  -> the counts."""

    kept = tensors_of(keep_roots, is_tensor)
    kept_ids = {id(t) for t in kept}
    kept_at = {place(t) for t in kept if allocated(t)} - {None}
    counts = {"freed": 0, "shared": 0, "kept": len(kept)}
    for t in tensors_of([rows], is_tensor, stop=[r for r in keep_roots if not isinstance(r, (list, tuple, dict, set))]):
        if id(t) in kept_ids or not allocated(t):
            continue
        if place(t) in kept_at:
            counts["shared"] += 1
            continue
        free(t)
        counts["freed"] += 1
    return counts


def release_caches(keep_roots, modules=None, caches=MODULE_CACHES, **how) -> int:
    """Empty the rows launches' module-level tensor caches (``MODULE_CACHES``) and free what they alone held.  -> the count."""

    modules, freed = sys.modules if modules is None else modules, 0
    for name, attr in caches:
        cache = getattr(modules.get(f"{PKG}.{name}"), attr, None)
        if isinstance(cache, dict) and cache:
            held = list(cache.values())
            cache.clear()
            freed += release_rows(held, keep_roots, **how)["freed"]
    return freed


# ------------------------------------------------------------------------------------------------ the L1 map after a teardown
def settle_l1(ctx: dict, rig, l1: list) -> tuple[dict, str | None]:
    """The L1 map after a request's teardown (``l1``: prefill.l1_map) against the process's baseline (``rig.l1_after_first``).
    -> (what the answer's ``teardown`` says, why the process must leave or None).

    The same map: nothing to say.  New four-byte buffers alone, nothing gone (global semaphores: something made a pair on its
    first use and keeps it): a warning, ``l1_left``; the process serves on and the map with them becomes the baseline, so a
    request that leaves none after it is clean again and one that leaves more is counted, up to ``L1_LEFT_BOUND`` in all.
    They stay where they are, so no later buffer can take their place; whether a later install's own L1 lies where it lay
    before is not known from the map (variants.ChipRig.teardown's note says the same), and the one-row control after such a
    request is the check.  Anything else (a buffer gone, a larger buffer left, the bound passed) ends the process."""

    base = rig.l1_after_first
    if base is None or l1 == base:
        return {"l1": "as after the first teardown"}, None
    new, gone = sorted(set(l1) - set(base)), sorted(set(base) - set(l1))
    total = int(ctx.get("l1_left", 0)) + len(new)
    small = not gone and bool(new) and all(isinstance(a, int) and n == 4 for a, n in new)
    if small and total <= L1_LEFT_BOUND:
        ctx["l1_left"], rig.l1_after_first = total, list(l1)
        return {"l1": f"{len(new)} four-byte L1 buffers more than after the teardown before ({new[:8]}); the process serves on, {total} of "
                      f"{L1_LEFT_BOUND} allowed", "l1_left": len(new), "l1_left_total": total, "l1_new": new[:16]}, None
    note = f"L1 NOT AS AFTER THE FIRST TEARDOWN (new buffers {new[:6]}, gone {gone[:6]})"
    if small:
        note += f": {total} four-byte buffers left in all, more than the {L1_LEFT_BOUND} allowed"
    return {"l1": note, "l1_left": len(new) if small else 0, "l1_new": new[:16]}, note


def semaphore_owners(addresses, roots: dict, modules=None, address=None) -> dict:
    """Who holds a global semaphore at one of ``addresses``: {address: [where]}, searched in ``roots`` (name -> object: the
    model, the harness) and in the globals of the model's and ttnn's modules (and their classes' attributes).  For the log."""

    def is_semaphore(x):
        return type(x).__name__.lower().replace("_", "") in ("globalsemaphore", "meshglobalsemaphore")  # ttnn's is ``global_semaphore``

    wanted, found = {int(a) for a in addresses}, {}
    places = dict(roots)
    for name, module in list((sys.modules if modules is None else modules).items()):
        if module is None or not (name.startswith("models.") or name.startswith("ttnn")):
            continue
        for attr, value in list(vars(module).items()):
            if isinstance(value, types.ModuleType):
                continue
            places[f"{name}.{attr}"] = [value, *(list(vars(value).values()) if isinstance(value, type) else [])]
    for where, value in places.items():
        try:
            for s in tensors_of([value], is_semaphore):
                at = int(address(s))
                if at in wanted:
                    found.setdefault(at, []).append(where)
        except Exception:  # noqa: BLE001 - a report only
            continue
    for container in gc.get_objects() if modules is None else ():  # what no root reaches: any list, tuple or dict that holds one
        if type(container) not in (list, tuple, dict):
            continue
        try:
            for s in (container.values() if type(container) is dict else container):
                if is_semaphore(s) and int(address(s)) in wanted and int(address(s)) not in found:
                    holders = []
                    for r in gc.get_referrers(container)[:8]:
                        if isinstance(r, dict) and "__name__" in r:
                            holders.append(f"module {r['__name__']}")
                        elif isinstance(r, dict):
                            holders += [f"{type(o).__module__}.{type(o).__qualname__}" for o in gc.get_referrers(r)[:4] if getattr(o, "__dict__", None) is r]
                        elif type(r).__name__ != "frame":
                            holders.append(f"{type(r).__module__}.{type(r).__qualname__}")
                    found[int(address(s))] = [f"a {type(container).__name__} of " + (", ".join(sorted(set(holders))[:4]) or "nothing named")]
        except Exception:  # noqa: BLE001 - a report only
            continue
    return found


def after_teardown(ctx: dict, rig, mesh, say, what: str) -> tuple[dict, str | None]:
    """``settle_l1`` on the mesh's map now, and for buffers that are left, who holds them (``semaphore_owners``)."""

    import ttnn

    prefill = importlib.import_module(f"{PKG}.serving.prefill")
    report, why = settle_l1(ctx, rig, prefill.l1_map(mesh))
    if report.get("l1_new"):
        try:
            owners = semaphore_owners([a for a, _ in report["l1_new"]], {"today's model": ctx.get("model"), "the harness": ctx.get("harness")},
                                      address=ttnn.get_global_semaphore_address)
        except Exception as error:  # noqa: BLE001 - a report only
            owners = {"error": repr(error)}
        report["l1_owners"] = {str(k): v[:4] for k, v in owners.items()}
        say(f"resident: after {what}: {report['l1']}; held by: {report['l1_owners'] or 'no object of the model, the harness or a module'}")
    return report, why


# ------------------------------------------------------------------------------------------------ P_R's strips, kept
def strip_key(w, plan, banks, dtype: str, identity: str) -> tuple:
    """A P_R strip's pool key: the launch (or lead) it is for, its plan's size and banks, the format, the sources."""

    lead = getattr(w, "lead_layer", None)
    what = ("lead", int(lead)) if lead is not None else ("launch", int(w.launch_layer), len(w.gr), repr(w.with_proj), repr(w.with_out))
    return ("rows-fixed", *what, len(plan), tuple(banks or ()), dtype, identity)


def pool_rows_strips(RS, fl, wc, pool: dict, free: Callable[[Any], None], log=print) -> Callable[[], None]:
    """While a rows request runs: rows_served.rows_strips takes a strip from ``pool`` when one of the same key is on the mesh
    (``strip_key``) and lays out the others as it does; the strips of another key are freed after it.  ``pool``: key ->
    (tensor, info, T), the resident process's from one request to the next.  -> the undo."""

    import numpy as np

    orig_strips, orig_banks, orig_chip = RS.rows_strips, fl.fixed_banks, fl.per_chip
    st: dict = {"on": False, "key": None, "new": None, "used": set(), "hits": 0, "dtype": "", "identity": None}

    def fixed_banks(w, plan, banks=None):
        if not st["on"]:
            return orig_banks(w, plan, banks)
        if st["identity"] is None:
            st["identity"] = json.dumps(wc.source_identity((*wc.FIXED_SOURCES, "persistent/qlayer.py")), sort_keys=True)
        key = st["key"] = strip_key(w, plan, banks, st["dtype"], st["identity"])
        if key in pool:
            _tensor, info, T = pool[key]
            return np.zeros(0, np.float32), [tuple(x) for x in info], T  # the tensor is on the mesh: per_chip hands it over
        fixed, info, T = orig_banks(w, plan, banks)
        st["new"] = ([tuple(x) for x in info], T)
        return fixed, info, T

    def per_chip(mesh, t, dtype, mc):
        key, st["key"] = st["key"], None
        if not st["on"] or key is None:
            return orig_chip(mesh, t, dtype, mc)
        st["used"].add(key)
        if key in pool:
            st["hits"] += 1
            return pool[key][0]
        tensor = orig_chip(mesh, t, dtype, mc)
        pool[key] = (tensor, *st["new"])
        return tensor

    def rows_strips(one, layers, log=log):
        if not one.helpers:  # P_1's own set is P_R's
            return orig_strips(one, layers, log)
        st.update(on=True, key=None, used=set(), hits=0, dtype=str(one.f_dtype))
        try:
            pr = orig_strips(one, layers, log)
        finally:
            st["on"] = False
        stale = [k for k in pool if k not in st["used"]]
        for k in stale:
            free(pool.pop(k)[0])
        log(f"resident rows: P_R's strips: {st['hits']} kept on the mesh from a request before, {len(st['used']) - st['hits']} laid out"
            f"{f', {len(stale)} of another build freed' if stale else ''}")
        return pr

    RS.rows_strips, fl.fixed_banks, fl.per_chip = rows_strips, fixed_banks, per_chip

    def undo() -> None:
        RS.rows_strips, fl.fixed_banks, fl.per_chip = orig_strips, orig_banks, orig_chip

    return undo


# ------------------------------------------------------------------------------------------------ the timers' numbers
class Timings:
    """What rows_time's timers measured: every traced piece's batches in order (hybrid.traced's; the whole verify body is
    the last), and rows_time.parts' medians."""

    def __init__(self, hybrid, RT):
        self.hybrid, self.RT, self.batches, self.parts = hybrid, RT, [], {}
        self._traced, self._parts = hybrid.traced, RT.parts

        def traced(*args, **kwargs):
            runs, same = self._traced(*args, **kwargs)
            self.batches.append([float(v) for v in runs])
            return runs, same

        def parts(*args, **kwargs):
            us = self._parts(*args, **kwargs)
            self.parts.update({str(k): float(v) for k, v in us.items() if v is not None})
            return us

        hybrid.traced, RT.parts = traced, parts

    def undo(self) -> None:
        self.hybrid.traced, self.RT.parts = self._traced, self._parts


def compare_lines(RF, reference: dict, arrays: dict, n: int, first_token: int = 0, before: dict | None = None) -> dict:
    """rows_full's end-of-run comparison of ``arrays`` (tokens ``first_token`` to ``n`` - 1) with the reference's, and of
    ``before`` (tokens 0 to ``first_token`` - 1, when they ran here): {array: "BIT-EQUAL" | what differs}."""

    out = {}
    for lo, hi, got in ((0, first_token, before), (first_token, n, arrays)):
        if got is None:
            continue
        for k, (same, first) in RF.compare(RF.tokens_of(reference, lo, hi), got).items():
            if not same and out.get(k, "BIT-EQUAL") == "BIT-EQUAL":
                out[k] = "DIFFERENT" + ("" if first is None else f", first differing token {lo + first}")
            out.setdefault(k, "BIT-EQUAL")
    return out


def to_start(RF, ss, backend, rig, ids, start: int, directory, say):
    """The backend's state brought to position ``start``: from the snapshot in ``directory`` if there is one (full.py
    --load-state's order: the first token, then the snapshot over that state), else by the one-row steps before ``start``, whose
    state is then saved there.  -> (those steps' arrays or None, how it got there)."""

    if start == 0:
        return None, "an empty state"
    directory, built, model = Path(directory), rig.partial[0], rig.model
    now = ss.made_with(options=built.options, allocated_context=int(model.allocated_context), context=len(ids), path=rig.a.path, identity=rig.identity)
    if (directory / ss.MANIFEST).is_file():
        snapshot = ss.Snapshot(directory)
        if snapshot.position != start:
            raise Refused(f"the snapshot in {directory} is at position {snapshot.position}; the request's group starts at {start}")
        backend.step(int(ids[0]), 0, True)  # the first GDN launch gives the route its shapes (lead.LeadTail.ready); the row is not kept
        backend.state = ss.restore(snapshot, model=model, state=backend.state, built=built, ops=rig.ops, now=now, ids=ids, ignore=("commit",),
                                   verify=True, log=say)
        if getattr(built, "checker", None) is not None:
            for q, l in enumerate(built.qsa_layers):
                built.checker.mirror(q, backend.state.layers[l].attention, start)
        return None, f"restored from {directory}"
    before = RF.run(backend, ids[:start], 1, start, True)
    try:
        ss.save(directory, state=backend.state, built=built, ops=rig.ops, made=now, ids=ids, log=say)
    except Exception as error:  # noqa: BLE001 - the request goes on from the state it has; the next one fills again
        say(f"resident rows: the state at {start} was not saved in {directory} ({type(error).__name__}: {error})")
        return before, f"{start} one-row steps (not saved: {type(error).__name__})"
    return before, f"{start} one-row steps, saved in {directory}"


# ------------------------------------------------------------------------------------------------ the chips
def dram_free_mib(mesh):
    """The chips' free DRAM in MiB a chip (the allocator's view of chip 0), None if it cannot be read."""

    try:
        import ttnn

        v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        return round(v.total_bytes_free_per_bank * v.num_banks / 2**20, 1)
    except Exception:  # noqa: BLE001 - a report only
        return None


def _place(t):
    try:
        import ttnn

        if t.storage_type() != ttnn.StorageType.DEVICE:
            return None
        return (str(t.memory_config().buffer_type), int(t.buffer_address()))
    except Exception:  # noqa: BLE001 - unknown: the tensor is judged by identity alone
        return None


def _allocated(t) -> bool:
    try:
        return bool(t.is_allocated())
    except Exception:  # noqa: BLE001
        return False


def _free(t) -> None:
    import ttnn

    if _allocated(t):
        ttnn.deallocate(t)


def drop_semaphores(rows, address=None, referrers=None) -> tuple[list, list]:
    """P_R's own global semaphores let go by name: the route hubs' pair (rows_served's rig, ``sems``) and its QsaStep's pair
    (qstep.QsaStep, ``sems``).  Each is four bytes of L1 a core that lives as long as its Python object, and nothing else of
    P_R is L1 after ``leave``; the tensor walk does not see them, and they must not wait for whatever still refers to the rig
    (variants.teardown lets P_1's go the same way: ``one.sems = None``, ``step.sems = None``).  The lists are emptied in place,
    so another name for the same list lets go too.  P_1's own pair, which ``leave`` put back on OneShot, is never touched.
    -> (their L1 addresses, what else referred to a semaphore: type names, for the log)."""

    rig = rows.rig
    theirs = {id(getattr(rig.one, "sems", None)), id((getattr(rig, "p1_l1", None) or {}).get("sems"))} - {id(None)}
    addresses, others = [], []
    for holder in (rig, getattr(rig, "step", None)):
        sems = getattr(holder, "sems", None)
        if not sems or id(sems) in theirs:
            continue
        for s in sems:
            try:
                addresses.append(int(address(s)) if address is not None else None)
                others += [type(r).__name__ for r in (referrers(s) if referrers is not None else []) if r is not sems]
            except Exception:  # noqa: BLE001 - a report only
                pass
        del sems[:]
        holder.sems = None
    return addresses, sorted(set(others))


def leave_rows(backend, keep_roots, mesh, log=print) -> dict:
    """P_R out of the process: the restore program if P_R is still in, then everything P_R alone holds freed."""

    import ttnn

    rows = backend.rows
    if rows.inside:
        rows.leave()
    ttnn.synchronize_device(mesh)
    rows.recurrent, rows.conv, rows.cache = {}, {}, {}  # the served state's own tensors
    rows.rig.cache = rows.rig.keys = None
    how = dict(is_tensor=lambda x: isinstance(x, ttnn.Tensor), allocated=_allocated, free=_free, place=_place)
    counts = release_rows(rows, keep_roots, **how)
    counts["cached"] = release_caches(keep_roots, **how)
    counts["semaphores"], others = drop_semaphores(rows, ttnn.get_global_semaphore_address, gc.get_referrers)
    backend.rows = None
    log(f"resident rows: P_R taken down: {counts['freed']} tensors freed and {counts['cached']} of the launches' module caches, "
        f"{counts['shared']} left where a kept tensor lies; {len(counts['semaphores'])} global semaphores let go at L1 {counts['semaphores']}"
        f"{f' (also referred to by: {others})' if others else ''}")
    return counts


def serve(req: dict, ctx: dict, say) -> dict:
    """One rows request on the resident process's model (resident.serve_one calls this with the weight pool in place).
    -> {"results": [the result], "dead": why the process cannot serve further or None}."""

    V = importlib.import_module(f"{PKG}.variants")
    F = importlib.import_module(f"{PKG}.full")
    RF = importlib.import_module(f"{PKG}.rows_full")
    ss = importlib.import_module(f"{PKG}.state_snapshot")
    install = importlib.import_module(f"{PKG}.serving.install")

    t0 = time.time()
    mesh, model, h = ctx["mesh"], ctx["model"], ctx["harness"]
    reference = ctx["reference"]
    ids = [int(v) for v in reference["ids"]] if "ids" in reference else [int(v) for v in ctx["ids"]]
    out = Path(ctx["out"]) / "rows"
    rec: dict = {"name": str(req.get("name") or f"rows{req.get('rows')}"), "rows": req.get("rows"), "flags": list(req.get("flags") or [])}

    def done(dead=None) -> dict:
        rec["seconds"] = round(time.time() - t0, 1)
        say(result_line(rec))
        return {"results": [rec], "dead": dead}

    try:
        p = plan(req, len(ids), out, ctx.get("reference_path") or "reference.npz")
        a, part_layers = parse(RF, p)
        extra = ("--one-rect", "--qsa-three-rects") if a.rectangles else ()
        p1 = F.parser().parse_args([*RF.SERVED, *extra, "--out", str(out)])  # rows_full.ChipBackend.served's P_1
    except Refused as error:
        rec.update(status="refused", why=str(error))
        return done()
    rec.update(name=p["name"], rows=p["rows"], start=p["start"], tokens=[0, p["tokens"]], repeats=p["repeats"], state=p["state"])
    out.mkdir(parents=True, exist_ok=True)

    RS = importlib.import_module(f"{PKG}.rows_served")
    RT = importlib.import_module(f"{PKG}.rows_time")
    hybrid = importlib.import_module(f"{PKG}.hybrid")
    fl = importlib.import_module(f"{PKG}.layer")
    wc = importlib.import_module(f"{PKG}.weight_cache")
    rig = V.ChipRig(p1, mesh=mesh, harness=h, model=model, ids=ids, snapshot=None, reference=None, out=out, log=say, started=ctx["t0"],
                    watchdog=ctx["watchdog"])
    rig.l1_after_first = ctx.get("l1")
    strips = ctx.setdefault("rows_strips", {})
    dram = [dram_free_mib(mesh)]
    timings = Timings(hybrid, RT)
    unpool = pool_rows_strips(RS, fl, wc, strips, _free, say) if req.get("pool_strips", True) else (lambda: None)
    backend = None
    try:
        rig.install(p["name"], p1)
        t_installed = time.time()
        backend = RF.ChipBackend(model, model.allocate_state(), rig.partial[0], h, mesh)
        RF.configure(backend, a, part_layers)
        step = backend.step

        def watched(token, position, observe):  # a one-row step under the resident watchdog, as a variant's tokens are
            with rig.wd.watch(f"{p['name']}: the one-row step at position {position}", detail=rig.detail):
                return step(token, position, observe)

        backend.step = watched
        before, rec["reached"] = to_start(RF, ss, backend, rig, ids, a.start, p["state"], say)
        t_reached = time.time()
        arrays = RF.run(backend, ids[a.start : p["tokens"]], a.rows, 0, True, first_position=a.start)
        t_ran = time.time()
        rec["tokens"] = [0 if before is not None or a.start == 0 else a.start, p["tokens"]]
        rec["compare"] = compare_lines(RF, reference, arrays, p["tokens"], a.start, before)
        rec["bit_equal"] = all(v == "BIT-EQUAL" for v in rec["compare"].values())
        if not timings.batches:
            raise RuntimeError("the group ran and no timer did (rows_time.verify was not called)")
        rec["us"] = timings.batches[-1]
        if timings.parts:
            rec["parts"] = timings.parts
        rec["status"] = "ran"
        rec["phases"] = (f"install {t_installed - rig.t_install:.0f} s, to position {p['start']} {t_reached - t_installed:.0f} s ({rec['reached']}), "
                         f"the group, its timers and {p['tail']} tail steps {t_ran - t_reached:.0f} s")
    except (Refused, V.Refused, ss.Refused, install.OptionError) as error:
        rec.update(status="refused", why=str(error))
    except Exception as error:  # noqa: BLE001 - a request's failure is its result
        rec.update(status="failed", why=f"{type(error).__name__}: {error}")
        say(f"rows request {p['name']} failed:\n{traceback.format_exc()}")
    finally:
        timings.undo()
        unpool()

    dead = None
    if backend is not None and backend.rows is not None and rec["status"] != "ran":
        # P_R was built and something failed: what its launches left in L1 is not known, so nothing is taken down by hand
        return done(f"the rows request {p['name']} failed after P_R was built ({rec.get('why')}); run the rest in a new process")
    try:
        if backend is not None:
            if backend.rows is not None:
                keep = [model, h, rig, rig.partial[0] if rig.partial else None, backend.state, list(wc.pool_tensors()), [v[0] for v in strips.values()]]
                rec["teardown"] = leave_rows(backend, keep, mesh, say)
            rig.state, backend.state = backend.state, None
        backend = None
        gc.collect()
        rig.teardown()  # its own note compares with the same baseline; settle_l1 decides
        dram.append(dram_free_mib(mesh))
        report, why = after_teardown(ctx, rig, mesh, say, f"the rows request {p['name']}")
        rec.setdefault("teardown", {}).update(report, dram_free_mib=dram)
        if "l1_left" in report:
            rec["l1_left"] = report["l1_left"]
            # which of the buffers left are the semaphores that were let go (still alive then: something holds the objects)
            rec["teardown"]["l1_new_semaphores"] = [v for v in rec["teardown"].get("semaphores", []) if v in {a for a, _ in report["l1_new"]}]
        if why:
            dead = f"after the rows request {p['name']}: {why}; run the rest in a new process"
    except Exception as error:  # noqa: BLE001
        dead = f"the teardown after the rows request {p['name']} failed ({type(error).__name__}: {error}); run the rest in a new process"
        say(f"rows request {p['name']}: the teardown failed:\n{traceback.format_exc()}")
    if dead is None:
        unhealthy = rig.healthy()
        if unhealthy:
            dead = f"after the rows request {p['name']}: {unhealthy}; run the rest in a new process"
    ctx["l1"] = rig.l1_after_first
    return done(dead)


def result_line(rec: dict) -> str:
    """ROWS rows3: 11.336 ms a verify pass at 3 rows (11.336, 11.335, 11.338); bit-equal (5 arrays); ..."""

    head = f"ROWS {rec.get('name')}:"
    if rec.get("status") != "ran":
        return f"{head} {rec.get('status')}: {rec.get('why')}"
    us = sorted(rec["us"])
    compare = rec.get("compare") or {}
    bad = [f"{k} {v}" for k, v in compare.items() if v != "BIT-EQUAL"]
    same = f"bit-equal ({len(compare)} arrays, tokens {rec['tokens'][0]} to {rec['tokens'][1] - 1})" if not bad else f"{len(bad)} DIFFERENT: {'; '.join(bad)}"
    parts = f"; layers1-47 {rec['parts']['layers1-47'] / 1000:.3f} ms" if "layers1-47" in rec.get("parts", {}) else ""
    td = rec.get("teardown") or {}
    return (f"{head} {us[len(us) // 2] / 1000:.3f} ms a verify pass at {rec['rows']} rows from position {rec['start']} "
            f"({', '.join(f'{v / 1000:.3f}' for v in rec['us'])}){parts}; {same}; {rec.get('phases', '')}; teardown: {td.get('freed', 0) + td.get('cached', 0)} tensors freed, "
            f"L1 {td.get('l1', '?')}, DRAM free {td.get('dram_free_mib')} MiB a chip before and after")
