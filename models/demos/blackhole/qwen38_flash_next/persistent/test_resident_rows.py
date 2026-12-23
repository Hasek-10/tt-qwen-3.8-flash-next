# SPDX-License-Identifier: Apache-2.0
"""resident_rows.py off the chips: the request as rows_full's command line, what P_R alone holds, the strips kept from one
request to the next, the timers' numbers, and ``serve``'s order of work on stand-ins (a toy backend as test_rows_full's, a
fake rig as test_variants')."""
import functools
import time
import types

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import hybrid
from models.demos.blackhole.qwen38_flash_next.persistent import resident_rows as rr
from models.demos.blackhole.qwen38_flash_next.persistent import rows_full as rf
from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss
from models.demos.blackhole.qwen38_flash_next.persistent import variants as V
from models.demos.blackhole.qwen38_flash_next.persistent.serving import prefill
from models.demos.blackhole.qwen38_flash_next.persistent.test_rows_full import Toy

BASELINE = ["--observe", "--outer", "both", "--rectangles", "--launch-qkv", "--skip-rout", "--restore-last", "--qsa-three-rects-rows"]


# ---- the request
def test_a_request_is_rows_fulls_command_line():
    p = rr.plan({"rows": 3, "flags": BASELINE}, 51, "/o", "/ref.npz")
    assert (p["name"], p["rows"], p["start"], p["tail"], p["tokens"], p["repeats"], p["parts"]) == ("rows3", 3, 22, 1, 26, 30, False)
    assert p["argv"] == ["--rows", "3", "--start", "22", "--tokens", "26", "--observe", "--outer", "both", "--out", "/o", "--reference", "/ref.npz",
                         "--time-verify", "30", *BASELINE]
    a, layers = rr.parse(rf, p)
    assert (a.rows, a.start, a.tokens, a.time_verify, a.time_verify_parts, a.outer) == (3, 22, 26, 30, 0, "both")
    assert a.rectangles and a.launch_qkv and a.skip_rout and a.restore_last and a.qsa_three_rects_rows and not a.one_program and layers is None


def test_the_tail_is_shorter_than_a_group_and_inside_the_reference():
    assert rr.plan({"rows": 5, "start": 46}, 51, "o", "r")["tail"] == 0
    assert rr.plan({"rows": 2, "tail": 9}, 51, "o", "r")["tail"] == 1  # two more tokens would be a second group
    assert rr.plan({"rows": 5, "tail": 3, "start": 0}, 51, "o", "r")["tokens"] == 8
    p = rr.plan({"rows": 2, "parts": True, "repeats": 7, "name": "x"}, 51, "o", "r")
    assert p["name"] == "x" and p["argv"][-2:] == ["--time-verify-parts", "7"]
    a, layers = rr.parse(rf, p)
    assert (a.time_verify, a.time_verify_parts) == (0, 7)


@pytest.mark.parametrize("req", [{"rows": 1}, {"rows": 6}, {}, {"rows": 3, "start": 49}, {"rows": 2, "repeats": 0}, {"rows": 2, "tail": -1},
                                 {"rows": "three"}, {"rows": 2, "start": -1}])
def test_a_request_that_cannot_run_is_refused(req):
    with pytest.raises(rr.Refused):
        rr.plan(req, 51, "o", "r")


@pytest.mark.parametrize("flags", [["--switch"], ["--accept-schedule", "2,1"], ["--rows", "4"], ["--start", "3"], ["--tokens", "51"], ["--no-such-switch"],
                                   ["--time-verify", "5"], ["--time-verify-parts", "5"], ["--layers", "4"], ["--snap"], ["--outer", "none"], ["--help"],
                                   ["--head-stamps"], ["--head-split", "3"]])
def test_flags_that_change_the_run_are_refused_and_never_exit(flags):
    with pytest.raises(rr.Refused):
        rr.parse(rf, rr.plan({"rows": 3, "flags": flags}, 51, "o", "r"))


def test_rows_fulls_own_main_parses_as_before(tmp_path):
    a, layers, accepts, units = rf.parse(["--rows", "3", "--start", "22", "--tokens", "51", "--observe", "--outer", "both", "--out", str(tmp_path),
                                          "--reference", "r", "--time-verify-parts", "30", "--time-verify-layers", "25,26,27"])
    assert layers == (25, 26, 27) and accepts is None and sum(k == "group" for k, _ in units) == 9 and units[-1] == ("one", [50])
    backend = types.SimpleNamespace()
    rf.configure(backend, a, layers)
    assert (backend.outer, backend.time_verify, backend.time_verify_parts, backend.time_verify_layers) == ("both", 0, 30, (25, 26, 27))
    assert backend.rows_switches == dict(skip_rout=False, restore_last=False, qsa_three_rects=False, head_split=4, head_stamps=False)
    assert (backend.one_program, backend.launch_qkv, backend.layers, backend.timeout) == (False, False, 48, 300.0)


# ---- what P_R alone holds
class Tensor:
    def __init__(self, name, at=None):
        self.name, self.at, self.live = name, at, True


class Slotted:
    __slots__ = ("a", "b")

    def __init__(self, a):
        self.a = a


def is_tensor(x):
    return isinstance(x, Tensor)


def names(ts):
    return sorted(t.name for t in ts)


def test_tensors_are_found_through_containers_attributes_slots_methods_partials_and_closures():
    t = {k: Tensor(k) for k in "abcdefghi"}
    holder = types.SimpleNamespace(x=t["a"], many=[t["b"], (t["c"], {"k": t["d"]})], slotted=Slotted(t["e"]), again=t["a"])
    holder.me = holder  # a cycle

    class Owner:
        def __init__(self):
            self.t = t["f"]

        def method(self):
            return self.t

    cell = t["g"]
    holder.method, holder.partial, holder.closure = Owner().method, functools.partial(print, t["h"], key=t["i"]), lambda: cell
    holder.arrays, holder.module, holder.cls = np.zeros(3), np, Owner
    assert names(rr.tensors_of([holder], is_tensor)) == list("abcdefghi")
    assert names(rr.tensors_of([holder], is_tensor, stop=[holder.slotted, holder.many])) == list("afghi")


def release(rows, keep):
    freed = []

    def free(t):
        t.live = False
        freed.append(t.name)

    counts = rr.release_rows(rows, keep, is_tensor=is_tensor, allocated=lambda t: t.live, free=free, place=lambda t: t.at)
    return sorted(freed), counts


def test_only_what_p_r_alone_holds_is_freed():
    weight, state, strip, pooled = Tensor("weight", ("DRAM", 1)), Tensor("state", ("DRAM", 2)), Tensor("p1 strip", ("DRAM", 3)), Tensor("pooled", ("DRAM", 4))
    model, built = types.SimpleNamespace(layers=[types.SimpleNamespace(w=weight)]), types.SimpleNamespace(one=types.SimpleNamespace(t={0: {"f": strip}}))
    backend = types.SimpleNamespace(model=model, installed=built, state=types.SimpleNamespace(layers=[state]))
    own, gone, alias = Tensor("own rows", ("DRAM", 9)), Tensor("freed before", ("DRAM", 8)), Tensor("the state again", ("DRAM", 2))
    gone.live = False
    rows = types.SimpleNamespace(src=types.SimpleNamespace(_backend=backend, _model=model), sides={0: types.SimpleNamespace(taps=[weight], out=own)},
                                 rig=types.SimpleNamespace(one=built.one, pr=types.SimpleNamespace(strips={0: pooled}), hub_t=gone, cache=alias),
                                 ple_rows=types.SimpleNamespace(state=types.SimpleNamespace(history=Tensor("ple history"))))
    backend.rows = rows
    freed, counts = release(rows, [model, built, backend.state, [pooled]])
    assert freed == ["own rows", "ple history"] and counts == {"freed": 2, "shared": 1, "kept": 4}
    assert all(t.live for t in (weight, state, strip, pooled, alias))


def test_the_launches_module_caches_are_emptied_and_their_own_tensors_freed():
    tap, packed = Tensor("the model's tap"), Tensor("packed taps")
    module = types.SimpleNamespace(_TAPS={(2, 1): ((tap,), packed)}, other={"k": Tensor("not a cache of P_R's")})
    freed = []
    n = rr.release_caches([[tap]], modules={f"{rr.PKG}.x.head": module}, caches=(("x.head", "_TAPS"), ("x.absent", "_TAPS")), is_tensor=is_tensor,
                          allocated=lambda t: t.live, free=lambda t: freed.append(t.name), place=lambda t: t.at)
    assert n == 1 and freed == ["packed taps"] and module._TAPS == {} and len(module.other) == 1
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import head_rows

    assert head_rows._TAPS == {} and [(f"{rr.PKG}.{name}", attr) for name, attr in rr.MODULE_CACHES] == [(head_rows.__name__, "_TAPS")]


def test_a_second_release_frees_nothing():
    own = Tensor("own")
    rows = types.SimpleNamespace(t=own)
    assert release(rows, [])[0] == ["own"] and release(rows, [])[0] == []


# ---- P_R's strips, kept
class Weights:
    def __init__(self, layer, lead=False):
        if lead:
            self.lead_layer = layer
        else:
            self.launch_layer, self.gr, self.with_proj, self.with_out = layer, [0, 1], False, True


def strips_rig(identity="a"):
    calls = {"banks": 0, "chip": 0, "freed": []}

    def fixed_banks(w, plan, banks=None):
        calls["banks"] += 1
        return np.ones(4, np.float32), [(0, 1)], 7

    def per_chip(mesh, t, dtype, mc):
        calls["chip"] += 1
        return Tensor(f"strip {calls['chip']}")

    def rows_strips(one, layers, log=print):
        out = {}
        for l in layers:
            fixed, info, T = fl.fixed_banks(Weights(l), [0, 1, 2], [0, 0, 1])
            out[l] = (fl.per_chip(None, fixed, one.f_dtype, None), info, T)
        fixed, info, T = fl.fixed_banks(Weights(0, lead=True), [0], None)
        out["lead"] = (fl.per_chip(None, fixed, one.f_dtype, None), info, T)
        return out

    RS, fl = types.SimpleNamespace(rows_strips=rows_strips), types.SimpleNamespace(fixed_banks=fixed_banks, per_chip=per_chip)
    wc = types.SimpleNamespace(FIXED_SOURCES=("x.py",), source_identity=lambda paths: {p: identity for p in paths})
    return RS, fl, wc, calls


def test_p_rs_strips_stay_on_the_mesh_for_the_next_request():
    pool, one, logs = {}, types.SimpleNamespace(helpers=[1] * 40, f_dtype="bf8"), []
    RS, fl, wc, calls = strips_rig()
    originals = (RS.rows_strips, fl.fixed_banks, fl.per_chip)
    undo = rr.pool_rows_strips(RS, fl, wc, pool, lambda t: calls["freed"].append(t.name), logs.append)
    first = RS.rows_strips(one, [0, 1])
    assert (calls["banks"], calls["chip"], len(pool)) == (3, 3, 3) and "0 kept" in logs[-1] and "3 laid out" in logs[-1]
    outside = fl.per_chip(None, None, "bf8", None)  # not rows_strips': never pooled
    assert outside.name == "strip 4" and len(pool) == 3
    second = RS.rows_strips(one, [0, 1])  # a second request, the same sources: nothing converted, nothing uploaded
    assert (calls["banks"], calls["chip"]) == (3, 4) and "3 kept" in logs[-1]
    assert all(second[k][0] is first[k][0] and second[k][1:] == ([(0, 1)], 7) for k in first)
    third = RS.rows_strips(one, [1])  # fewer layers: layer 0's strip is another build's
    assert calls["freed"] == [first[0][0].name] and third[1][0] is first[1][0] and len(pool) == 2
    undo()
    assert (RS.rows_strips, fl.fixed_banks, fl.per_chip) == originals
    # a tree whose strip sources differ lays its own out and frees the others
    RS2, fl2, wc2, calls2 = strips_rig(identity="b")
    rr.pool_rows_strips(RS2, fl2, wc2, pool, lambda t: calls["freed"].append(t.name), logs.append)
    RS2.rows_strips(one, [1])
    assert calls2["banks"] == 2 and len(calls["freed"]) == 3 and len(pool) == 2


def test_without_helpers_p_1s_strips_are_p_rs_and_nothing_is_pooled():
    pool = {}
    RS, fl, wc, calls = strips_rig()
    rr.pool_rows_strips(RS, fl, wc, pool, lambda t: None, lambda m: None)
    RS.rows_strips(types.SimpleNamespace(helpers=[], f_dtype="bf8"), [0])
    assert pool == {} and calls["banks"] == 2


def test_a_strips_key_names_its_launch_format_and_sources():
    k = rr.strip_key(Weights(3), [0, 1], [0, 1], "bf8", "id")
    assert k != rr.strip_key(Weights(4), [0, 1], [0, 1], "bf8", "id") and k != rr.strip_key(Weights(3), [0, 1], [0, 1], "bf16", "id")
    assert k != rr.strip_key(Weights(3), [0, 1], [0, 1], "bf8", "other") and k != rr.strip_key(Weights(3, lead=True), [0, 1], [0, 1], "bf8", "id")


# ---- the timers' numbers
def test_the_timers_batches_and_parts_are_recorded_and_put_back():
    h = types.SimpleNamespace(traced=lambda *a: ([3.0, 1.0, 2.0], True))
    rt = types.SimpleNamespace(parts=lambda *a: {"layers1-47": 9.0, "whole": 10.0, "none": None})
    originals = (h.traced, rt.parts)
    t = rr.Timings(h, rt)
    assert h.traced(1, 2) == ([3.0, 1.0, 2.0], True) and rt.parts()["whole"] == 10.0
    assert t.batches == [[3.0, 1.0, 2.0]] and t.parts == {"layers1-47": 9.0, "whole": 10.0}
    t.undo()
    assert (h.traced, rt.parts) == originals


# ---- serve, on stand-ins
class FakeRows:
    def __init__(self):
        self.inside = True


class ToyChip(Toy):
    """test_rows_full's toy model as rows_full.ChipBackend: its first group builds 'P_R' and times the pass."""

    fail_in_group = False
    made = []

    def __init__(self, model, state, installed, harness, mesh):
        super().__init__()
        self.rows, self.installed = None, installed
        ToyChip.made.append(self)

    def group(self, tokens, position, observe):
        self.rows = self.rows or FakeRows()
        if self.fail_in_group:
            raise RuntimeError("a launch's buffers do not fit")
        out = super().group(tokens, position, observe)
        hybrid.traced(None, None, self.time_verify, None)
        return out

    def restore(self):
        super().restore()
        self.rows.inside = False


class FakeRig:
    note = ""
    made = []

    def __init__(self, a, **kw):
        self.a, self.kw, self.partial, self.state, self.l1_after_first, self.calls, self.t_install = a, kw, [], None, None, [], 0.0
        self.wd = types.SimpleNamespace(watch=lambda label, **k: __import__("contextlib").nullcontext())
        self.model, self.ops, self.identity = kw["model"], "ops", {"commit": "c"}
        FakeRig.made.append(self)

    def detail(self):
        return {}

    def install(self, name, args):
        self.partial, self.t_install = [types.SimpleNamespace(options={"qsa": True}, checker=None)], time.time()
        self.calls.append("install")

    def teardown(self):
        self.calls.append(("teardown", self.state))
        self.l1_after_first = self.l1_after_first or [(1, 2)]
        return self.note

    def healthy(self):
        return None


@pytest.fixture
def stand_ins(monkeypatch, tmp_path):
    ids = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3]
    reference = rf.run(Toy(), ids, 1, 0, observe=True)
    left = []

    def leave_rows(backend, keep, mesh, log=print):
        left.append((backend.rows.inside, len(keep)))
        backend.rows = None
        return {"freed": 5, "shared": 0, "kept": 9, "cached": 36, "semaphores": [5, 70]}

    saved = {}

    def save(directory, *, state, made, ids, **kw):  # state_snapshot.save: the toy's chain and position, a manifest on disk
        if box.get("no_save"):
            raise OSError("the disk is full")
        saved[str(directory)] = (state, ToyChip.made[-1].position, made["context"])
        directory.mkdir(parents=True)
        (directory / ss.MANIFEST).write_text("{}")

    def restore(snapshot, *, state, ignore, verify, **kw):
        backend = ToyChip.made[-1]
        assert backend.calls == [("step", 0)] and ignore == ("commit",) and verify  # the first token ran, as full.py --load-state
        backend.position = snapshot.position
        return saved[snapshot.directory][0]

    box = {"l1": [(1, 2)]}
    FakeRig.made, FakeRig.note, ToyChip.fail_in_group, ToyChip.made = [], "", False, []
    monkeypatch.setattr(prefill, "l1_map", lambda mesh: list(box["l1"]))
    monkeypatch.setattr(ss, "save", save)
    monkeypatch.setattr(ss, "restore", restore)
    monkeypatch.setattr(ss, "Snapshot", lambda directory: types.SimpleNamespace(directory=str(directory), position=saved[str(directory)][1] + box.get("moved", 0)))
    monkeypatch.setattr(V, "ChipRig", FakeRig)
    monkeypatch.setattr(rf, "ChipBackend", ToyChip)
    monkeypatch.setattr(rr, "leave_rows", leave_rows)
    monkeypatch.setattr(hybrid, "traced", lambda mesh, body, n, download: ([10.0 + n, 11.0, 12.0], True))
    ctx = {"mesh": None, "harness": None, "model": types.SimpleNamespace(allocate_state=lambda: "empty", allocated_context=64), "ids": ids,
           "reference": reference, "reference_path": "ref.npz", "out": tmp_path, "t0": time.time(), "watchdog": None, "pool": {}, "l1": None, "box": box}
    return ctx, left


def test_a_rows_request_runs_checks_times_and_takes_p_r_down(stand_ins):
    ctx, left = stand_ins
    lines = []
    answer = rr.serve({"kind": "rows", "rows": 3, "start": 6, "repeats": 4, "flags": BASELINE}, ctx, lines.append)
    (rec,), rig = answer["results"], FakeRig.made[0]
    assert answer["dead"] is None and rec["status"] == "ran" and rec["bit_equal"] and set(rec["compare"]) == {"ids", "logits", "hidden", "final", "layers"}
    assert (rec["name"], rec["rows"], rec["start"], rec["tokens"], rec["us"]) == ("rows3", 3, 6, [0, 10], [14.0, 11.0, 12.0])
    assert left == [(False, 7)]  # the tail's one-row step ran the restore program first
    assert rig.calls[0] == "install" and rig.calls[1][0] == "teardown" and rig.calls[1][1] is not None
    assert rec["teardown"]["freed"] == 5 and "teardown: 41 tensors freed" in lines[-1] and rec["teardown"]["l1"] == "as after the first teardown" and ctx["l1"] == [(1, 2)]
    assert hybrid.traced(None, None, 1, None)[0] == [11.0, 11.0, 12.0]  # the timers' hooks are off again
    assert lines[-1].startswith("ROWS rows3: 0.012 ms a verify pass at 3 rows from position 6") and "bit-equal (5 arrays, tokens 0 to 9)" in lines[-1]
    assert "--one-rect" not in rf.SERVED and rig.a.one_rect and rig.a.qsa_three_rects  # --rectangles: P_1's two switches
    assert rec["reached"].startswith("6 one-row steps, saved in") and rec["state"] == str(ctx["out"] / "rows" / "state6")
    assert [c[0] for c in ToyChip.made[0].calls] == ["step"] * 6 + ["group", "commit", "restore", "step"]


def test_the_next_request_restores_the_state_at_its_start_in_place_of_the_steps(stand_ins):
    ctx, left = stand_ins
    first = rr.serve({"rows": 3, "start": 6}, ctx, lambda m: None)["results"][0]
    lines = []
    rec = rr.serve({"rows": 2, "start": 6, "name": "again"}, ctx, lines.append)["results"][0]
    assert rec["status"] == "ran" and rec["bit_equal"] and rec["reached"] == f"restored from {first['state']}" and rec["tokens"] == [6, 9]
    assert [c[0] for c in ToyChip.made[1].calls] == ["step", "group", "commit", "restore", "step"]  # the first token, then the group at 6
    assert ToyChip.made[1].calls[1] == ("group", 6, 2) and "bit-equal (5 arrays, tokens 6 to 8)" in lines[-1]
    other = rr.serve({"rows": 2, "start": 4}, ctx, lambda m: None)["results"][0]  # another start: its own steps and its own snapshot
    assert other["reached"].startswith("4 one-row steps, saved in") and other["state"].endswith("state4") and other["tokens"] == [0, 7]
    given = rr.serve({"rows": 2, "start": 6, "state": other["state"]}, ctx, lambda m: None)["results"][0]  # a snapshot at another position
    assert given["status"] == "refused" and "is at position 4" in given["why"]
    ctx["reference"] = {**ctx["reference"], "hidden": ctx["reference"]["hidden"] + 1}
    rec = rr.serve({"rows": 2, "start": 6}, ctx, lambda m: None)["results"][0]
    assert rec["bit_equal"] is False and rec["compare"]["hidden"] == "DIFFERENT, first differing token 6" and rec["compare"]["logits"] == "BIT-EQUAL"


def test_a_state_that_cannot_be_saved_does_not_stop_the_request(stand_ins):
    ctx, _ = stand_ins
    ctx["box"]["no_save"] = True
    said = []
    rec = rr.serve({"rows": 2, "start": 4}, ctx, said.append)["results"][0]
    assert rec["status"] == "ran" and rec["bit_equal"] and rec["reached"] == "4 one-row steps (not saved: OSError)" and any("was not saved" in m for m in said)


def test_p_rs_semaphores_are_let_go_by_name_and_p_1s_are_not():
    p1, route, qsa = ["p1 a", "p1 b"], ["route a", "route b"], ["qsa a", "qsa b"]
    alias = route  # another name for the rig's list
    rig = types.SimpleNamespace(sems=route, step=types.SimpleNamespace(sems=qsa), one=types.SimpleNamespace(sems=p1), p1_l1={"sems": p1})
    addresses, others = rr.drop_semaphores(types.SimpleNamespace(rig=rig), address=lambda s: len(s) * 64, referrers=lambda s: [route, {"held": s}])
    assert addresses == [448, 448, 320, 320] and others == ["dict", "list"]
    assert rig.sems is None and rig.step.sems is None and alias == [] and qsa == [] and rig.one.sems == ["p1 a", "p1 b"]
    assert rr.drop_semaphores(types.SimpleNamespace(rig=rig)) == ([], [])  # a second time: nothing left
    shared = types.SimpleNamespace(sems=p1, step=types.SimpleNamespace(sems=None), one=types.SimpleNamespace(sems=p1), p1_l1={})
    assert rr.drop_semaphores(types.SimpleNamespace(rig=shared)) == ([], []) and p1 == ["p1 a", "p1 b"]  # P_R still in: OneShot's list is the rig's


def test_without_a_tail_p_r_is_still_in_at_the_teardown(stand_ins):
    ctx, left = stand_ins
    answer = rr.serve({"rows": 2, "start": 4, "tail": 0}, ctx, lambda m: None)
    assert answer["results"][0]["status"] == "ran" and left == [(True, 7)] and answer["dead"] is None


def test_a_difference_from_the_reference_is_reported_not_bit_equal(stand_ins):
    ctx, _ = stand_ins
    ctx["reference"] = {**ctx["reference"], "logits": ctx["reference"]["logits"] + 1}
    rec = rr.serve({"rows": 2, "start": 4}, ctx, lambda m: None)["results"][0]
    assert rec["status"] == "ran" and rec["bit_equal"] is False and rec["compare"]["logits"].startswith("DIFFERENT, first differing token 0")
    assert rec["compare"]["layers"] == "BIT-EQUAL"


def test_a_refused_request_installs_nothing(stand_ins):
    ctx, left = stand_ins
    answer = rr.serve({"rows": 3, "start": 4, "flags": ["--switch"]}, ctx, lambda m: None)
    assert answer["dead"] is None and answer["results"][0]["status"] == "refused" and "--switch" in answer["results"][0]["why"]
    assert FakeRig.made == [] and left == []


def test_a_failure_after_p_r_was_built_ends_the_process_without_a_teardown(stand_ins):
    ctx, left = stand_ins
    ToyChip.fail_in_group = True
    answer = rr.serve({"rows": 2, "start": 4}, ctx, lambda m: None)
    assert answer["results"][0]["status"] == "failed" and "after P_R was built" in answer["dead"]
    assert left == [] and FakeRig.made[0].calls == ["install"]


def test_four_byte_buffers_left_are_a_warning_and_the_process_serves_on(stand_ins):
    ctx, _ = stand_ins
    ctx["l1"] = [(1, 2)]
    ctx["box"]["l1"] = [(1, 2), (5, 4), (70, 4)]
    said = []
    answer = rr.serve({"rows": 2, "start": 4}, ctx, said.append)
    rec = answer["results"][0]
    assert answer["dead"] is None and rec["status"] == "ran" and rec["l1_left"] == 2 and rec["teardown"]["l1_left_total"] == 2
    assert rec["teardown"]["l1"].startswith("2 four-byte L1 buffers more") and rec["teardown"]["l1_new_semaphores"] == [5, 70]
    assert ctx["l1"] == [(1, 2), (5, 4), (70, 4)] and ctx["l1_left"] == 2 and any("held by" in m for m in said)
    again = rr.serve({"rows": 2, "start": 4}, ctx, lambda m: None)  # the same map again: clean against the new baseline
    assert again["dead"] is None and "l1_left" not in again["results"][0] and again["results"][0]["teardown"]["l1"] == "as after the first teardown"


def test_the_l1_rule():
    rig, ctx = types.SimpleNamespace(l1_after_first=[(1, 2), (9, 4)]), {}
    assert rr.settle_l1(ctx, rig, [(1, 2), (9, 4)]) == ({"l1": "as after the first teardown"}, None)
    report, why = rr.settle_l1(ctx, rig, [(1, 2), (9, 4), (20, 4), (30, 4)])
    assert why is None and (report["l1_left"], report["l1_left_total"], report["l1_new"]) == (2, 2, [(20, 4), (30, 4)]) and rig.l1_after_first[-1] == (30, 4)
    for worse in ([(1, 2), (9, 4), (20, 4), (30, 4), (40, 4096)], [(1, 2), (20, 4), (30, 4)], [(9, 4), (20, 4), (30, 4), (50, 4)]):  # larger; gone
        report, why = rr.settle_l1(ctx, rig, worse)
        assert why.startswith("L1 NOT AS AFTER THE FIRST TEARDOWN") and report["l1"] == why and ctx["l1_left"] == 2
    ctx["l1_left"] = rr.L1_LEFT_BOUND - 1  # the bound: one more pair is too many
    report, why = rr.settle_l1(ctx, rig, [*rig.l1_after_first, (60, 4), (70, 4)])
    assert "more than the 64 allowed" in why and report["l1_left"] == 2
    assert rr.settle_l1({}, types.SimpleNamespace(l1_after_first=None), [(1, 2)])[1] is None  # the first teardown is the baseline
    unreadable = [("unavailable", "x")]
    assert rr.settle_l1({}, types.SimpleNamespace(l1_after_first=unreadable), list(unreadable))[1] is None


def test_the_owner_of_a_semaphore_left_is_named():
    class GlobalSemaphore:
        def __init__(self, at):
            self.at = at

    class Lines:
        cache = {7: (GlobalSemaphore(128), GlobalSemaphore(192))}

    kept = GlobalSemaphore(64)
    modules = {"models.x.fold": types.SimpleNamespace(_SEMAPHORES={1: types.SimpleNamespace(handles={"a": (kept, GlobalSemaphore(999))})}, Lines=Lines, n=3),
               "os.path": types.SimpleNamespace(elsewhere=GlobalSemaphore(64)), "models.gone": None}
    model = types.SimpleNamespace(ccl=types.SimpleNamespace(sems=[GlobalSemaphore(256)]))
    found = rr.semaphore_owners([64, 128, 256, 512], {"today's model": model}, modules=modules, address=lambda s: s.at)
    assert found == {64: ["models.x.fold._SEMAPHORES"], 128: ["models.x.fold.Lines"], 256: ["today's model"]}


def test_an_l1_map_that_changed_ends_the_process(stand_ins):
    ctx, _ = stand_ins
    ctx["l1"] = [(1, 2)]
    ctx["box"]["l1"] = [(1, 2), (5, 6)]
    answer = rr.serve({"rows": 2, "start": 4}, ctx, lambda m: None)
    assert answer["results"][0]["status"] == "ran" and "L1 NOT AS AFTER THE FIRST TEARDOWN" in answer["dead"]
    assert answer["results"][0]["teardown"]["l1_new_semaphores"] == [5]  # which of the buffers left are P_R's semaphores
    assert answer["results"][0]["teardown"]["l1"].startswith("L1 NOT AS")
