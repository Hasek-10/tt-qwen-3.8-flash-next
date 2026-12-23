# SPDX-License-Identifier: Apache-2.0
"""resident_long.py off the chips: the request as full.py's long check, the file's arrays and their comparison with a
reference run's, and ``serve``'s order of work on stand-ins (a fake rig as test_variants', a toy model and step)."""
import json
import time
import types

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import full as F
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
from models.demos.blackhole.qwen38_flash_next.persistent import resident_long as rl
from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss
from models.demos.blackhole.qwen38_flash_next.persistent import variants as V
from models.demos.blackhole.qwen38_flash_next.persistent.serving import install, prefill

# the resident process's own command line (kt-templates/resident.fish on wt/one81-tmp/common81.fish's base), its own flags stripped
BASE = ("--out /o --path hybrid --tail --proj --outproj --fixed bf8 --qsa --fuse --fuse-gdn --fuse-gdn-hold reads --fuse-gdn-split 2 "
        "--fuse-gdn-row-sfpu 2 --fuse-gdn-packed --fuse-gdn-packed-taps --fuse-gdn-gates-first --hub-blocks --fuse-gdn-row-ops --fuse-gdn-out-hub "
        "--expert-fidelity HiFi3 --fuse-gdn-fast-reads --fuse-gdn-rec-merged --one-program --skip-rout --fuse-gdn-norms-paired --ple-full-row "
        "--ple-proj --lm-head logits --helpers 40 --split-links --ple-gate-rows --fuse-gdn-norms-half --fuse-gdn-early "
        "gate_rows,gates_early,state_late,norm_own --lead-tail --one-rect --qsa-three-rects --allocated-context 262144 --qsa-tight-rects --ple-hoist "
        "--ple-pair --qsa-relay --qsa-pack --qsa-tail-proj --observe --time 120 --time-batches 3 --load-state /snap47 --reference /ref51.npz "
        "--launch-timeout 20 --state-ignore commit").split()
FIELDS = {f.name for f in __import__("dataclasses").fields(install.Options)}


# ---- the request
def test_a_request_is_full_pys_long_check_on_the_resident_base():
    p = rl.plan({"state": "/s8k", "reference": "/r.npz"})
    assert (p["name"], p["context"], p["compare"], p["time"], p["today"], p["corpus_item"]) == ("long8192", 8192, 40, 120, True, "long-moby-dick-32704")
    assert p["long"] == ["--qsa-check", "--corpus-item", "long-moby-dick-32704", "--context", "8192", "--qsa-compare", "40", "--time", "120", "--load-state", "/s8k"]
    a = rl.arguments(V, F.parser(), BASE, p, FIELDS)
    assert (a.corpus_item, a.context, a.qsa_compare, a.time, a.load_state, a.qsa_check) == ("long-moby-dick-32704", 8192, 40, 120, "/s8k", True)
    assert not a.observe and not a.reference and not a.time_batches and a.state_ignore == "commit" and a.allocated_context == 262144
    assert a.qsa_pack and a.qsa_relay  # the base's switches stay


def test_a_requests_flags_go_over_the_base_as_a_variants_do():
    p = rl.plan({"state": "/s", "flags": ["!--qsa-three-rects", "--time-batches", "5"], "context": 64, "compare": 8, "time": 10, "today": False, "name": "x"})
    a = rl.arguments(V, F.parser(), BASE, p, FIELDS)
    assert (a.qsa_three_rects, a.time_batches, a.context, a.qsa_compare, a.time, p["today"], p["name"]) == (False, 5, 64, 8, 10, False, "x")


@pytest.mark.parametrize("req", [{}, {"state": "/s", "context": 8191}, {"state": "/s", "context": "8k"}, {"state": "/s", "compare": 0}, {"state": "/s", "time": 0}])
def test_a_request_that_cannot_run_is_refused(req):
    with pytest.raises(rl.Refused):
        rl.plan(req)


@pytest.mark.parametrize("flags", [["--allocated-context", "8192"], ["--tokens", "9"], ["--path", "today"], ["--observe"]])
def test_flags_that_need_another_model_or_run_are_refused(flags):
    with pytest.raises((rl.Refused, V.Refused)):
        rl.arguments(V, F.parser(), BASE, rl.plan({"state": "/s", "flags": flags}), FIELDS)


def test_the_corpus_items_tokens(tmp_path):
    root = tmp_path / "pkg"
    (root / "persistent").mkdir(parents=True)
    (root / "tools/reference").mkdir(parents=True)
    (root / "tools/reference/corpus-q38-ref-v1.jsonl").write_text(
        json.dumps({"item_id": "short", "token_ids": [1, 2]}) + "\n" + json.dumps({"item_id": "long", "token_ids": list(range(100))}) + "\n")
    fake = types.SimpleNamespace(__file__=str(root / "persistent/full.py"))
    assert rl.corpus_ids(fake, "long", 12) == list(range(12))
    for item, n in (("short", 3), ("absent", 1)):
        with pytest.raises(rl.Refused):
            rl.corpus_ids(fake, item, n)


# ---- the file and its comparison
def records(positions, n_q, seed):
    rng = np.random.default_rng(seed)
    return {(p, q): {"out": rng.standard_normal(6).astype(np.float32), "blocks": np.arange(q + 1 + p % 2)} for p in positions for q in range(n_q)}


def test_the_file_has_the_arrays_full_py_saves():
    more, n_q, first = list(range(40)), 12, 8192
    mine, today = records(range(first, first + 40), n_q, 1), records(range(first, first + 40), n_q, 2)
    lx, ly = np.ones((40, 5)), np.zeros((40, 5))
    whole = rl.compare_file(mine, today, more, lx, ly, first, n_q)
    launch = rl.compare_file(mine, None, more, None, ly, first, n_q)
    assert (len(whole), len(launch)) == (1926, 962)  # the reference run's 1,926 arrays; without today's branch the launch's alone
    assert set(launch) < set(whole) and whole["out_rel"].shape == whole["blocks_not_in_todays"].shape == whole["kept_minus_todays"].shape == (40, 12)
    assert whole["logits_launch"].dtype == np.float32 and "out_today_p8231_q11" in whole and "blocks_launch_p8192_q0" in launch
    same = rl.compare_npz(whole, whole)
    assert same == {"of": 1926, "bit_equal": 1926, "different": [], "not_made": 0, "not_in_reference": []} and rl.verdict(same, {"passed": 480, "launches": 480}, True)
    part = rl.compare_npz(whole, launch)
    assert (part["bit_equal"], part["not_made"], part["different"]) == (962, 964, [])
    assert rl.verdict(part, None, False) and not rl.verdict(part, None, True) and not rl.verdict(same, {"passed": 479, "launches": 480}, True)


def test_the_comparison_is_bit_for_bit(tmp_path):
    want = {"a": np.array([0.0, 1.0], np.float32), "b": np.array([1, 2]), "c": np.zeros(3, np.float32), "d": np.zeros(2, np.float32)}
    got = {"a": np.array([-0.0, 1.0], np.float32), "b": np.array([1, 2]), "c": np.zeros(4, np.float32), "e": np.zeros(1)}
    np.savez(tmp_path / "want.npz", **want)
    with np.load(tmp_path / "want.npz") as z:  # the reference is an open npz
        out = rl.compare_npz(z, got)
    assert out == {"of": 4, "bit_equal": 1, "different": ["a", "c"], "not_made": 1, "not_in_reference": ["e"]} and not rl.verdict(out, None, False)
    assert not rl.verdict({"of": 2, "bit_equal": 0, "different": [], "not_made": 2, "not_in_reference": []}, None, False)  # nothing compared is no verdict


# ---- serve, on stand-ins
class Rig:
    note, made = "", []

    def __init__(self, a, **kw):
        self.a, self.kw, self.partial, self.state, self.l1_after_first, self.calls = a, kw, [], None, None, []
        self.wd = types.SimpleNamespace(watch=lambda label, **k: __import__("contextlib").nullcontext())
        self.identity, self.ops, self.ignore, self.probe = {"commit": "x"}, "ops", kw.get("ignore", ()), lambda: None
        Rig.made.append(self)

    def detail(self):
        return {}

    def teardown(self):
        self.calls.append(("teardown", self.state.position if self.state is not None else None))
        self.l1_after_first = self.l1_after_first or [(1, 2)]
        return self.note

    def healthy(self):
        return None


class Model:
    allocated_context = 262144

    def __init__(self):
        self._active_snapshot, self.log, self.trimmed = None, [], []
        attention = types.SimpleNamespace(_release_shared_rows=lambda *, keep: self.trimmed.append(keep))
        self.layers = [types.SimpleNamespace(attention=attention)] * 8

    def allocate_state(self):
        return types.SimpleNamespace(position=0, layers=[types.SimpleNamespace(attention=None)] * 8)

    def prepare_decode_inputs(self, token, state):
        return types.SimpleNamespace(input_token_id=token, release=lambda: None)

    def forward_decode(self, token, state, **kw):
        self.log.append(("warm-up", state.position))
        return types.SimpleNamespace(state=types.SimpleNamespace(position=state.position + 1, layers=state.layers), release_tensors=lambda: None)

    def snapshot_state(self, state):
        self._active_snapshot = state.position
        self.log.append(("snapshot", state.position))
        return state

    def restore_state(self, current, snapshot):
        self._active_snapshot = None
        self.log.append(("rollback", current.position, snapshot.position))
        return snapshot


@pytest.fixture
def stand_ins(monkeypatch, tmp_path):
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module

    model, qsa_layers, box = Model(), [3, 7], {}
    step = types.SimpleNamespace(enabled=True, out=None, selected=lambda: np.arange(3))
    checker = types.SimpleNamespace(active=True, records=[], mirrored=[], mirror=lambda q, attention, upto: checker.mirrored.append((q, upto)),
                                    summary=lambda: {"passed": len(checker.records), "launches": len(checker.records) + box.get("bad_checks", 0)})

    def fake_install(model_, _none, **kw):
        box.update(collect=kw["collect"], today=kw["today_qsa"], checker_rows=kw["checker_rows"], observe=kw["observe"], options=kw["options"])
        built = types.SimpleNamespace(step=step, checker=checker, qsa_layers=qsa_layers, options={"qsa": True})
        kw["partial"].append(built)
        return built

    def fake_forced(model_, tokens, state, first_retains):
        (token,), p = tokens, state.position
        box.setdefault("cache_sizes", set()).add(qsa_module.SHARED_ROW_CACHE)
        for q in range(len(qsa_layers)):
            value = np.full(4, token * 10 + q + box.get("drift", 0.0) * step.enabled, np.float32)
            if box["today"].active:
                assert not step.enabled
                box["today"].records[(p, q)] = {"out": value + 0.5, "blocks": np.arange(2)}
            else:
                assert step.enabled
                step.out = value
                box["collect"](q, p, state)
                checker.records.append((p, q))
        model.log.append(("today" if box["today"].active else "launch", p, bool(first_retains)))
        logits = np.zeros((1, 6), np.float32)
        logits[0, token % 6] = 1
        return logits, types.SimpleNamespace(position=p + 1, layers=state.layers)

    def fake_traced(mesh, model_, state, token, n, batches=3):
        model.log.append(("timed", state.position, token, n, batches, checker.active))
        return [6422.0 + i for i in range(batches)], state, np.arange(6.0), np.arange(6.0)

    Rig.made, Rig.note = [], ""
    box["l1"] = [(1, 2)]
    monkeypatch.setattr(prefill, "l1_map", lambda mesh: list(box["l1"]))
    monkeypatch.setattr(V, "ChipRig", Rig)
    monkeypatch.setattr(install, "install", fake_install)
    monkeypatch.setattr(F, "forced", fake_forced)
    monkeypatch.setattr(F, "traced_step", fake_traced)
    monkeypatch.setattr(ss, "Snapshot", lambda path: types.SimpleNamespace(position=box.get("snapshot_at", 16), path=path))
    monkeypatch.setattr(ss, "restore", lambda snapshot, **kw: (model.log.append(("restore", kw["state"].position, kw["now"]["context"], kw["now"]["corpus_item"], kw["ignore"])),
                                                              types.SimpleNamespace(position=snapshot.position, layers=kw["state"].layers))[1])
    monkeypatch.setattr(rl, "corpus_ids", lambda F_, item, n: list(range(100, 100 + n)))
    monkeypatch.setattr(osh, "download_sharded", lambda t: np.asarray(t))
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    ctx = {"mesh": None, "harness": None, "model": model, "argv": list(BASE), "out": tmp_path, "t0": time.time(), "watchdog": None, "pool": {}, "l1": None}
    return ctx, model, box, checker, qsa_module


REQ = {"kind": "long", "state": "/s16", "context": 16, "compare": 4, "time": 7, "name": "k"}


def test_a_long_request_runs_both_branches_compares_checks_times_and_tears_down(stand_ins, tmp_path):
    ctx, model, box, checker, qsa_module = stand_ins
    cache, lines = qsa_module.SHARED_ROW_CACHE, []
    first = rl.serve({**REQ, "name": "ref"}, ctx, lines.append)  # no reference: the file is written and nothing is judged
    (rec,) = first["results"]
    assert first["dead"] is None and rec["status"] == "ran" and rec["bit_equal"] is None and "arrays" not in rec and rec["context"] == 20
    assert rec["us"] == [6422.0, 6423.0, 6424.0] and rec["qsa_checks"] == {"passed": 8, "launches": 8} and rec["top1_equal"] == 4
    assert model.log == [("warm-up", 0), ("restore", 1, 16, "long-moby-dick-32704", ("commit",)), ("snapshot", 16),
                         *[("today", 16 + t, t == 0) for t in range(4)], ("rollback", 20, 16), *[("launch", 16 + t, False) for t in range(4)],
                         ("timed", 20, 119, 7, 3, False)]
    assert checker.mirrored == [(0, 16), (1, 16)] and box["checker_rows"] == 16 + 4 + 96 and box["observe"] is False
    assert box["cache_sizes"] == {1 << 30} and qsa_module.SHARED_ROW_CACHE == cache  # today's mask rows are never evicted in the check alone
    assert model.trimmed == [cache]  # and trimmed to the usual size after it
    rig = Rig.made[0]
    assert rig.calls == [("teardown", 20)] and rec["teardown"] == {"l1": "as after the first teardown"} and ctx["l1"] == [(1, 2)]
    with np.load(rec["file"]) as z:
        assert len(z.files) == 2 + 2 * 8 + 1 + 3 + 2 * 8 and z["ids"].tolist() == [116, 117, 118, 119] and z["out_rel"].shape == (4, 2)
    assert lines[-1].startswith("LONG ref: 6.423 ms a step at a context of 20 (6.422, 6.423, 6.424); no reference to compare with; 8 of 8 launches consistent")

    second = rl.serve({**REQ, "reference": rec["file"]}, ctx, lines.append)["results"][0]
    assert second["bit_equal"] is True and second["arrays"] == {"of": 38, "bit_equal": 38, "different": [], "not_made": 0, "not_in_reference": []}
    assert "38 of 38 arrays bit-equal, 0 different, 0 not made" in lines[-1]

    box["drift"] = 1.0  # a tree whose launch computes other values
    third = rl.serve({**REQ, "reference": rec["file"]}, ctx, lines.append)["results"][0]
    assert third["status"] == "ran" and third["bit_equal"] is False and "out_launch_p16_q0" in third["arrays"]["different"] and third["arrays"]["bit_equal"] < 38


def test_without_todays_branch_the_launchs_arrays_alone_are_compared(stand_ins):
    ctx, model, box, checker, _ = stand_ins
    whole = rl.serve({**REQ, "name": "ref"}, ctx, lambda m: None)["results"][0]
    model.log.clear()
    rec = rl.serve({**REQ, "today": False, "reference": whole["file"], "name": "fast"}, ctx, lambda m: None)["results"][0]
    assert [e[0] for e in model.log] == ["warm-up", "restore", "launch", "launch", "launch", "launch", "timed"]
    assert rec["bit_equal"] is True and (rec["arrays"]["bit_equal"], rec["arrays"]["not_made"], rec["arrays"]["of"]) == (18, 20, 38) and "top1_equal" not in rec


def test_a_launch_that_is_not_consistent_is_not_bit_equal(stand_ins):
    ctx, model, box, checker, _ = stand_ins
    whole = rl.serve({**REQ, "name": "ref"}, ctx, lambda m: None)["results"][0]
    assert rl.serve({**REQ, "name": "ref", "reference": whole["file"]}, ctx, lambda m: None)["results"][0]["status"] == "refused"  # its own file
    box["bad_checks"] = 1
    rec = rl.serve({**REQ, "reference": whole["file"]}, ctx, lambda m: None)["results"][0]
    assert rec["arrays"]["different"] == [] and rec["bit_equal"] is False


def test_a_snapshot_at_another_position_or_no_state_is_refused_before_any_install(stand_ins):
    ctx, model, box, checker, _ = stand_ins
    box["snapshot_at"] = 12
    for req in (REQ, {"kind": "long"}, {**REQ, "flags": ["--allocated-context", "4096"]}, {**REQ, "reference": "/no/such.npz"}):
        answer = rl.serve(req, ctx, lambda m: None)
        assert answer["dead"] is None and answer["results"][0]["status"] == "refused", req
    assert Rig.made == [] and model.log == [] and "position 12" in rl.serve(REQ, ctx, lambda m: None)["results"][0]["why"]


def test_a_failure_tears_down_and_an_open_snapshot_or_a_changed_l1_map_ends_the_process(stand_ins, monkeypatch):
    ctx, model, box, checker, qsa_module = stand_ins
    cache = qsa_module.SHARED_ROW_CACHE
    monkeypatch.setattr(F, "traced_step", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("the capture failed")))
    answer = rl.serve(REQ, ctx, lambda m: None)
    assert answer["results"][0]["status"] == "failed" and answer["dead"] is None and Rig.made[-1].calls == [("teardown", 20)]
    assert qsa_module.SHARED_ROW_CACHE == cache
    box["l1"] = [(1, 2), (957120, 4), (957184, 4)]  # a pair of four-byte buffers left: a warning, the process serves on
    answer = rl.serve(REQ, ctx, lambda m: None)
    assert answer["dead"] is None and answer["results"][0]["l1_left"] == 2 and ctx["l1_left"] == 2 and ctx["l1"] == box["l1"]
    box["l1"] = [(1, 2), (957120, 4), (957184, 4), (5, 6)]  # anything else ends it
    assert "L1 NOT AS AFTER THE FIRST TEARDOWN" in rl.serve(REQ, ctx, lambda m: None)["dead"]
    box["l1"] = [(1, 2), (957120, 4), (957184, 4)]
    monkeypatch.setattr(model, "restore_state", lambda current, snapshot: (_ for _ in ()).throw(RuntimeError("the rollback failed")))
    answer = rl.serve(REQ, ctx, lambda m: None)
    assert answer["results"][0]["status"] == "failed" and "left today's snapshot open" in answer["dead"] and Rig.made[-1].calls == []
