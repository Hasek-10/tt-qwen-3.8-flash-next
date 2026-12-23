# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""variants.py without a device: the variants' file, which arguments need a new process, the loop over a fake rig (a
refused or failed variant does not stop the rest), the watchdog on a fake clock, the teardown over stand-ins, and the
weight pool.  No device: bin/offchip fast79 py -m pytest -q .../persistent/test_variants.py"""

import dataclasses
import json
import sys
import types

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.qwen38_flash_next.persistent import full, qlayer  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import variants as vs  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import weight_cache as wc  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.serving import install  # noqa: E402

BASE = ["--path", "hybrid", "--out", "x", "--tail", "--proj", "--outproj", "--fixed", "bf8", "--qsa", "--fuse", "--fuse-gdn", "--fuse-gdn-hold", "reads",
        "--helpers", "40", "--lead-tail", "--time", "120", "--variants", "v.txt"]
FIELDS = {f.name for f in dataclasses.fields(install.Options)}
NS = types.SimpleNamespace


# ------------------------------------------------------------------------------------------------ the file and the arguments
def test_the_variants_file(tmp_path):
    f = tmp_path / "v.txt"
    f.write_text("# a session\ncontrol:\nnew: --qsa-tight-rects --ple-hoist  # two switches\n\nless: !--lead-tail --time 60\n")
    assert vs.read_variants(f) == [("control", []), ("new", ["--qsa-tight-rects", "--ple-hoist"]), ("less", ["!--lead-tail", "--time", "60"])]
    for text, why in (("control\n", "name: flags"), ("a: --x\na: --y\n", "twice"), ("# nothing\n", "names no variant"), ("two words: --x\n", "name: flags")):
        f.write_text(text)
        with pytest.raises(vs.Refused, match=why):
            vs.read_variants(f)


def test_a_variants_flags_go_over_the_base():
    p = full.parser()
    a = vs.parse_variant(p, BASE, ["--qsa-tight-rects", "--time", "60"])
    assert a.qsa_tight_rects and a.time == 60 and a.lead_tail and a.fuse_gdn_hold == "reads"
    a = vs.parse_variant(p, BASE, ["!--lead-tail", "!--fuse-gdn-hold", "!--helpers", "!--fixed"])
    assert not a.lead_tail and a.fuse_gdn_hold == "" and a.helpers == 0 and a.fixed == "bf16" and a.fuse_gdn and a.time == 120
    assert vs.strip_flag(p, ["--fuse-gdn-hold", "--fuse"], "--fuse-gdn-hold") == ["--fuse"]  # the flag's value is optional
    with pytest.raises(vs.Refused, match="no such flag"):
        vs.variant_argv(p, BASE, ["!--not-a-flag"])
    with pytest.raises(vs.Refused, match="rejects"):
        vs.parse_variant(p, BASE, ["--fixed", "bf4"])


def test_only_the_wirings_options_change_inside_a_process():
    p = full.parser()
    base = p.parse_args(BASE)
    same = lambda flags: vs.new_process_reasons(base, vs.parse_variant(p, BASE, flags), FIELDS)  # noqa: E731
    assert same([]) == [] and same(["--qsa-tight-rects", "--ple-hoist", "--ple-pair", "--qsa-relay", "--qsa-pack", "--qsa-tail-proj"]) == []
    assert same(["!--helpers", "--fixed", "bf16", "!--lead-tail", "--time", "30", "--time-batches", "3"]) == []
    why = same(["--tokens", "32", "--allocated-context", "262144"])
    assert len(why) == 2 and why[0].startswith("--allocated-context") and why[1].startswith("--tokens")
    assert same(["--path", "today"]) and same(["--corpus-item", "long-moby-dick-32704"]) and same(["--observe"])
    # every argument of full.py is either an option of the wiring, a variant's own, or one that needs a new process
    assert FIELDS - {"launches"} <= set(vars(base)) and set(vs.VARIANT_ARGS) <= set(vars(base))


# ------------------------------------------------------------------------------------------------ the loop
class Rig:
    def __init__(self, poison_after=None, teardown_fails=None, note=None):
        self.calls, self.poison_after, self.teardown_fails, self.note, self.poisoned, self.name = [], poison_after, teardown_fails, note, False, ""

    def install(self, name, args):
        self.name = name
        self.calls.append(("install", name, args.time))
        if args.qsa_pack and not args.qsa_relay:
            raise install.OptionError("--qsa-pack requires --qsa-relay")

    def run(self):
        self.calls.append(("run", self.name))
        if self.name.startswith("boom"):
            self.poisoned = self.name == self.poison_after
            raise RuntimeError("the kernel did not build")
        return {"us": [6088.0] if "control" in self.name else [6022.0], "compare": {"ids": "BIT-EQUAL", "logits": "BIT-EQUAL" if "wrong" not in self.name else "DIFFERENT from token 48 on"},
                "compare_line": "bit-equal (2 arrays)" if "wrong" not in self.name else "1 bit-equal, 1 DIFFERENT: logits", "weights": "weights: 96 kept, 12 loaded"}

    def teardown(self):
        self.calls.append(("teardown", self.name))
        if self.name == self.teardown_fails:
            raise RuntimeError("the state was not released")
        return self.note or ""

    def healthy(self):
        return "today's model is poisoned" if self.poisoned else None


def session(rig, lines, tmp_path, **kw):
    logs = []
    s = vs.Session(rig, lines, parser=full.parser(), base_argv=BASE, base=full.parser().parse_args(BASE), option_fields=FIELDS, log=logs.append,
                   results=tmp_path / "variants.json", option_error=(install.OptionError,), **kw)
    return s, logs


def test_a_refused_or_failed_variant_does_not_stop_the_rest(tmp_path):
    rig = Rig()
    lines = [("control", []), ("odd", ["--qsa-pack"]), ("boom", ["--ple-hoist"]), ("other", ["--tokens", "32"]), ("bad", ["--fixed", "bf4"]),
             ("new", ["--qsa-tight-rects", "--time", "60"]), ("control2", [])]
    s, logs = session(rig, lines, tmp_path)
    assert s.run() == vs.EXIT_DIFFERENT
    assert [r["status"] for r in s.results] == ["ran", "refused", "failed", "refused", "refused", "ran", "ran"]
    assert [c for c in rig.calls if c[0] != "run"] == [
        ("install", "control", 120), ("teardown", "control"), ("install", "odd", 120), ("teardown", "odd"), ("install", "boom", 120),
        ("teardown", "boom"), ("install", "new", 60), ("teardown", "new"), ("install", "control2", 120), ("teardown", "control2")]
    lines_out = [l for l in logs if l.startswith("VARIANT ")]
    assert len(lines_out) == 7
    assert lines_out[0] == "VARIANT control: 6.088 ms a step (6.088); bit-equal (2 arrays); weights: 96 kept, 12 loaded"
    assert lines_out[1] == "VARIANT odd: refused: --qsa-pack requires --qsa-relay"
    assert lines_out[2] == "VARIANT boom: failed: RuntimeError: the kernel did not build"
    assert "needs a new process" in lines_out[3] and "--tokens (51 -> 32)" in lines_out[3] and "rejects" in lines_out[4]
    assert lines_out[5].startswith("VARIANT new: 6.022 ms a step (6.022); bit-equal")
    assert [r["name"] for r in json.loads((tmp_path / "variants.json").read_text())] == [name for name, _ in lines]


def test_all_bit_equal_is_exit_zero_and_a_difference_is_exit_four(tmp_path):
    s, _ = session(Rig(note="L1 NOT AS AFTER THE FIRST TEARDOWN"), [("control", []), ("new", ["--ple-pair"])], tmp_path)
    assert s.run() == vs.EXIT_OK and s.results[1]["teardown"].startswith("L1 NOT")
    s, logs = session(Rig(), [("control", []), ("wrong", ["--ple-pair"])], tmp_path)
    assert s.run() == vs.EXIT_DIFFERENT and "1 DIFFERENT: logits" in logs[-1]
    s, logs = session(Rig(), [("control", []), ("new", []), ("wrong", [])], tmp_path, only=("new",))
    assert s.run() == vs.EXIT_OK and [r["name"] for r in s.results] == ["new"]


def test_a_poisoned_model_or_a_failed_teardown_sends_the_rest_to_a_new_process(tmp_path):
    rig = Rig(poison_after="boom")
    s, logs = session(rig, [("control", []), ("boom", []), ("new", []), ("control2", [])], tmp_path)
    assert s.run() == vs.EXIT_SKIPPED
    assert [r["status"] for r in s.results] == ["ran", "failed", "skipped", "skipped"]
    assert "poisoned" in s.results[2]["why"] and "new process" in logs[-1] and ("install", "new", 120) not in rig.calls
    rig = Rig(teardown_fails="control")
    s, _ = session(rig, [("control", []), ("new", [])], tmp_path)
    assert s.run() == vs.EXIT_SKIPPED and s.results[0]["status"] == "ran" and "teardown after variant control failed" in s.results[1]["why"]
    assert vs.exit_code([{"status": "ran", "compare": None}]) == vs.EXIT_OK  # no reference: nothing differed
    assert vs.result_line({"name": "n", "status": "ran", "us": [], "compare": None}) == "VARIANT n: not timed; not compared (no --reference)"


# ------------------------------------------------------------------------------------------------ the watchdog
def test_the_watchdog_counts_only_the_time_without_a_compiler(tmp_path):
    now, busy, left, logs = [0.0], [False], [], []
    wd = vs.Watchdog(5.0, record=tmp_path / "hang.json", log=logs.append, leave=left.append, clock=lambda: now[0], busy=lambda: busy[0], thread=False)
    with wd.watch("new: token 48 (position 48)", detail=lambda: {"route_launches_enqueued": 2313}):
        busy[0] = True  # the kernels compile for forty seconds
        for _ in range(40):
            now[0] += 1.0
            wd.tick()
        assert not left
        busy[0] = False
        for _ in range(5):
            now[0] += 1.0
            wd.tick()
        assert not left  # five quiet seconds: at the allowance, not past it
        now[0] += 0.5
        wd.tick()
        assert left == [vs.EXIT_HANG]
        wd.tick()
        assert left == [vs.EXIT_HANG]  # once
    rec = json.loads((tmp_path / "hang.json").read_text())
    assert rec["hang"] == "new: token 48 (position 48)" and rec["detail"] == {"route_launches_enqueued": 2313} and rec["seconds_without_a_compiler"] == 5.5
    assert logs and logs[0].startswith("WATCHDOG: new: token 48 (position 48) has not returned after 5.5 s")


def test_a_step_that_returns_disarms_the_watchdog_and_zero_is_off():
    now, left = [0.0], []
    wd = vs.Watchdog(2.0, leave=left.append, clock=lambda: now[0], busy=lambda: False, thread=False)
    with wd.watch("a step"):
        now[0] += 1.0
        wd.tick()
    now[0] += 60.0  # host work between two steps (a restore, a compare) is not a step
    wd.tick()
    with wd.watch("the timed launches", extra=6.0):
        now[0] += 7.0
        wd.tick()
        assert not left
        now[0] += 1.5
        wd.tick()
    assert left == [vs.EXIT_HANG]
    off = vs.Watchdog(0.0, leave=left.append, thread=False)
    with off.watch("anything"):
        off.tick()
    assert left == [vs.EXIT_HANG] and off.busy is None
    assert vs.children() == 0 or vs.children() >= 0  # the scan of /proc runs here


# ------------------------------------------------------------------------------------------------ the teardown
class Tensor:
    def __init__(self, name):
        self.name, self.freed = name, False


def fake_model():
    class Attention:
        def forward_decode(self):
            return "class forward_decode"

    class Gr:
        def read(self):
            return "today's read"

    class Layer:
        def __init__(self):
            self.attention, self.attention_gr, self.ple = Attention(), Gr(), None

        def _route_through_gr_and_moe(self):
            return "today's route"

    layers = [Layer() for _ in range(3)]
    layers[1].ple = NS()
    layers[0].attention.forward_decode = "bound fused variant"  # an instance attribute before any install
    return NS(layers=layers, model_io=NS(lm_head="today's head"))


def test_the_baseline_puts_every_hook_back():
    model = fake_model()
    module = types.ModuleType("fake_module")
    module.HEAD_EARLY, module._deallocate = (), "free"
    base = vs.Baseline(model, modules=(("fake_module", "HEAD_EARLY"), ("fake_module", "_deallocate"), ("fake_module", "PROJECT")), importer=lambda name: module)
    assert base.differing() == []
    model.layers[2]._route_through_gr_and_moe = lambda: "the launch"
    model.layers[0].attention.forward_decode = "the QSA launch"
    model.layers[0].attention._validate_state = lambda state: None
    model.layers[1].attention._step = "deferring"
    model.layers[1].attention_gr.read = lambda: "the tail's block"
    model.layers[1].ple._upload_embedding = "full row"
    model.model_io.lm_head = "fused head"
    module.HEAD_EARLY, module._deallocate, module.PROJECT = ("gate_rows",), "keeping", "ple_proj"
    assert len(base.differing()) == 10
    model.layers[2].attention.cache = "a lazy attribute no install made"
    base.restore()
    assert base.differing() == []
    assert model.layers[2]._route_through_gr_and_moe() == "today's route" and model.layers[1].attention_gr.read() == "today's read"
    assert model.layers[0].attention.forward_decode == "bound fused variant" and model.layers[1].attention.forward_decode() == "class forward_decode"
    assert "_step" not in vars(model.layers[1].attention) and "_upload_embedding" not in vars(model.layers[1].ple)
    assert model.model_io.lm_head == "today's head" and module.HEAD_EARLY == () and module._deallocate == "free" and not hasattr(module, "PROJECT")
    assert model.layers[2].attention.cache == "a lazy attribute no install made"
    # the names are the ones the hooks set: serving.install, oneshot, qstep, gdn_route, lead, ple_row, lm_head
    assert set(vs.PATCHED["attention"]) >= {"forward_decode", "_validate_state", "_all_gather_hidden", "_project", "_out_project", "_step"}


def built_for(model, pooled):
    t = Tensor
    calls = []
    un = lambda name: (lambda: calls.append(name))  # noqa: E731
    one = NS(hub_t=t("hub"), act_t=t("act"), residual=t("residual"), block=t("block"), proj=t("proj"), full_hidden=None, spare_t=None, sems=["s0", "s1"],
             t={0: {"gamma": t("gamma0"), "f": pooled[0], "w": pooled[1]}}, lead_t={0: {"gamma": t("lead gamma"), "f": t("lead f"), "w": pooled[1]}})
    step = NS(zeros=t("zeros"), out=t("out"), wstore=t("wstore"), position_tensor=t("position"), _own_position=True, strips={3: {"tensor": pooled[2]}}, sems=None)
    regions = NS(hub_t=None, xchg_t=None, act_t=one.act_t, xsem="x")
    model.model_io.lm_head = NS(_regions=regions, _token=None, _candidates=None)
    built = install.Installed(options=install.Options(), qsa_position="args", body="eager", one=one, step=step)
    built.lm_head = NS(uninstall=un("lm_head"))
    built.ple_proj = NS(uninstall=un("ple_proj"), _state={1: NS(weights=[t("ple key"), t("ple value")], outputs=[t("ple out")])})
    built.full_row, built.lead_tail, built.layer_route = NS(uninstall=un("full_row")), NS(uninstall=un("lead_tail")), NS(uninstall=un("layer_route"))
    built.gdn_route = NS(uninstall=un("gdn_route"), _installed=("launch", {}), early=None, held=None, pending=None)
    built.attention_route = NS(uninstall=un("attention_route"), _route_launch="launch")
    built.rope_table = NS(cos_table=t("cos"), sin_table=t("sin"))
    return built, calls


def test_the_teardown_frees_what_the_install_allocated_and_keeps_the_pool():
    model = fake_model()
    base = vs.Baseline(model, modules=())
    pooled = [Tensor("strip"), Tensor("experts"), Tensor("qsa strip")]
    built, calls = built_for(model, pooled)
    model.layers[0]._route_through_gr_and_moe = "the launch"
    freed = []
    vs.teardown(built, model, base, free=lambda tensor: freed.append(tensor.name), kept=pooled)
    assert calls == ["lm_head", "ple_proj", "full_row", "lead_tail", "layer_route", "gdn_route", "attention_route"]
    assert sorted(freed) == sorted(["ple key", "ple value", "ple out", "zeros", "out", "wstore", "position", "cos", "sin", "hub", "act", "residual", "block",
                                    "proj", "gamma0", "lead gamma", "lead f"])  # the activation region once: the LM head's is OneShot's
    assert base.differing() == [] and built.one is None and built.step is None and built.lm_head is None


def test_the_teardown_takes_an_install_that_stopped_half_way():
    model = fake_model()
    base = vs.Baseline(model, modules=())
    built = install.Installed(options=install.Options(), qsa_position="args", body="eager")
    vs.teardown(built, model, base, free=lambda tensor: None)  # nothing was built
    one = NS(hub_t=Tensor("hub"), act_t=Tensor("act"), residual=Tensor("residual"), block=Tensor("block"), proj=None, full_hidden=None, sems=[], t={}, lead_t={})
    built = install.Installed(options=install.Options(), qsa_position="args", body="eager", one=one)
    built.gdn_route = NS(uninstall=lambda: (_ for _ in ()).throw(AssertionError("not installed")), _installed=None, early=None, held=None, pending=None)
    freed = []
    vs.teardown(built, model, base, free=lambda tensor: freed.append(tensor.name))
    assert freed == ["hub", "act", "residual", "block"]


def test_install_hands_out_what_it_built_as_soon_as_it_exists():
    model = NS(mesh_device=None, layers=[])
    partial = []
    built = install.install(model, None, options=install.Options(launches=False), partial=partial)
    assert partial == [built]
    assert install.install(model, None, options=install.Options(launches=False)).options == built.options  # the default: no list


# ------------------------------------------------------------------------------------------------ the weight pool
def test_the_pool_is_off_by_default_and_keeps_a_tensor_by_its_key(monkeypatch):
    assert wc.POOL is None
    made = []
    build = lambda: made.append(1) or Tensor(f"t{len(made)}")  # noqa: E731
    assert wc.pooled(("experts", 0, "LaunchWeights"), build) is not wc.pooled(("experts", 0, "LaunchWeights"), build) and len(made) == 2
    assert wc.pool_tensors() == []
    monkeypatch.setattr(wc, "POOL", {})
    monkeypatch.setattr(wc, "POOL_STATS", {"hit": 0, "miss": 0})
    a = wc.pooled(("experts", 0, "LaunchWeights"), build)
    assert wc.pooled(("experts", 0, "LaunchWeights"), build) is a and wc.pooled(("experts", 1, "LaunchWeights"), build) is not a
    assert wc.POOL_STATS == {"hit": 1, "miss": 2} and len(made) == 4
    # a QSA strip by layer and format, through qlayer.load_strip while a session has it pooled
    loads = []
    todays = lambda mesh, layer, fixed: loads.append((layer, fixed)) or {"tensor": Tensor(f"strip {layer} {fixed}"), "layer": layer}  # noqa: E731
    monkeypatch.setattr(qlayer, "load_strip", todays)
    undo = vs.pool_qsa_strips()
    s = qlayer.load_strip(None, 3, "bf8")
    assert qlayer.load_strip(None, 3, "bf8") is s and qlayer.load_strip(None, 3, "bf16") is not s and loads == [(3, "bf8"), (3, "bf16")]
    undo()
    assert qlayer.load_strip is todays
    # a fixed-weight strip by layer, launch kind, helpers and format: the second install takes the first's tensor and placement
    wc.POOL[("fixed", 5, (True, 2, True), 40, "bf8")] = (Tensor("strip 5"), [(0, 3)], 7)
    f = wc.Fixed(None, None, None, None, "bf8", layer=5, kind=(True, 2, True), helpers=40)
    assert f.upload(None).name == "strip 5" and (f.info, f.T) == ([(0, 3)], 7)
    assert {t.name for t in wc.pool_tensors()} == {"t3", "t4", "strip 3 bf8", "strip 3 bf16", "strip 5"}
    assert ("fixed", 5, (True, True, True), 40, "bf8") not in wc.POOL  # another launch kind is another strip


def test_full_py_keeps_its_defaults():
    a = full.parser().parse_args(["--path", "hybrid", "--out", "x"])
    assert (a.save_state, a.load_state, a.state_selfcheck, a.reference, a.variants, a.launch_timeout, a.time_batches, a.save_at) == ("", "", 0, "", "", 0.0, 0, -1)
    assert install.Options.from_args(a) == install.Options()
    import inspect

    assert inspect.signature(full.traced_step).parameters["batches"].default == 3
    assert "partial" in inspect.signature(install.install).parameters and inspect.signature(install.install).parameters["partial"].default is None
    assert sys.modules[vs.__name__].EXIT_HANG == 3
