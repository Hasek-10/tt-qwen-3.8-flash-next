# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``serving/install.py`` without a device.

The wiring moved out of ``persistent/full.py`` into ``install.install``; the harness's behavior must not have moved with
it. The equivalence tests below take ``full.py`` as it stood at ``REFERENCE`` (the commit whose harness ran the
README's validated command), execute its wiring block against recording stand-ins for every launch class, and compare
the calls, their order, their arguments and the log lines with what ``install.install`` makes from the same command
line. The stand-ins record; nothing is built, so the test shows that the same objects are asked for in the same order
with the same arguments, not that those objects work (that is the chips' and the mock builds' job).
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import re
import shlex
import subprocess
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.qwen38_flash_next.persistent import attention_route, full, gdn_route, layer_route, lm_head  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import lead as lead_module  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import ple_proj, ple_row, qstep  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.serving import install  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_module  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as fused_gdn_step  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType  # noqa: E402

PERSISTENT = Path(__file__).resolve().parents[1]
REPOSITORY = PERSISTENT.parents[4]
FULL_PY = "models/demos/blackhole/qwen38_flash_next/persistent/full.py"
REFERENCE = "c73cce371f"  # full.py with the wiring inline: the harness that ran the README's validated command
# The harness's switches the reference does not have (their option and flag), off in the README's build.  Each leaves the
# wiring's calls as the reference made them: one_rect changes only the route hub's runtime arguments (OneShot.one_rect,
# b1/REDUCE.md 23), qsa_three_rects only the QSA hub's (QsaStep.three_rects).  The reference parses a command without them.
AFTER_REFERENCE = {
    "one_rect": "--one-rect", "qsa_three_rects": "--qsa-three-rects",
    "qsa_tail_proj": "--qsa-tail-proj",
    "qsa_pack": "--qsa-pack",
    "qsa_relay": "--qsa-relay",
    "ple_pair": "--ple-pair",
    "qsa_tight_rects": "--qsa-tight-rects", "ple_hoist": "--ple-hoist", "ple_fold_stats": "--ple-fold-stats",
    "ple_fold_norms": "--ple-fold-norms",
    "state_trid": "--state-trid",
    "share_conv": "--share-conv",
    "qk_first": "--qk-first",
    "head_ready": "--head-ready",
    "release_reads": "--release-reads",
    "qsa_prefetch_out": "--qsa-prefetch-out",
    "qsa_local_list": "--qsa-local-list",
    "pack_gdn": "--pack-gdn", "pack_tail": "--pack-tail", "early_gu": "--early-gu",
    "hub_tail_early": "--hub-tail-early", "hub_no_keep": "--hub-no-keep", "qsa_out_relay": "--qsa-out-relay", "edge_stamps": "--edge-stamps",
}
# The harness's arguments the reference does not have that are not switches of the wiring (state_snapshot.py, variants.py:
# a state saved and loaded, a reference compared, a variant session), with their defaults: off, and the harness is the
# reference's.
HARNESS_AFTER_REFERENCE = {
    "save_state": "", "save_at": -1, "load_state": "", "state_selfcheck": 0, "state_ignore": "", "state_no_verify": False, "reference": "",
    "time_batches": 0, "variants": "", "resident": "", "resident_idle": 1200.0, "variant_only": "", "launch_timeout": 0.0, "time_phases": "", "chain_log": 0,
}

BEST = ("--tail --proj --outproj --fixed bf8 --qsa --fuse --fuse-gdn --fuse-gdn-hold reads --fuse-gdn-split 2 --fuse-gdn-row-sfpu 2 "
        "--fuse-gdn-packed --fuse-gdn-packed-taps --fuse-gdn-gates-first --hub-blocks --fuse-gdn-row-ops --fuse-gdn-out-hub "
        "--expert-fidelity HiFi3 --fuse-gdn-fast-reads --fuse-gdn-rec-merged --one-program --skip-rout --fuse-gdn-norms-paired "
        "--ple-full-row --ple-proj --lm-head logits --helpers 40 --split-links --ple-gate-rows --fuse-gdn-norms-half "
        "--fuse-gdn-early gate_rows,gates_early,state_late,norm_own --lead-tail")


# ------------------------------------------------------------------------------------------------ the README and the preset
def readme_command() -> list[str]:
    """The arguments of the ``full.py`` command in README.md's "Running it"."""

    text = (PERSISTENT / "README.md").read_text(encoding="utf-8")
    block = re.search(r"python -m models\.demos\.blackhole\.qwen38_flash_next\.persistent\.full (.*?)```", text, re.S)
    assert block, "README.md has no full.py command"
    return shlex.split(block.group(1).replace("\\\n", " "))


def test_the_preset_best_is_the_readmes_command():
    argv = readme_command()
    a = full.parser().parse_args(argv)
    assert a.path == "hybrid"
    options = install.Options.from_args(a)
    # --qsa-check reads the device after every launch: the harness's check, not part of what a server installs
    assert a.qsa_check and not install.PRESETS["best"].qsa_check
    assert dataclasses.replace(options, qsa_check=False) == install.PRESETS["best"]
    assert install.Options.from_args(full.parser().parse_args(["--path", "hybrid", "--out", "x", *BEST.split()])) == install.PRESETS["best"]


def test_the_options_defaults_are_the_harnesss_defaults():
    a = full.parser().parse_args(["--path", "hybrid", "--out", "x"])
    assert install.Options.from_args(a) == install.Options()
    assert install.Options.from_args(a, launches=False) == install.Options(launches=False)


def test_an_unknown_preset_position_or_body_is_refused():
    model = types.SimpleNamespace(mesh_device=None, layers=[])
    for kwargs in ({"preset": "fastest"}, {"qsa_position": "host"}, {"body": "traced"}, {"options": {"tail": True}}):
        with pytest.raises(install.OptionError):
            install.install(model, None, **kwargs)
    with pytest.raises(install.OptionError, match="qsa"):
        install.install(model, None, options=install.Options(), qsa_position="device")


# ------------------------------------------------------------------------------------------------ the recording stand-ins
class World:
    """Stand-ins for every class and function the wiring touches. They record what they are asked, in order."""

    def __init__(self, monkeypatch, *, step_has_position_source: bool = False):
        self.events: list = []
        self.logs: list[str] = []
        self.labels: dict[int, str] = {}
        self.kept: list = []
        self.one = self.step = None
        w = self

        class OneShot:
            def __init__(self, mesh, layers, opts=None, tail=(), proj=(), out=(), defer=False):
                w.event("OneShot", mesh, layers, opts, tail=tail, proj=proj, out=out, defer=defer)
                w.one = self
                self.geo = w.name(types.SimpleNamespace(idle=[(x, y) for y in range(10) for x in range(8)], ctrl=(5, 9)), "geo")
                self.hub = 0x5000
                self.sems = [w.name(object(), "sem0"), w.name(object(), "sem1")]
                self.residual, self.block, self.act_t = w.name(object(), "one.residual"), w.name(object(), "one.block"), w.name(object(), "one.act_t")
                self.helpers, self.skip_rout, self.proj = [], False, None
                self.launch = self.original_launch = w.name(lambda *a, **k: None, "one.launch")
                w.name(self, "one")

            def make_projection_tensor(self, h, gdn):
                w.event("one.make_projection_tensor", h, gdn)
                self.proj = w.name(object(), "one.proj")

            def install(self, layer, index, keep=frozenset(), clone_out=False):
                w.event("one.install", layer, index, keep=keep, clone_out=clone_out)

            def install_read(self, layer):
                w.event("one.install_read", layer)

            def install_project(self, gdn):
                w.event("one.install_project", gdn)

            def install_out(self, gdn):
                w.event("one.install_out", gdn)

            def keep_tensors(self):
                w.event("one.keep_tensors")
                return w.name(lambda: None, "undo_keep")

            def set_helpers(self, cores):
                w.event("one.set_helpers", list(cores))
                self.helpers = [tuple(c) for c in cores]

            def load(self):
                w.event("one.load", skip_rout=self.skip_rout, helpers=len(self.helpers), launch=self.launch)

        class QsaStep:
            if step_has_position_source:
                position_source, position_tensor = "args", None

            def __init__(self, mesh, geo, base, region_bytes, layers, fixed, cos_table, sin_table, load=True, sem_addrs=None):
                w.event("QsaStep", mesh, geo, base, region_bytes, layers, fixed, cos_table, sin_table, load=load, sem_addrs=sem_addrs)
                w.step = self
                self.hub2, self.geo, self.layers, self.enabled = (4, 9), types.SimpleNamespace(rects=[0, 1, 2]), list(layers), True
                self.out = w.name(object(), "step.out")
                w.name(self, "step")

            def install(self, attention, q, block_of, check=None, today=None):
                w.event("step.install", attention, q, block_of(), check=check, today=today)
                self.check = check

            def load(self):
                w.event("step.load", enabled=self.enabled)

        class Checker:
            def __init__(self, step, mesh, rows):
                w.event("Checker", step, mesh, rows)
                w.name(self, "checker")

            def __call__(self, q, p, state):
                w.event("checker()", q, p, state)

        class AttentionRoute:
            def __init__(self, one, step, *, hold=False, hubs=None):
                w.event("AttentionRoute", one, step, hold=hold, hubs=hubs)
                self.ids, self.hold, self.hubs = types.SimpleNamespace(ring=300, handoff=5), hold, dict(hubs or {})
                w.name(self, "attention_route")

            def install(self):
                w.event("attention_route.install")

        heads = [(x, 0) for x in range(8)] + [(x, 1) for x in range(4)]

        class GdnRoute:
            def __init__(self, one, layers, avoid=(), **kw):
                w.event("GdnRoute", one, layers, avoid=avoid, **kw)
                split = kw.get("split", 1)
                self.cores = [(x, y + 2 * k) for k in range(split) for x, y in heads]
                self.ids, self.first, self.hold, self.out_hub = types.SimpleNamespace(handoff=7), ({4, 8} if kw.get("pairs") else set()), kw.get("hold"), kw.get("out_hub")
                w.name(self, "gdn_route")

            def install(self):
                w.event("gdn_route.install")

        class LayerRoute:
            def __init__(self, one, step, gdn, attention, split_links=False):
                w.event("LayerRoute", one, step, gdn, attention, split_links=split_links,
                        position=(getattr(step, "position_source", "absent"), getattr(step, "position_tensor", "absent")))
                self.union = w.name(types.SimpleNamespace(relay=[], hub_extra=[]), "union")
                w.name(self, "layer_route")

            def install(self):
                w.event("layer_route.install")
                return self

        class LeadTail:
            def __init__(self, one, union, layers):
                w.event("LeadTail", one, union, layers)
                w.name(self, "lead_tail")

            def load(self):
                w.event("lead_tail.load")
                return self

            def install(self):
                w.event("lead_tail.install")
                return self

        class FullRow:
            def __init__(self, model):
                w.event("FullRow", model)
                w.name(self, "full_row")

            def install(self):
                w.event("full_row.install")
                return self

        class PleProj:
            def __init__(self, model, act_t):
                w.event("PleProj", model, act_t)
                w.name(self, "ple_proj")

            def install(self):
                w.event("ple_proj.install")
                return self

        class LmHead:
            def __init__(self, model, mode="logits", blocks="today", act_t=None):
                w.event("LmHead", model, mode=mode, blocks=blocks, act_t=act_t)
                w.name(self, "lm_head")

            def install(self):
                w.event("lm_head.install")

        def head_groups(geo, split, avoid=()):
            w.event("head_groups", geo, split, avoid)
            return [[(x, y + 2 * k) for k in range(split)] for x, y in heads]

        def head_cores(geo, avoid=()):
            w.event("head_cores", geo, avoid)
            return list(heads)

        def build_table(mesh_device, mesh_contract, config, allocated_context, cache_dir=None):
            w.event("RoPETable.build", mesh_device, mesh_contract, config, allocated_context, cache_dir=cache_dir)
            return w.name(types.SimpleNamespace(cos_table=w.name(object(), "cos_table"), sin_table=w.name(object(), "sin_table")), "rope_table")

        monkeypatch.setattr(osh, "OneShot", OneShot)
        monkeypatch.setattr(qstep, "QsaStep", QsaStep)
        monkeypatch.setattr(qstep, "Checker", Checker)
        monkeypatch.setattr(attention_route, "AttentionRoute", AttentionRoute)
        monkeypatch.setattr(gdn_route, "GdnRoute", GdnRoute)
        monkeypatch.setattr(gdn_route, "head_groups", head_groups)
        monkeypatch.setattr(gdn_route, "head_cores", head_cores)
        monkeypatch.setattr(layer_route, "LayerRoute", LayerRoute)
        monkeypatch.setattr(lead_module, "LeadTail", LeadTail)
        monkeypatch.setattr(ple_row, "FullRow", FullRow)
        monkeypatch.setattr(ple_proj, "PleProj", PleProj)
        monkeypatch.setattr(lm_head, "LmHead", LmHead)
        monkeypatch.setattr(model_module.Qwen38TTNNRoPETable, "build", staticmethod(build_table))
        monkeypatch.setattr(ttnn, "get_global_semaphore_address", lambda sem: 0x9000 + 4 * int(self.labels[id(sem)][-1]))
        monkeypatch.setattr(fused_gdn_step, "HEAD_EARLY", ("unset",))
        monkeypatch.setattr(fused_ple, "GATE_ROW_SFPU", "unset")
        monkeypatch.setattr(fused_ple, "FOLD_STATS", False)
        monkeypatch.setattr(fused_ple, "FOLD_NORMS", False)
        monkeypatch.setattr(fused_ple, "fold_prepare", lambda mesh: w.event("ple.fold_prepare", mesh))

        self.mesh, self.harness, self.today = self.name(object(), "mesh"), self.name(object(), "harness"), self.name(object(), "today_qsa")
        kinds = (Qwen38TTNNLayerType.GDN, Qwen38TTNNLayerType.GDN, Qwen38TTNNLayerType.GDN, Qwen38TTNNLayerType.QSA) * 12
        layers = []
        for index, kind in enumerate(kinds):
            # a QSA module's generic decode is an instance attribute (the class binds its fused variant there)
            generic = {"forward_decode_generic": self.name(lambda *a, _layer=index, **k: self.event(f"L{_layer}.todays generic attention", *a, **k) or "todays-output",
                                                             f"L{index}.todays_generic")} if kind is Qwen38TTNNLayerType.QSA else {}
            attention = self.name(types.SimpleNamespace(**generic), f"L{index}.attention")
            layers.append(self.name(types.SimpleNamespace(layer_type=kind, attention=attention, ple=object() if index == 1 else None), f"L{index}"))
        self.model = self.name(types.SimpleNamespace(
            layers=layers, mesh_device=self.mesh, mesh_contract=self.name(object(), "contract"), config=self.name(object(), "config"),
            allocated_context=32768, rope_table=None, allocate_state=self.allocate_state, prepare_decode_inputs=self.prepare,
            forward_decode=self.forward, release_state=lambda state: self.event("model.release_state", state)), "model")

    # -- the model's eager step (the probe)
    def allocate_state(self):
        self.event("model.allocate_state")
        return self.name(object(), "probe_state")

    def prepare(self, token, state):
        self.event("model.prepare_decode_inputs", token, state)
        return types.SimpleNamespace(input_token_id=token, release=lambda: self.event("prepared.release"))

    def forward(self, token, state, **kw):
        # what the probe is for: the launch is left out and the QSA launch is off while today's step runs
        self.event("model.forward_decode", token, state, launch_left_out=self.one.launch is not self.one.original_launch,
                   launch_returns=self.one.launch(), qsa_launch_enabled=None if self.step is None else self.step.enabled, **kw)
        return types.SimpleNamespace(state=state, release_tensors=lambda: self.event("output.release_tensors"))

    def probe(self):
        """``full.py``'s probe closure."""

        state = self.model.allocate_state()
        prepared = self.model.prepare_decode_inputs(int(11), state)
        output = self.model.forward_decode(prepared.input_token_id, state, return_logits=False, retain_hidden=False, retain_hyper_residual=False,
                                           _prepared_inputs=prepared)
        state = output.state
        output.release_tensors()
        prepared.release()
        self.model.release_state(state)

    # -- recording
    def name(self, obj, label):
        self.labels[id(obj)] = label
        self.kept.append(obj)
        return obj

    def norm(self, value):
        if isinstance(value, (bool, str, type(None), float)):
            return value
        if isinstance(value, int):
            return self.labels.get(value, value)  # an id() of a named object (the keep sets hold ids)
        if id(value) in self.labels:
            return self.labels[id(value)]
        if isinstance(value, (list, tuple)):
            return [self.norm(v) for v in value]
        if isinstance(value, (set, frozenset)):
            return sorted((self.norm(v) for v in value), key=repr)
        if isinstance(value, dict):
            return {repr(self.norm(k)): self.norm(v) for k, v in value.items()}
        if callable(value):
            return "<callable>"
        return f"<{type(value).__name__}>"

    def event(self, what, *args, **kwargs):
        self.events.append((what, [self.norm(a) for a in args], {k: self.norm(v) for k, v in sorted(kwargs.items())}))

    def log(self, message, **_):
        self.logs.append(str(message))

    def final(self, one, step, checker, fused_gdn, one_program, lead_tail, qsa_layers, *, refused: bool):
        """The state the wiring leaves behind, beyond its calls.  A refused wiring hands nothing back: what it left on
        the route launch, the QSA launch and the two module switches is all there is to compare."""

        left = {
            "skip_rout": None if self.one is None else self.one.skip_rout,
            "launch_restored": None if self.one is None else self.one.launch is self.one.original_launch,
            "qsa_launch_enabled": None if self.step is None else self.step.enabled,
            "HEAD_EARLY": fused_gdn_step.HEAD_EARLY, "GATE_ROW_SFPU": fused_ple.GATE_ROW_SFPU,
        }
        if refused:
            return left
        assert one is self.one and step is self.step
        return {**left, "one": self.norm(one), "step": self.norm(step), "checker": self.norm(checker), "gdn_route": self.norm(fused_gdn),
                "layer_route": self.norm(one_program), "lead_tail": self.norm(lead_tail), "qsa_layers": list(qsa_layers)}


# ------------------------------------------------------------------------------------------------ full.py at REFERENCE
def reference_source() -> str:
    out = subprocess.run(["git", "-C", str(REPOSITORY), "show", f"{REFERENCE}:{FULL_PY}"], capture_output=True, text=True, timeout=60)
    if out.returncode:
        pytest.skip(f"git cannot show {REFERENCE}:{FULL_PY}: {out.stderr.strip()[:200]}")
    return out.stdout


def _slice(source: str, first: str, last: str) -> str:
    lines = source.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith(first))
    stop = next(i for i in range(start, len(lines)) if lines[i].startswith(last))
    return textwrap.dedent("\n".join(lines[start:stop]))


def reference_args(source: str, argv: list[str]):
    """The command line parsed by the reference's own parser (it stood inside ``main``)."""

    scope = {"argparse": __import__("argparse"), "osh": osh, "argv": argv}
    exec(compile(_slice(source, "    ap = argparse.ArgumentParser()", "    bench.require_clone_ttnn()"), "full.py@reference parser", "exec"), scope)  # noqa: S102
    return scope["a"]


def run_reference(source: str, world: World, argv: list[str]):
    """The reference's wiring block on the stand-ins. -> (the final state, the message it exited with or None)."""

    tree = ast.parse(source)
    hub_kw_def = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "hub_kw")
    scope = {
        "a": reference_args(source, argv), "model": world.model, "mesh": world.mesh, "h": world.harness, "ids": [11, 12], "t0": 0.0,
        "time": types.SimpleNamespace(time=lambda: 0.0), "print": world.log, "osh": osh, "ttnn": ttnn, "np": np, "types": types,
        "Qwen38TTNNLayerType": Qwen38TTNNLayerType, "TodayQsa": lambda: world.today,
    }
    exec(compile(ast.Module(body=[hub_kw_def], type_ignores=[]), "full.py@reference hub_kw", "exec"), scope)  # noqa: S102
    block = _slice(source, "        one = step = checker = fused_gdn = None", "        if a.gates:")
    exited = None
    try:
        exec(compile(block, "full.py@reference wiring", "exec"), scope)  # noqa: S102
    except SystemExit as error:
        exited = str(error)
    get = scope.get
    if get("step") is not None and getattr(get("step"), "check", None) is not None:
        get("step").check(0, 5, "layer-state")  # what the launch's check does: the checker, then the collector (off here)
    final = world.final(get("one"), get("step"), get("checker"), get("fused_gdn"), get("one_program"), get("lead_tail"), get("qsa_layers"),
                        refused=exited is not None)
    return final, exited


def run_install(world: World, argv: list[str]):
    """``install.install`` as today's ``full.py`` calls it. -> (the final state, the refusal's message or None)."""

    a = full.parser().parse_args(argv)
    exited, built = None, install.Installed(options=install.Options(), qsa_position="args", body="eager")
    try:
        built = install.install(
            world.model, None, options=install.Options.from_args(a, launches=a.path == "hybrid"), mesh=world.mesh, harness=world.harness,
            probe=world.probe, observe=a.observe, checker_rows=(a.context + a.qsa_compare if a.corpus_item else a.tokens) + 96,
            collect=lambda q, p, state: None, today_qsa=world.today, log=world.log, clock=lambda: 0.0, started=0.0)
    except install.OptionError as error:
        exited = str(error)
    if world.step is not None and getattr(world.step, "check", None) is not None:
        world.step.check(0, 5, "layer-state")
    final = world.final(built.one, built.step, built.checker, built.gdn_route, built.layer_route, built.lead_tail, built.qsa_layers,
                        refused=exited is not None)
    return final, exited


COMMANDS = {
    "the README's build": f"--path hybrid {BEST} --qsa-check --allocated-context 262144 --time 120 --time-layers 4,3,44,47",
    "the README's build, observed": f"--path hybrid {BEST} --observe",
    "the README's build at 8K": f"--path hybrid {BEST} --qsa-check --corpus-item long-moby-dick-32704 --context 8192 --qsa-compare 40",
    "the launches alone": "--path hybrid",
    "tail reads": "--path hybrid --tail",
    "tail, projection, output projection": "--path hybrid --tail --proj --outproj --fixed bf8 --f-depth 2",
    "the QSA launch by itself": "--path hybrid --tail --proj --outproj --qsa --qsa-check",
    "fused, today's hubs, pairs": "--path hybrid --tail --proj --outproj --fixed bf8 --qsa --fuse --fuse-hold --fuse-gdn --fuse-gdn-pairs --fuse-gdn-hold",
    "fused GDN without the QSA launch": "--path hybrid --tail --proj --outproj --fuse-gdn --fuse-gdn-norms-paired --fuse-gdn-row-ops --fuse-gdn-row-sfpu 2 --fuse-gdn-norms-trunc",
    "uniform GDN launches": "--path hybrid --tail --proj --outproj --qsa --fuse --fuse-gdn --hub-blocks --fuse-gdn-uniform --skip-rout --fuse-gdn-norms-paired --fuse-gdn-row-ops --fuse-gdn-row-sfpu 2 --fuse-gdn-norms-rne",
    "one program without lead launches": f"--path hybrid {BEST.replace(' --lead-tail', '')}",
    "one program without helpers or split links": "--path hybrid --tail --proj --outproj --qsa --fuse --fuse-gdn --hub-blocks --one-program --lm-head both --lm-head-blocks none",
    "today's path with the PLE row and the LM head": "--path today --ple-full-row --lm-head both --ple-gate-rows --fuse-gdn-early gate_rows",
    "today's path as it is": "--path today",
    "refused: the QSA launch without the tail": "--path hybrid --qsa",
    "refused: skip-rout without hub blocks": "--path hybrid --tail --skip-rout",
    "refused: helpers without one program": "--path hybrid --tail --proj --outproj --helpers 40",
    "refused: too many helpers": f"--path hybrid {BEST.replace('--helpers 40', '--helpers 400')}",
    "refused: fused GDN without the output projection": "--path hybrid --tail --fuse-gdn",
    "refused: uniform without hub blocks": "--path hybrid --tail --proj --outproj --fuse-gdn --fuse-gdn-uniform",
    "refused: one program without the fused attention": "--path hybrid --tail --proj --outproj --qsa --fuse-gdn --hub-blocks --one-program",
    "refused: lead launches without the projection": "--path hybrid --tail --outproj --qsa --fuse --fuse-gdn --hub-blocks --one-program --lead-tail",
    "refused: the PLE projection without the full row": "--path hybrid --tail --outproj --ple-proj",
    "refused: the PLE projection without a launch": "--path today --ple-full-row --ple-proj",
}


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_install_makes_the_calls_the_harness_made(name, monkeypatch):
    argv = [*COMMANDS[name].split(), "--out", "unused"]
    source = reference_source()
    then_argv = [x for x in argv if x not in AFTER_REFERENCE.values()]
    now_args = vars(full.parser().parse_args(argv))
    for k, flag in AFTER_REFERENCE.items():
        assert now_args.pop(k) == (flag in argv)
    for k, default in HARNESS_AFTER_REFERENCE.items():
        assert now_args.pop(k) == default
    assert vars(reference_args(source, then_argv)) == now_args, "the harness's parser changed"
    with monkeypatch.context() as patch:
        then = World(patch)
        final_then, exit_then = run_reference(source, then, then_argv)
    with monkeypatch.context() as patch:
        now = World(patch)
        final_now, exit_now = run_install(now, argv)
    assert (exit_then is not None) == name.startswith("refused"), exit_then
    assert exit_now == exit_then
    for index, (was, is_) in enumerate(zip(then.events, now.events)):
        assert is_ == was, f"call {index} differs"
    assert len(now.events) == len(then.events)
    assert now.logs == then.logs
    assert final_now == final_then
    if name == "the README's build":
        made = [what for what, _, _ in now.events]
        for expected in ("OneShot", "QsaStep", "Checker", "AttentionRoute", "GdnRoute", "LayerRoute", "FullRow", "PleProj", "LmHead", "one.set_helpers"):
            assert expected in made, expected
        assert made.index("model.forward_decode") < made.index("one.load") < made.index("step.load") < made.index("gdn_route.install")


def test_one_rect_sets_the_route_hubs_switch_alone(monkeypatch):
    """``--one-rect`` (b1/REDUCE.md 23): install sets ``OneShot.one_rect`` on the route launch and makes the same calls, logs
    and final state as without it.  The README's build and the preset are the lead build (--lead-tail), which leaves it off."""

    assert not install.Options().one_rect and install.PRESETS["best"].lead_tail and "--lead-tail" in readme_command()
    runs = {}
    for flag in ([], ["--one-rect"]):
        argv = ["--path", "hybrid", *[x for x in BEST.split() if x != "--one-rect"], *flag, "--out", "unused"]
        with monkeypatch.context() as patch:
            world = World(patch)
            final, exited = run_install(world, argv)
        runs[bool(flag)] = (world.events, world.logs, final, exited, getattr(world.one, "one_rect", None))
    assert runs[False][3] is None and runs[False][4] is False and runs[True][4] is True
    assert runs[True][:4] == runs[False][:4]


def test_qsa_three_rects_sets_the_qsa_hubs_switch_alone(monkeypatch):
    """``--qsa-three-rects``: install sets ``QsaStep.three_rects`` on the QSA launch and makes the same calls, logs and final
    state as the README's build without it."""

    runs = {}
    for flag in ([], ["--qsa-three-rects"]):
        argv = ["--path", "hybrid", *BEST.split(), *flag, "--out", "unused"]
        with monkeypatch.context() as patch:
            world = World(patch)
            final, exited = run_install(world, argv)
        runs[bool(flag)] = (world.events, world.logs, final, exited, getattr(world.step, "three_rects", None))
    assert runs[False][3] is None and runs[False][4] is False and runs[True][4] is True
    assert runs[True][:4] == runs[False][:4]


def test_the_harness_calls_install_with_its_own_options_and_probe():
    """``full.main`` hands the whole wiring to ``install.install``: no launch class is built in ``full.py`` itself."""

    tree = ast.parse(textwrap.dedent(inspect.getsource(full.main)))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "install.install"]
    assert len(calls) == 1
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in calls[0].keywords}
    assert [ast.unparse(argument) for argument in calls[0].args] == ["model", "None"]  # the harness allocates its state after
    assert keywords["options"] == "install.Options.from_args(a, launches=a.path == 'hybrid')"
    assert keywords["probe"] == "probe" and keywords["harness"] == "h" and keywords["mesh"] == "mesh" and keywords["observe"] == "a.observe"
    assert "qsa_position" not in keywords and "body" not in keywords  # the harness's body and position: the defaults
    source = inspect.getsource(full)
    for name in ("OneShot(", "QsaStep(", "GdnRoute(", "AttentionRoute(", "LayerRoute(", "LeadTail(", "FullRow(", "PleProj(", "LmHead("):
        assert name not in source, name


# ------------------------------------------------------------------------------------------------ what the server adds
def test_install_without_a_probe_or_a_harness_loads_straight_away(monkeypatch):
    world = World(monkeypatch)
    uploads = []
    monkeypatch.setattr(osh, "upload_sharded", lambda mesh, host: uploads.append((mesh, host)) or "uploaded")
    built = install.install(world.model, None, preset="best", log=world.log, clock=lambda: 0.0)
    made = [what for what, _, _ in world.events]
    assert "model.forward_decode" not in made and not any("fit beside" in line for line in world.logs)
    assert built.one.skip_rout is True and built.step.enabled is True and built.checker is None
    # the projection tensor is uploaded through oneshot.upload_sharded when the caller brings no harness
    harness = world.events[made.index("one.make_projection_tensor")][1][0]
    assert harness == "<SimpleNamespace>"
    # without a checker or a collector no check is handed to the QSA hook: nothing is queued behind a launch
    assert all(kwargs["check"] is None for what, _, kwargs in world.events if what == "step.install")
    assert built.summary() == {
        "launches": True, "qsa_position": "args", "body": "eager", "qsa_layers": list(range(3, 48, 4)), "attention_route": True,
        "gdn_route": True, "layer_route": True, "lead_tail": True, "helpers": 40, "ple_full_row": True, "ple_proj": True, "lm_head": "logits"}


def test_install_reads_the_models_resident_rope_table_when_it_has_one(monkeypatch):
    world = World(monkeypatch)
    world.model.rope_table = world.name(types.SimpleNamespace(cos_table=world.name(object(), "model cos"), sin_table=world.name(object(), "model sin")), "model table")
    built = install.install(world.model, None, preset="best")
    assert "RoPETable.build" not in [what for what, _, _ in world.events]
    step_args = next(args for what, args, _ in world.events if what == "QsaStep")
    assert step_args[6:8] == ["model cos", "model sin"] and built.rope_table is world.model.rope_table


def test_the_device_position_needs_a_qsa_step_that_can_read_it(monkeypatch):
    """Until ``qstep.QsaStep`` has ``position_source``, the device position is refused at install time, before any
    hook is installed and before the weights load; the message names what is missing."""

    world = World(monkeypatch)
    state = types.SimpleNamespace(position=types.SimpleNamespace(scalar=object()))
    with pytest.raises(NotImplementedError) as refused:
        install.install(world.model, state, preset="best", qsa_position="device")
    message = str(refused.value)
    for needed in ("position_source", "position_tensor", "qstep.py", "qc_hub_dm.cpp"):
        assert needed in message, needed
    made = [what for what, _, _ in world.events]
    assert made[-1] == "QsaStep" and "one.install" not in made and "one.load" not in made
    assert not hasattr(world.step, "position_source")


def test_the_device_position_is_handed_to_the_qsa_step_before_anything_reads_it(monkeypatch):
    world = World(monkeypatch, step_has_position_source=True)
    scalar = world.name(object(), "state.position.scalar")
    state = types.SimpleNamespace(position=types.SimpleNamespace(scalar=scalar))
    built = install.install(world.model, state, preset="best", qsa_position="device")
    assert built.step.position_source == "device" and built.step.position_tensor is scalar and built.qsa_position == "device"
    # layer_route builds its QSA templates from the step's pieces at install: the scalar must be set by then
    layer_route_kwargs = next(kwargs for what, _, kwargs in world.events if what == "LayerRoute")
    assert layer_route_kwargs["position"] == ["device", "state.position.scalar"]


def test_the_device_position_needs_the_generic_state(monkeypatch):
    world = World(monkeypatch, step_has_position_source=True)
    with pytest.raises(install.OptionError, match="state.position.scalar"):
        install.install(world.model, None, preset="best", qsa_position="device")
    assert world.step.position_source == "args" and world.step.position_tensor is None


def test_the_position_from_the_arguments_leaves_the_qsa_step_alone(monkeypatch):
    world = World(monkeypatch, step_has_position_source=True)
    built = install.install(world.model, None, preset="best")
    assert built.step.position_source == "args" and built.step.position_tensor is None


@pytest.mark.parametrize("flag,missing", [("--qsa-tail-proj", None), ("--qsa-pack", None), ("--qsa-relay", "--one-program"),
                                          ("--qsa-relay", "--proj"), ("--qsa-relay", "--fuse-gdn")])
def test_qsa_transfer_requires_matching_producer(monkeypatch, flag, missing):
    argv = ["--path", "hybrid", *BEST.split(), flag, "--out", "unused"]
    if missing:
        argv.remove(missing)
    _, error = run_install(World(monkeypatch), argv)
    assert error is not None and flag in error


HUB_FLAGS = [(name, flag, define) for name, flag, define in install.HUB_SWITCHES]


@pytest.mark.parametrize("name,flag,define", HUB_FLAGS)
def test_a_hub_switch_adds_its_define_to_the_one_programs_hubs_alone(monkeypatch, name, flag, define):
    """A one-row hub switch (--hub-tail-early, --hub-no-keep, --qsa-out-relay, --edge-stamps): install hands the union its
    define for the two hubs, tells the fused attention launch when the route hub takes the attention output in place, logs a
    line, and makes the same calls and leaves the same state as the README's build without it."""

    assert not getattr(install.Options(), name) and not getattr(install.PRESETS["best"], name)
    runs = {}
    for on in (False, True):
        argv = ["--path", "hybrid", *BEST.split(), *([flag] if on else []), "--out", "unused"]
        with monkeypatch.context() as patch:
            world = World(patch)
            final, exited = run_install(world, argv)
        by_label = {world.labels[id(obj)]: obj for obj in world.kept}
        runs[on] = (world.events, final, exited, world.logs, by_label["union"], by_label["attention_route"])
    assert runs[False][2] is None and runs[True][2] is None
    assert runs[True][:2] == runs[False][:2]
    assert runs[False][4].hub_extra == [] and not hasattr(runs[False][5], "out_relay")
    value = str(osh.HUB["ATTN_OFF"]) if name == "qsa_out_relay" else "1"
    assert runs[True][4].hub_extra == [(define, value)] and runs[True][4].relay == []
    assert getattr(runs[True][5], "out_relay", False) is (name == "qsa_out_relay")
    line = f"one program's hubs: {flag}"
    assert line in runs[True][3] and [m for m in runs[True][3] if m != line] == runs[False][3]


@pytest.mark.parametrize("name,flag,define", HUB_FLAGS)
def test_a_hub_switch_needs_the_one_program(monkeypatch, name, flag, define):
    for argv in (f"--path hybrid --tail --proj --outproj --qsa --fuse --fuse-gdn --hub-blocks {flag}", f"--path hybrid {flag}"):
        _, error = run_install(World(monkeypatch), [*argv.split(), "--out", "unused"])
        assert error is not None and flag in error and "--one-program" in error


def test_chain_log_adds_its_define_to_the_one_programs_hubs_alone(monkeypatch):
    """--chain-log N (PD_CHAIN_LOG, chain_log.py): install hands the union the define with the log's words from the hubs' base, logs
    a line, and makes the same calls and leaves the same state as the build without it."""

    from models.demos.blackhole.qwen38_flash_next.persistent import chain_log as chain

    runs = {}
    for on in (False, True):
        argv = ["--path", "hybrid", *BEST.split(), "--hub-tail-early", "--qsa-out-relay", *(["--chain-log", "100"] if on else []), "--out", "unused"]
        with monkeypatch.context() as patch:
            world = World(patch)
            final, exited = run_install(world, argv)
        by_label = {world.labels[id(obj)]: obj for obj in world.kept}
        runs[on] = (world.events, final, exited, world.logs, by_label["union"])
    assert runs[False][2] is None and runs[True][2] is None
    assert runs[True][:2] == runs[False][:2]
    relay = [("PD_TAIL_EARLY", "1"), ("PD_QSA_OUT_RELAY", str(osh.HUB["ATTN_OFF"]))]
    assert runs[False][4].hub_extra == relay and runs[True][4].hub_extra == [*relay, ("PD_CHAIN_LOG", str(chain.area()))]
    assert "one program's hubs: --hub-tail-early, --qsa-out-relay, --chain-log" in runs[True][3]
    for argv in ("--path hybrid --tail --proj --outproj --qsa --fuse --fuse-gdn --hub-blocks --chain-log 100", "--path hybrid --chain-log 100"):
        _, error = run_install(World(monkeypatch), [*argv.split(), "--out", "unused"])
        assert error is not None and "--chain-log" in error and "--one-program" in error


@pytest.mark.parametrize("path", ["--path hybrid " + BEST, "--path today --ple-full-row"])
def test_the_ple_fold_switch_is_off_until_asked_for(monkeypatch, path):
    """--ple-fold-stats: the line's semaphores and NoC map are made at the install (before any capture) and the fused PLE's
    module switch is set; without the flag neither happens."""

    for flags, want in (([], False), (["--ple-fold-stats"], True)):
        world = World(monkeypatch)
        _, error = run_install(world, [*path.split(), *flags, "--out", "unused"])
        assert error is None
        assert fused_ple.FOLD_STATS is want
        assert [e[0] for e in world.events].count("ple.fold_prepare") == int(want)


def test_the_ple_norm_fold_needs_the_paired_norms(monkeypatch):
    """--ple-fold-norms folds the paired norms' gather: refused without --ple-pair, and it leaves the stats switch alone."""

    best = "--path hybrid " + BEST
    world = World(monkeypatch)
    _, error = run_install(world, [*best.split(), "--ple-fold-norms", "--out", "unused"])
    assert error is not None and "--ple-pair" in error and fused_ple.FOLD_NORMS is False
    world = World(monkeypatch)
    _, error = run_install(world, [*best.split(), "--ple-pair", "--ple-fold-norms", "--out", "unused"])
    assert error is None and fused_ple.FOLD_NORMS is True and fused_ple.FOLD_STATS is False
    assert [e[0] for e in world.events].count("ple.fold_prepare") == 1
    world = World(monkeypatch)
    _, error = run_install(world, [*best.split(), "--ple-pair", "--ple-fold-stats", "--out", "unused"])
    assert error is None and fused_ple.FOLD_NORMS is False and fused_ple.FOLD_STATS is True


@pytest.mark.parametrize("on", [False, True])
def test_early_gu_writer_and_hub_are_enabled_together(monkeypatch, on):
    world = World(monkeypatch)
    flags = ["--early-gu"] if on else []
    _, error = run_install(world, ["--path", "hybrid", *BEST.split(), "--hub-tail-early", *flags, "--out", "unused"])
    assert error is None
    union = next(obj for obj in world.kept if world.labels[id(obj)] == "union")
    assert getattr(union, "early_gu", False) is on
    assert (("PD_EARLY_GU", "1") in union.hub_extra) is on


def test_compact_projection_exchange_is_opt_in(monkeypatch):
    for enabled in (False, True):
        with monkeypatch.context() as patch:
            world = World(patch)
            extra = ["--pack-tail"] if enabled else []
            _, error = run_install(world, ["--path", "hybrid", *BEST.split(), "--early-gu", *extra, "--out", "unused"])
            assert error is None
            union = next(obj for obj in world.kept if world.labels[id(obj)] == "union")
            assert (("PD_PACK_TAIL", "1") in union.hub_extra) is enabled
            assert ("PD_EARLY_GU", "1") in union.hub_extra


@pytest.mark.parametrize("switch", ["--release-reads", "--head-ready", "--qsa-local-list"])
def test_one_row_schedule_switches(monkeypatch, switch):
    world = World(monkeypatch)
    _, error = run_install(world, ["--path", "hybrid", *BEST.split(), switch, "--out", "unused"])
    assert error is None
    union = next(obj for obj in world.kept if world.labels[id(obj)] == "union")
    assert getattr(union, "release_reads", False) == (switch == "--release-reads")
    assert getattr(union, "head_ready", False) == (switch == "--head-ready")
    assert union.relay == ([("PD_QSA_LOCAL_LIST", "1")] if switch == "--qsa-local-list" else [])


def test_qsa_prefetch_requires_tail_projection(monkeypatch):
    _, error = run_install(World(monkeypatch), ["--path", "hybrid", *BEST.split(), "--qsa-prefetch-out", "--out", "unused"])
    assert error and "--qsa-tail-proj" in error


@pytest.mark.parametrize("switch,missing", [("--state-trid", "--head-ready"), ("--share-conv", "--fuse-gdn-packed-taps")])
def test_gdn_schedule_requires_matching_layout(monkeypatch, switch, missing):
    args = [*BEST.split(), "--head-ready", switch]
    args.remove(missing)
    _, error = run_install(World(monkeypatch), ["--path", "hybrid", *args, "--out", "unused"])
    assert error and switch in error


def test_gdn_schedule_reaches_union(monkeypatch):
    world = World(monkeypatch)
    _, error = run_install(world, ["--path", "hybrid", *BEST.split(), "--head-ready", "--share-conv",
                                   "--state-trid", "--qk-first", "--out", "unused"])
    assert error is None
    union = next(obj for obj in world.kept if world.labels[id(obj)] == "union")
    assert union.head_ready and union.share_conv and union.state_trid and union.qk_first


def test_qb2_low_latency_matches_the_measured_full_command():
    extra = (
        "--one-rect --qsa-three-rects --qsa-tight-rects --ple-hoist --ple-pair --qsa-relay --qsa-pack "
        "--qsa-tail-proj --hub-tail-early --qsa-out-relay --ple-fold-stats --early-gu --pack-tail --pack-gdn "
        "--qsa-prefetch-out --qsa-local-list --release-reads --head-ready --share-conv --state-trid --qk-first"
    )
    args = full.parser().parse_args(["--path", "hybrid", *BEST.split(), *extra.split(), "--out", "unused"])
    assert install.preset_options("qb2-low-latency") == install.Options.from_args(args)
