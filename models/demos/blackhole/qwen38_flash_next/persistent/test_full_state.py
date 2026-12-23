# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""full.py's own flow with a state saved, loaded and self-checked, and a variant session (variants.main, ChipRig), end to end
over test_state_snapshot.py's toy model: full.main and variants.main run as they are, with the model's build, the install,
the teacher-forced step, the traced step and the device adapter replaced by the toy's.  What the chips prove (that the real
state is what the snapshot holds) is not shown here; what is shown is that the harness saves at the right token, restores
before the right token, keeps its arrays and exit codes, and that a restore that loses state is caught by the comparison.
No device: bin/offchip fast79 py -m pytest -q .../persistent/test_full_state.py"""

import hashlib
import json
import types

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.qwen38_flash_next.persistent import bench, full  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import test_state_snapshot as toy  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import variants as vs  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.serving import install, prefill  # noqa: E402

BASE = ["--path", "hybrid", "--tail", "--qsa", "--lead-tail", "--observe", "--tokens", "51"]


class Model(toy.Model):
    """The toy with what full.py and variants.py ask of today's model besides its state."""

    def __init__(self):
        super().__init__()
        self.allocated_context, self.layers, self.model_io, self._poisoned_error, self.released = toy.ALLOCATED, [], None, None, 0

    def release_state(self, state):
        self._validate_state(state)
        self.released += 1


class World:
    def __init__(self, monkeypatch, tmp_path):
        self.model, self.built, self.installs, self.tmp = None, None, [], tmp_path
        world = self
        np.savez(tmp_path / "oracle.npz", ids=np.array(toy.IDS))
        monkeypatch.setenv("QWEN38_CACHE_ROOT", str(tmp_path / "flash-next-persistent-cache"))
        monkeypatch.setattr(bench, "require_clone_ttnn", lambda: None)
        mesh = types.SimpleNamespace(num_program_cache_entries=lambda: 106)
        monkeypatch.setattr(osh, "open_mesh", lambda: mesh)
        monkeypatch.setattr(osh, "close_mesh", lambda m: None)
        monkeypatch.setattr(ttnn, "synchronize_device", lambda m: None)
        monkeypatch.setattr(prefill, "l1_map", lambda m: [(947712, 4096)])
        monkeypatch.setattr(ss, "TtnnOps", lambda m: toy.Ops())
        monkeypatch.setattr(ss, "code_identity", lambda root=None: {"commit": "c" * 40, "dirty": False})

        def build_model(mesh_, out, residency, allocated=None):
            world.model = Model()
            return types.SimpleNamespace(), None, world.model

        def fake_install(model, state=None, *, options=None, partial=None, **kw):
            built = install.Installed(options=options, qsa_position="args", body="eager")
            if partial is not None:
                partial.append(built)
            world.installs.append(options)
            if options.qsa_pack and not options.qsa_relay:
                raise install.OptionError("--qsa-pack requires --qsa-relay")
            built.step = toy.Step() if options.qsa else None
            if built.step is not None:  # what a teardown frees of the real QsaStep: nothing here
                built.step.zeros = built.step.out = built.step.wstore = built.step.position_tensor = None
                built.step.strips = {}
            world.built = built
            return built

        def forced_row(model, h, state, token, observe, fused_gdn=None):
            state, digest = toy.step(state, token, world.built)
            if world.built.options.fuse_hold:  # a switch that changes the arithmetic, for the tests
                digest = hashlib.sha256(digest.encode()).hexdigest()
            rng = np.random.default_rng(int(digest[:16], 16))
            row = {"logits": rng.standard_normal(16).astype(np.float32), "hidden": rng.standard_normal(8).astype(np.float32),
                   "final": rng.standard_normal(8).astype(np.float32)}
            if observe:
                row["layers"] = rng.standard_normal((3, 8)).astype(np.float32)
            return state, row

        def traced_step(mesh_, model, state, token, n, batches=3):
            logits = np.arange(16, dtype=np.float32)
            return [6022.0 if world.built.options.qsa_tail_proj else 6088.0] * batches, state, logits, logits

        monkeypatch.setattr(full, "build_model", build_model)
        monkeypatch.setattr(install, "install", fake_install)
        monkeypatch.setattr(full, "forced_row", forced_row)
        monkeypatch.setattr(full, "traced_step", traced_step)

    def run(self, *argv, out="out"):
        with pytest.raises(SystemExit) as stop:
            full.main([*BASE, "--oracle", str(self.tmp / "oracle.npz"), "--out", str(self.tmp / out), *argv])
        return stop.value.code

    def arrays(self, out):
        with np.load(self.tmp / out / "hybrid.npz") as z:
            return {name: z[name] for name in z.files}


@pytest.fixture
def world(monkeypatch, tmp_path):
    return World(monkeypatch, tmp_path)


def test_the_plain_run_is_the_run_it_was(world):
    assert world.run("--time", "5") == 0
    a = world.arrays("out")
    assert sorted(a) == ["final", "hidden", "ids", "layers", "logits"] and a["logits"].shape == (51, 16) and a["layers"].shape == (51, 3, 8)
    rec = json.loads((world.tmp / "out" / "hybrid.json").read_text())
    assert rec["tokens"] == 51 and len(rec["top1"]) == 51 and len(rec["us_per_step"]) == 3 and "first_token" not in rec and "state_selfcheck" not in rec
    assert world.model.resets == 0 and not (world.tmp / "out" / "state").exists()


def test_the_selfcheck_saves_runs_restores_and_runs_again(world, capsys):
    assert world.run(out="ref") == 0
    ref = world.arrays("ref")
    assert world.run("--state-selfcheck", "4", "--save-state", str(world.tmp / "s47"), "--reference", str(world.tmp / "ref" / "hybrid.npz"), "--time", "5") == 0
    text = capsys.readouterr().out
    assert "== state saved: position 47" in text and "== state restored: position 47" in text
    assert "== state selfcheck: tokens 47 to 50 run, the state restored from disk, and run again: bit-equal (4 arrays: logits, hidden, final, layers)" in text
    assert "== reference compare, tokens 0 to 50" in text and "bit-equal (5 arrays: ids, layers, hidden, final, logits)" in text
    got = world.arrays("out")
    assert sorted(got) == sorted(ref) and all(np.array_equal(got[name], ref[name]) for name in ref)  # the run's own arrays are a plain run's
    rec = json.loads((world.tmp / "out" / "hybrid.json").read_text())
    assert rec["state_selfcheck"]["saved_at"] == 47 and set(rec["state_selfcheck"]["arrays"].values()) == {"BIT-EQUAL"} and len(rec["top1"]) == 51
    assert ss.Snapshot(world.tmp / "s47").position == 47 and world.model.resets == 1


def test_a_new_process_loads_the_state_in_place_of_the_fill(world, capsys):
    assert world.run("--save-state", str(world.tmp / "s47"), "--save-at", "47", out="ref") == 0
    ref = world.arrays("ref")
    capsys.readouterr()
    assert world.run("--load-state", str(world.tmp / "s47"), "--reference", str(world.tmp / "ref" / "hybrid.npz"), "--time", "5", "--time-batches", "1",
                     "--qsa-tight-rects") == 0
    text = capsys.readouterr().out
    assert "token 0:" not in text and "token 50:" in text and "speed switches differ (the snapshot is shared): qsa_tight_rects" in text
    assert "== reference compare, tokens 47 to 50" in text and "bit-equal (5 arrays" in text and "4 tokens teacher-forced from the snapshot at position 47" in text
    got = world.arrays("out")
    assert int(got.pop("first_token")) == 47 and all(np.array_equal(got[name], ref[name][47:]) for name in ref)
    rec = json.loads((world.tmp / "out" / "hybrid.json").read_text())
    assert rec["first_token"] == 47 and len(rec["top1"]) == 4 and len(rec["us_per_step"]) == 1 and world.model.resets == 1
    # a snapshot at the last token: nothing to decode, the step is still timed
    assert world.run("--save-state", str(world.tmp / "s51"), out="ref2") == 0
    assert world.run("--load-state", str(world.tmp / "s51"), "--time", "5", out="timing") == 0
    assert not (world.tmp / "timing" / "hybrid.npz").exists() and json.loads((world.tmp / "timing" / "hybrid.json").read_text())["us_per_step"]


def test_a_restore_that_loses_state_shows_in_the_comparison(world, monkeypatch, capsys):
    assert world.run("--save-state", str(world.tmp / "s47"), "--save-at", "47", out="ref") == 0

    class Lossy(toy.Ops):
        def write_rings(self, step, rings):
            pass  # the open block's raw keys are not put back

    monkeypatch.setattr(ss, "TtnnOps", lambda m: Lossy())
    capsys.readouterr()
    assert world.run("--load-state", str(world.tmp / "s47"), "--reference", str(world.tmp / "ref" / "hybrid.npz"), "--state-no-verify") == 4
    assert "DIFFERENT from token 47 on" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="does not read back as the snapshot: rings"):  # and with the read-back on, before any token runs
        full.main([*BASE, "--oracle", str(world.tmp / "oracle.npz"), "--out", str(world.tmp / "o2"), "--load-state", str(world.tmp / "s47")])


def test_a_snapshot_of_another_build_stops_the_run(world):
    assert world.run("--save-state", str(world.tmp / "s47"), "--save-at", "47", out="ref") == 0
    for argv, why in ((["!lead"], "lead_tail"), (["--tokens", "40"], "this run has 40 tokens")):
        base = [a for a in BASE if a != "--lead-tail"] if argv == ["!lead"] else BASE
        extra = [] if argv == ["!lead"] else argv
        with pytest.raises(SystemExit) as stop:
            full.main([*base, "--oracle", str(world.tmp / "oracle.npz"), "--out", str(world.tmp / "o"), "--load-state", str(world.tmp / "s47"), *extra])
        if why:
            assert why in str(stop.value.code)
    assert world.run("--load-state", str(world.tmp / "s47"), "--save-state", str(world.tmp / "x")) != 0  # refused before the mesh opens
    assert world.run("--save-state", str(world.tmp / "s47")) != 0 and "exists" in str(world.run("--save-state", str(world.tmp / "s47")))
    assert "saved after 1 to 51 tokens" in str(world.run("--save-state", str(world.tmp / "y"), "--save-at", "52"))


def session(world, lines, *argv):
    (world.tmp / "v.txt").write_text("\n".join(lines) + "\n")
    return world.run("--variants", str(world.tmp / "v.txt"), "--load-state", str(world.tmp / "s47"), "--reference", str(world.tmp / "ref" / "hybrid.npz"),
                     "--time", "5", *argv, out="v")


def test_a_variant_session_runs_every_variant_from_the_snapshot(world, capsys):
    assert world.run("--save-state", str(world.tmp / "s47"), "--save-at", "47", out="ref") == 0
    capsys.readouterr()
    world.installs.clear()
    code = session(world, ["control:", "new: --qsa-tight-rects --qsa-relay --qsa-pack --qsa-tail-proj", "odd: --qsa-pack", "bad: --fuse-hold  # other bits",
                           "big: --allocated-context 262144", "control2:"])
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("VARIANT ") or l.startswith("== variants")]
    assert code == vs.EXIT_DIFFERENT and len(lines) == 7
    assert lines[0].startswith("VARIANT control: 6.088 ms a step (6.088); bit-equal (5 arrays: ids, layers, hidden, final, logits) on tokens 47 to 50")
    assert lines[1].startswith("VARIANT new: 6.022 ms a step (6.022); bit-equal (5 arrays")
    assert lines[2] == "VARIANT odd: refused: --qsa-pack requires --qsa-relay"
    assert lines[3].startswith("VARIANT bad: 6.088 ms a step (6.088); 1 bit-equal, 4 DIFFERENT: layers DIFFERENT from token 47 on")
    assert lines[4].startswith("VARIANT big: refused: needs a new process") and "--allocated-context" in lines[4]
    assert lines[5].startswith("VARIANT control2: 6.088 ms a step (6.088); bit-equal (5 arrays")
    assert "4 of 6 ran, 3 bit-equal to the reference; exit 4" in lines[6]
    assert len(world.installs) == 5 and world.model.released == 4 and world.model.resets == 4  # one model; a restore a variant that ran
    assert [o.qsa_tail_proj for o in world.installs] == [False, True, False, False, False]
    results = json.loads((world.tmp / "v" / "variants.json").read_text())
    assert [r["status"] for r in results] == ["ran", "ran", "refused", "ran", "refused", "ran"] and (world.tmp / "v" / "bad.npz").exists()
    assert not (world.tmp / "v" / "control.npz").exists() and results[0]["tokens"] == [47, 51] and "weights" in results[0]


def test_a_clean_session_exits_zero_and_only_picks_variants(world, capsys):
    assert world.run("--save-state", str(world.tmp / "s47"), "--save-at", "47", out="ref") == 0
    assert session(world, ["control:", "new: --qsa-tail-proj --time 7 --time-batches 2", "control2:"]) == vs.EXIT_OK
    results = json.loads((world.tmp / "v" / "variants.json").read_text())
    assert [len(r["us"]) for r in results] == [1, 2, 1] and [r["us"][0] for r in results] == [6088.0, 6022.0, 6088.0]
    capsys.readouterr()
    assert session(world, ["control:", "new: --qsa-tail-proj"], "--variant-only", "new") == vs.EXIT_OK
    assert [l.split(":")[0] for l in capsys.readouterr().out.splitlines() if l.startswith("VARIANT ")] == ["VARIANT new"]
    assert "does not" in str(session(world, ["control:"], "--variant-only", "missing"))
    assert "not with a long context" in str(world.run("--variants", str(world.tmp / "v.txt"), "--corpus-item", "long-moby-dick-32704"))


def test_profile_qsa_releases_the_trace_view_before_variant_teardown(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

    ns = types.SimpleNamespace
    events = []
    original = object()

    def forward(source, state, **kwargs):
        events.append(("forward", state is original, kwargs.get("retain_input_state")))
        return ns(state=object(), residual_sharded=None)

    def restore(branch, checkpoint):
        events.append(("restore", checkpoint is original, branch is not original))
        return checkpoint

    layer = ns(layer_type=Qwen38TTNNLayerType.QSA, snapshot_state=lambda state: state,
               restore_state=restore, forward_decode=forward)
    rope = ns(cos=None, sin=None, block_start_cos=None, block_start_sin=None)
    model = ns(layers=[layer], rope=ns(for_position=lambda pos: rope))
    noop = lambda *args, **kwargs: None
    monkeypatch.setattr(full, "ttnn", ns(synchronize_device=noop, deallocate=noop, begin_trace_capture=noop,
                                       end_trace_capture=noop, execute_trace=noop,
                                       release_trace=lambda *args: events.append("released")))
    monkeypatch.setattr(full, "os", ns(_exit=lambda rc: pytest.fail(f"trace failed with {rc}")))
    full.traced_layer(None, ns(upload_sharded=noop), model, ns(position=52, layers=[original]),
                      0, np.zeros((4, 2560)), 1)
    assert events == [
        ("forward", True, True), ("restore", True, True),
        ("forward", True, True), "released", ("restore", True, True),
    ]
