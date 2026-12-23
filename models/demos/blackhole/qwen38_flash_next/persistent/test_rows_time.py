# SPDX-License-Identifier: Apache-2.0
"""rows_time.parts (rows_full.py --time-verify-parts) on a stand-in for the device: a toy whose launches track whether the
route hubs' L1 holds the observed pass's values, so a piece that starts from the wrong state, writes the pending group's
prefix states with other values, frees the PLE's rows or leaves a speculative row behind shows.  No device:
bin/offchip rows78 py -m pytest -q .../persistent/test_rows_time.py"""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import rows_full as rf
from models.demos.blackhole.qwen38_flash_next.persistent import rows_outer, rows_time
from models.demos.blackhole.qwen38_flash_next.persistent.rows_served import LAYERS, is_qsa

WIDTH, VOCAB = 6, 5
COST = {"lead": 50.0, "gdn": 100.0, "copy": 30.0, "qsa": 150.0, "ple": 300.0, "final": 900.0}


class T:
    """A tensor: what it holds, and whether it is still allocated."""

    def __init__(self, value=None):
        self.value, self.live = value, True

    def tensor_topology(self):
        return "topology"

    def update_tensor_topology(self, topology):
        assert topology == "topology"


def observed(rows: int) -> list[dict]:
    rng = np.random.default_rng(7)
    return [{"layers": rng.standard_normal((LAYERS, WIDTH)).astype(np.float32), "hidden": rng.standard_normal(WIDTH).astype(np.float32),
             "logits": rng.standard_normal(VOCAB).astype(np.float32)} for _ in range(rows)]


class Toy:
    """ServedRows' side of rows_time.parts.  ``hub`` is (the layer whose outputs the route hubs' L1 holds, whether they are the
    observed pass's); a launch's rows are the observed pass's exactly when its inputs are."""

    def __init__(self, R=3, position=22, break_layer=None, mock=False):
        self.R, self.n, self.position, self.break_layer = R, LAYERS, position, break_layer
        self.expected = observed(R)
        self.gdn_layers = [l for l in range(LAYERS) if not is_qsa(l)]
        self.pending_prefix = {l: T(("prefix", l, True)) for l in self.gdn_layers}
        self.pending = (position, {l: (self.pending_prefix[l], T("qkv")) for l in self.gdn_layers})
        self.replay_buffers, self.replay_qkv, self.replay_keep_rins, self.moving = None, True, False, None
        self.launch_qkv, self.qkv_dests = False, []  # probe_args' switch: the launch writes the rows' q|k|v itself
        self.replay_skip_rout, self.skipped = False, []  # probe_args' skip_rout: (layer, whether its rows reached DRAM) a launch
        self.hub, self.kv = (LAYERS - 1, True), {l: True for l in range(LAYERS) if is_qsa(l)}
        self.cost, self.events, self.logged, self.cleared, self.freed = 0.0, [], [], [], []
        self.copies = 0
        self.ttnn = NS(deallocate=self.deallocate, slice=self.slice, DRAM_MEMORY_CONFIG="dram", synchronize_device=lambda mesh: None,
                       get_device_tensors=lambda t: [t], to_torch=lambda t: NS(float=lambda: NS(numpy=lambda: t.value)))
        self.bench = NS(MOCK=mock, wall_clock_mhz=lambda d, x, y: 1000.0)
        self.sides = {l: NS(fresh_rows=lambda: (T("spare"), T("gated")), state=lambda n: T("scratch prefix")) for l in self.gdn_layers}
        head = lambda hidden: T(("logits", hidden.value))  # noqa: E731
        head.gather_full_logits = lambda logits: T(self.final_rows(logits.value[1], "logits"))
        self.src = NS(mesh="mesh", embed=lambda token: T(("embedded", True)), download=self.download,
                      _h=NS(download_sharded=lambda t: NS(numpy=lambda: self.final_rows(t.value[1], "hidden"))),
                      _model=NS(final_mixer=NS(rows=self.mixer), model_io=NS(lm_head=head)))
        self.ple_rows = NS(module=NS(inject_rows=self.inject_rows), prepared="prepared", state="ple state")
        self.a = NS(qsa_build=NS(p1=True))
        words = np.zeros(32, np.int64)
        words[[0, 5, 29, 30, 31]] = [40_000, 140_000, 30_000, 35_000, 10_000]  # cycles at 1,000 MHz: us x 1,000
        self.rig = NS(base=1000, pl=NS(hubs=[(5, 9), (4, 9), (3, 9)][:R]), geo=NS(noc={(5, 9): (1, 1), (4, 9): (2, 2), (3, 9): (3, 3)},
                                                                                    device_ids=[4, 5], ctrl_noc=(1, 1)))
        self.rpq = NS(REBASED={"STAMP_OFF": 64}, clear_stamps=lambda rig, hubs, off: self.cleared.append(len(self.events)),
                      words=lambda rig, d, noc, addr, n: np.where(words, words + 1000 * noc[0], 0) if n == 32 else np.array([150_000, 153_000]),
                      runion=NS(p1_hub_stamps=lambda off: off + 500),
                      rows_view=lambda rig, mhz, p1: {"attention": [70.0, 71.0], "handoff": [[72.0] * R] * 2, "step": [[73.0] * R] * 2,
                                                       "end": [[160.0] * R] * 2, "launch": [160.0, 161.0], "p1_hub": [[161.0, 164.0]] * 2,
                                                       "p1_stream": [[162.0, 1.3]] * 2, "done": [164.0, 165.0]})

    # ---- the device
    def deallocate(self, t):
        assert t.live, "freed twice"
        t.live = False
        self.freed.append(t)

    def slice(self, t, lo, hi, memory_config):
        assert t.live
        return T(("ple row", t.value[1]))

    def _zeros(self, shape):
        return T(("zeros", False))

    def rows_of(self, l, exact):
        return [("layer", l, i, bool(exact)) for i in range(self.R)]

    def download(self, t):
        assert t.live, "a freed tensor read"
        kind = t.value[0]
        if kind == "layer":
            _, l, i, exact = t.value
            return self.expected[i]["layers"][l] if exact else np.full(WIDTH, 9.0, np.float32)
        if kind == "ple row":
            return np.full(WIDTH, 1.0 if t.value[1] else 2.0, np.float32)
        raise AssertionError(f"a download of {t.value}")

    def final_rows(self, exact, key):
        return np.stack([x[key] for x in self.expected]) if exact else np.zeros((self.R, 1), np.float32)

    def _write(self, l, exact):
        routs, prefix = self.replay_buffers[0][l], (None if is_qsa(l) else self.replay_buffers[1][l])
        skip = bool(getattr(self.a, "skip_rout", False) and self.replay_skip_rout and 1 <= l <= LAYERS - 2)  # rows_served._skips_rout
        self.skipped.append((l, skip))
        for t, v in zip(routs, self.rows_of(l, exact), strict=True):
            assert t.live
            if not skip:
                t.value = v
        if prefix is not None:
            if self.break_layer is None:  # (a toy that breaks a layer itself writes them wrongly by design)
                assert exact or prefix is not self.pending_prefix[l], f"layer {l}: the pending prefix states written with other values"
            prefix.value = ("prefix", l, exact)
        self.hub = (l, exact)

    def _gdn(self, l, rins, position, what):
        assert self.replay_buffers is not None and position == self.position
        if l in (0, 1):
            assert rins is not None and all(t.live for t in rins), f"layer {l}'s lead launch on freed rows"
            exact = all(t.value[1] for t in rins)
            self.cost += COST["lead"]
            if l == 1 and self.moving is None and not self.replay_keep_rins:
                for t in rins:
                    self.deallocate(t)
        else:
            assert rins is None
            exact = self.hub == (l - 1, True)
        if l == self.break_layer:
            exact = False
        if self.replay_qkv:
            self.copies += 1
            self.cost += COST["copy"]
        self.cost += COST["gdn"]
        if self.launch_qkv:  # rows_served._qkv_dest: a replay's own tensor if it names one, else the layer's kept one
            own = self.replay_buffers[3].get(l) if len(self.replay_buffers) > 3 else None
            assert exact or own is not None, f"layer {l}: the pending group's q|k|v rows written with other values"
            self.qkv_dests.append((l, own))
        self.events.append(("gdn", l, exact, self.replay_qkv))
        self._write(l, exact)
        return self.replay_buffers[0][l], (self.replay_buffers[1][l], T("qkv") if self.replay_qkv else None)

    def _qsa(self, l, position, what):
        assert self.replay_buffers is not None and position == self.position
        exact = self.hub == (l - 1, True)
        self.kv[l] = exact  # the launch writes its rows' K|V at P .. P + R - 1 whatever its buffers are
        self.cost += COST["qsa"]
        self.events.append(("qsa", l, exact, None))
        self._write(l, exact)
        return self.replay_buffers[0][l]

    def inject_rows(self, packed, prepared, state):
        assert (prepared, state) == ("prepared", "ple state")
        self.cost += COST["ple"]
        self.events.append(("ple", None, packed.value[1], None))
        return T(("injected", packed.value[1]))

    def mixer(self, packed, flat_views):
        assert flat_views
        self.cost += COST["final"]
        self.events.append(("final", None, packed.value[1], None))
        return T(("hidden", packed.value[1]))

    # ---- the harness's stand-ins
    def traced(self, mesh, body, n, download):
        """hybrid.traced's order: the body untraced and its download, the capture, the replays, the download again."""

        out = body()
        untraced = download(out)
        before = self.cost
        out = body()
        one = self.cost - before
        for _ in range(2):  # the replays
            body()
        return [one + 1, one, one - 1], bool(np.array_equal(download(out), untraced))

    def whole(self, rows, tokens, position, expected, repeats):
        """verify's part here: the whole pass again from the embedded rows, on buffers of its own and the pending prefixes."""

        assert rows is self and self.replay_buffers is None and self.replay_qkv and not self.replay_keep_rins and not self.replay_skip_rout
        self.events.append(("whole", None, None, None))
        at = len(self.events)
        self.replay_buffers = ([[self._zeros(None) for _ in tokens] for _ in range(LAYERS)], dict(self.pending_prefix), T("gated"))
        try:
            before = self.cost
            self._gdn(0, [T(("embedded", True)) for _ in tokens], position, "verify")
            self.inject_rows(T(("packed", True)), "prepared", "ple state")
            for l in range(1, LAYERS):
                self._qsa(l, position, "verify") if is_qsa(l) else self._gdn(l, [T(("ple row", True)) for _ in tokens] if l == 1 else None,
                                                                              position, "verify")
            assert all(e[2] for e in self.events[at:])
            self.mixer(T(("packed", True)), True)
            return self.cost - before
        finally:
            self.replay_buffers = None


@pytest.fixture(autouse=True)
def packed(monkeypatch):
    def pack(ts):
        assert all(t.live for t in ts)
        return T(("packed", all(t.value[-1] for t in ts)))

    monkeypatch.setattr(rows_outer, "pack", pack)


def run(toy, layers=rows_time.PART_LAYERS, **kw):
    return rows_time.parts(toy, list(range(toy.R)), toy.position, toy.expected, 30, layers, traced=toy.traced, whole=toy.whole,
                           log=toy.logged.append, **kw)


@pytest.mark.parametrize("R", [2, 3, 5])
def test_parts_time_every_piece_and_leave_the_pending_group_as_it_was(R):
    toy = Toy(R)
    pending = toy.pending
    us = run(toy)
    gdn, copy, qsa, lead = COST["gdn"], COST["copy"], COST["qsa"], COST["lead"]
    assert us["lead0+layer0"] == lead + gdn + copy and us["lead1+layer1"] == lead + gdn + copy
    assert us["ple"] == COST["ple"] and us["final"] == COST["final"]
    assert us["layers1-47"] == lead + 35 * (gdn + copy) + 12 * qsa
    assert us["layers1-47-nocopy"] == us["layers1-47"] - 35 * copy
    assert (us["layer25"], us["layer25-nocopy"], us["layer26"], us["layer26-nocopy"], us["layer27"]) == (gdn + copy, gdn, gdn + copy, gdn, qsa)
    assert us["whole"] == us["lead0+layer0"] + us["ple"] + us["layers1-47"] + us["final"]
    # the pending group: its object, its prefix states and the QSA layers' speculative rows hold the observed pass's values
    assert toy.pending is pending and all(t.live and t.value == ("prefix", l, True) for l, t in toy.pending_prefix.items())
    assert all(toy.kv.values()) and toy.events[-1][0] == "final" and ("whole", None, None, None) in toy.events
    # the switches are back, and everything the parts allocated is freed once (deallocate refuses a second time)
    assert toy.replay_buffers is None and toy.replay_qkv and not toy.replay_keep_rins
    assert sum(isinstance(t.value, str) and t.value == "gated" for t in toy.freed) == 1
    assert not any(t is p for t in toy.freed for p in toy.pending_prefix.values())


def test_a_single_layer_starts_from_the_layer_before_and_writes_buffers_of_its_own():
    toy = Toy(3)
    run(toy)
    whole = toy.events.index(("whole", None, None, None))
    for l in rows_time.PART_LAYERS:
        launches = [i for i, e in enumerate(toy.events[:whole]) if e[1] == l and toy.events[i - 1][1] == l - 1 and toy.events[i - 1][2]]
        firsts = [i for i in launches if toy.events[i][2]]
        assert firsts, f"layer {l}: no launch on layer {l - 1}'s observed outputs"
        # a single layer's later launches run on its own tail's outputs: they are not the observed values, and the toy's
        # _write would have raised had one of them reached the pending prefix states
        assert any(e[1] == l and not e[2] for e in toy.events[:whole])
    assert not any(e[2] is False for e in toy.events[whole:])  # the whole pass after them is the observed pass again


def test_the_hub_stamps_are_read_after_a_launch_of_their_own():
    toy = Toy(3)
    run(toy)
    hubs = [line for line in toy.logged if line.startswith("PARTS78 hubs")]
    assert [("layer=25" in h, "layer=26" in h, "layer=27" in h) for h in hubs] == [(True, False, False)] * 2 + [(False, True, False)] * 2 + [(False, False, True)] * 2
    # 1,000 MHz: hub 0 starts at 10,000, the handoffs arrive at 35,000, the step runs 40,000 to 140,000; hub 2's NoC x is 3
    assert "hub chip 0: step 100.0 us to word 5, handoffs 25.0 us after its start (the heads' reads 20.0), then 5.0 us to the step's start" in hubs[0]
    assert "the launch 132.0 us from hub 0's start" in hubs[0] and "P_1's restore: hub 0 139.0 to 142.0 us" in hubs[1]
    assert "kind=QSA" in hubs[4] and "attention 70.0" in hubs[4] and "launch 160.0" in hubs[4]
    for at, l in zip(toy.cleared, (25, 26, 27), strict=True):  # the launch after the clear is the layer's, without the copy
        assert toy.events[at][1] == l and toy.events[at][3] in (False, None)


def test_a_single_layer_writes_qkv_rows_of_its_own_when_the_launch_writes_them():
    toy = Toy(3)
    toy.launch_qkv = True
    run(toy)
    own = {l for l, t in toy.qkv_dests if t is not None}
    assert own == {25, 26}  # the two GDN layers timed alone; the chains write the layers' kept tensors with the observed values
    assert all(t.value == ("zeros", False) and not t.live for _, t in toy.qkv_dests if t is not None)  # allocated, and freed at the end
    toy = Toy(3)
    run(toy)
    assert not toy.qkv_dests


def test_with_skip_rout_the_chains_skip_the_copies_and_the_single_layers_do_not():
    toy = Toy(3)
    toy.a.skip_rout = True
    us = run(toy)
    whole = toy.events.index(("whole", None, None, None))
    launches = sum(e[0] in ("gdn", "qsa") for e in toy.events[:whole])  # the parts' own launches (the whole body's follow)
    by_layer = {}
    for l, skip in toy.skipped[:launches]:
        by_layer.setdefault(l, set()).add(skip)
    assert by_layer[0] == {False} and by_layer[47] == {False}  # the PLE's and the final mixer's inputs are always written
    assert by_layer[10] == {True}  # a layer the chains alone run: never written, and never compared
    assert by_layer[25] == by_layer[26] == by_layer[27] == {True, False}  # skipped in the chains, written when timed alone
    assert not toy.replay_skip_rout and launches
    assert any("skip_rout: the chains' replays write no DRAM copy of layers 1 to 46's residuals and compare layers [0, 47]" in line for line in toy.logged)
    assert us["layers1-47"] > 0 and "layer25" in us
    toy = Toy(3)
    run(toy)
    assert not any(skip for _, skip in toy.skipped) and not any("skip_rout" in line for line in toy.logged)


def test_the_mock_reads_no_stamps():
    toy = Toy(2, mock=True)
    run(toy)
    assert not toy.cleared and not any("hubs" in line for line in toy.logged)


def test_the_lines_name_the_pieces():
    toy = Toy(2)
    run(toy)
    parts = [line.split("part=")[1].split()[0] for line in toy.logged if " part=" in line]
    assert parts == ["lead0+layer0", "ple", "lead1+layer1", "layers1-47", "layers1-47-nocopy", "final", "layer25", "layer25-nocopy", "layer26",
                     "layer26-nocopy", "layer27"]
    assert all(line.startswith("PARTS78 rows=2 position=22 ") for line in toy.logged if " part=" in line or "summary" in line)
    summary = [line for line in toy.logged if "summary" in line]
    assert "whole_minus_pieces_us=+0.00" in summary[0]
    assert "22 x layer 25 + 12 x layer 26 + 12 x layer 27" in summary[1] and "chain_minus_single_us=+0.00" in summary[1]
    assert "qkv_copy_us=1050.00 over 35 GDN layers (30.00 a layer); alone: layer 25 +30.00, layer 26 +30.00" in summary[2]


def test_other_single_layers():
    toy = Toy(2)
    us = run(toy, layers=(4, 46, 47))
    assert {"layer4", "layer4-nocopy", "layer46", "layer46-nocopy", "layer47"} <= set(us)


def test_a_piece_that_differs_from_the_observed_pass_stops_the_run_with_the_switches_back():
    toy = Toy(3, break_layer=24)
    with pytest.raises(RuntimeError, match="layers1-47: layer 24 differs"):
        run(toy)
    assert toy.replay_buffers is None and toy.replay_qkv and not toy.replay_keep_rins
    assert ("whole", None, None, None) not in toy.events
    assert all(t.live for t in toy.pending_prefix.values())


def test_a_single_layers_first_launch_is_checked():
    class Late(Toy):  # layer 25 goes wrong only when it runs alone (after the two chains over layers 1 to 47)
        def _gdn(self, l, rins, position, what):
            chains = sum(e[1] == 47 for e in self.events)
            self.break_layer = 25 if chains >= 2 and self.replay_buffers[0] is not None and not isinstance(self.replay_buffers[0], list) else None
            return super()._gdn(l, rins, position, what)

    toy = Late(3)
    with pytest.raises(RuntimeError, match="layer25: the first launch differs"):
        run(toy)
    assert toy.replay_buffers is None and toy.replay_qkv and not toy.replay_keep_rins


def test_parts_need_the_pending_group_and_the_grouped_ple():
    toy = Toy(2)
    toy.pending = None
    with pytest.raises(RuntimeError, match="pending group"):
        run(toy)
    toy = Toy(2)
    toy.ple_rows = None
    with pytest.raises(ValueError, match="grouped PLE"):
        run(toy)
    toy = Toy(2)
    toy.replay_buffers = ("a replay",)
    with pytest.raises(RuntimeError, match="pending group"):
        run(toy)


def test_parse_layers():
    assert rows_time.parse_layers("25,26,27") == rows_time.PART_LAYERS == (25, 26, 27)
    assert rows_time.parse_layers("4, 46, 47") == (4, 46, 47)
    for bad in ("25,26", "a,b,c", "1,26,27", "26,26,27", "25,25,27", "25,26,28", "25,26,48", "47,26,27", "25,27,27", "0,2,3", ""):
        with pytest.raises(ValueError, match="--time-verify-layers"):
            rows_time.parse_layers(bad)


def test_layer_counts_are_the_served_kinds():
    from models.demos.blackhole.qwen38_flash_next.persistent.rows_served import KINDS

    gg, gq, nq = rows_time.layer_counts()
    assert (gg, gq, nq) == (22, 12, 12)
    # by the served kinds (tail, projection, output projection): a GDN layer before a GDN layer projects in its tail
    assert gg == sum(KINDS[l] == (True, True, True) for l in range(2, LAYERS))
    assert gq == sum(KINDS[l] == (True, False, True) for l in range(2, LAYERS))
    assert nq == sum(not KINDS[l][2] for l in range(LAYERS))


def test_stamp_view_reads_a_launch_across_a_clock_wrap():
    hub0, hub1 = np.zeros(32, np.int64), np.zeros(32, np.int64)
    start = (1 << 32) - 5_000  # hub 0 starts 5,000 cycles before the 32-bit clock wraps
    hub0[31], hub0[30], hub0[0], hub0[3], hub0[7] = start, (start + 20_000) % (1 << 32), (start + 22_000) % (1 << 32), 1, 97_000
    hub1[0], hub1[9] = 30_000, 120_000
    v = rows_time.stamp_view([hub0, hub1], 1000.0)
    assert (v["wait"], v["reads"], v["start"], v["word"]) == (20.0, None, 22.0, 7)
    assert v["step"] == 80.0 and v["ends"] == [102.0, 125.0] and v["launch"] == 125.0 and v["t0"] == start


def test_summary_without_the_whole_body():
    us = {"lead0+layer0": 1.0, "ple": 2.0, "layers1-47": 100.0, "layers1-47-nocopy": 65.0, "final": 4.0, "lead1+layer1": 3.0, "layer25": 2.0,
          "layer25-nocopy": 1.5, "layer26": 2.0, "layer26-nocopy": 1.0, "layer27": 2.5, "whole": None}
    lines = rows_time.summary(us, (25, 26, 27))
    assert len(lines) == 2 and "from_single_layers_us=101.00" in lines[0] and "(1.00 a layer)" in lines[1]


def reference(tmp_path, tokens=12):
    ref = tmp_path / "ref.npz"
    rf.save(ref, {"ids": np.arange(tokens), "logits": np.zeros((tokens, 4), np.float32), "hidden": np.zeros((tokens, 4)),
                  "final": np.zeros((tokens, 4)), "layers": np.zeros((tokens, 48, 4))})
    return ref


def test_main_checks_the_parts_flags(tmp_path, capsys):
    base = ["--rows", "3", "--tokens", "12", "--out", str(tmp_path), "--reference", str(reference(tmp_path))]
    for argv, why in ((["--time-verify-parts", "30", "--observe"], "--outer both"),
                      (["--time-verify-parts", "30", "--outer", "both"], "--observe"),
                      (["--time-verify-parts", "30", "--outer", "both", "--observe", "--start", "10"], "complete group"),
                      (["--time-verify-parts", "-1", "--outer", "both", "--observe"], "--time-verify-parts"),
                      (["--time-verify-layers", "25,26,27", "--outer", "both", "--observe"], "--time-verify-parts' option"),
                      (["--time-verify-parts", "30", "--time-verify-layers", "25,26,28", "--outer", "both", "--observe"], "not a QSA layer")):
        with pytest.raises(SystemExit):
            rf.main([*base, *argv])
        assert why in capsys.readouterr().err


def test_the_backend_hands_the_parts_options_to_the_rows_program(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served

    seen = {}

    class Rows:
        def __init__(self, src, a, layers):
            seen.update(parts=src.time_verify_parts, layers=src.time_verify_layers, verify=src.time_verify)

        def group(self, tokens, position, observe):
            return []

    monkeypatch.setattr(rows_served, "ServedSource", lambda backend: NS())
    monkeypatch.setattr(rows_served, "ServedRows", Rows)
    backend = rf.ChipBackend(model=object(), state=NS(position=5))
    backend.time_verify_parts, backend.time_verify_layers = 30, (4, 46, 47)
    backend.group([1, 2], 5, True)
    assert seen == {"parts": 30, "layers": (4, 46, 47), "verify": 0}
    seen.clear()
    backend = rf.ChipBackend(model=object(), state=NS(position=5))
    backend.group([1, 2], 5, True)
    assert seen == {"parts": 0, "layers": None, "verify": 0}


def test_the_group_times_the_parts_once_and_off_by_default(monkeypatch):
    """ServedRows.group's hook: with the option, the first observed group's parts (which end in the whole body, so that
    residue is not timed again); without it, nothing of rows_time.parts runs."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served

    src = inspect.getsource(rows_served.ServedRows.group)
    assert 'getattr(self.src, "time_verify_parts", 0)' in src and "not self.timed_parts" in src
    assert src.index("rows_time.parts(") < src.index("rows_time.verify(")
    gdn = inspect.getsource(rows_served.ServedRows._gdn)
    assert "if self.replay_buffers is None or self.replay_qkv else None" in gdn  # the eager pass always copies
    assert "and not self.replay_keep_rins" in gdn
    init = inspect.getsource(rows_served.ServedRows.__init__)
    assert "self.replay_qkv, self.replay_keep_rins = True, False" in init and "self.timed_parts = False" in init
