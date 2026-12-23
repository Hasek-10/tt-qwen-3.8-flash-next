# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""rows_full.py's own logic with a stand-in backend: a toy model whose one-row step and R-row verify pass compute the same
numbers from the committed state, so a run in groups must be bit-equal to the one-row run exactly when the harness groups,
commits and restores as it should.  No device: bin/offchip rowsprog py -m pytest -q .../persistent/test_rows_full.py"""

import hashlib
import inspect

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import rows_full as rf

WIDTH, LAYERS, VOCAB = 8, 48, 16


def _row(state: bytes, token: int, position: int) -> tuple[rf.Row, bytes]:
    h = hashlib.sha256(state + token.to_bytes(4, "little") + position.to_bytes(4, "little")).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
    layers = rng.standard_normal((LAYERS, WIDTH)).astype(np.float32)
    row = rf.Row(logits=rng.standard_normal(VOCAB).astype(np.float32), hidden=layers[-1].copy(), final=layers[-1] * 2, layers=layers)
    return row, h


class Toy(rf.Backend):
    """The committed state is a hash chain; a verify pass computes R rows from it into prefix slots and leaves it alone."""

    def __init__(self, *, skip_commit=False, swap_rows=False):
        self.state, self.position, self.slots = b"", 0, None
        self.on_rows, self.calls, self.tokens = False, [], []
        self.skip_commit, self.swap_rows = skip_commit, swap_rows

    def step(self, token, position, observe):
        assert position == self.position, "a one-row step at the wrong position"
        if self.on_rows:
            raise AssertionError("P_1 after P_R without the restore program")
        self.calls.append(("step", position))
        row, self.state = _row(self.state, token, position)
        self.position += 1
        return row

    def group(self, tokens, position, observe):
        assert position == self.position, "a group at the wrong position"
        self.calls.append(("group", position, len(tokens)))
        self.tokens.append(list(tokens))
        state, rows, self.slots = self.state, [], []
        for r, token in enumerate(tokens):
            row, state = _row(state, token, position + r)
            rows.append(row)
            self.slots.append(state)
        self.on_rows = True
        return rows[::-1] if self.swap_rows else rows

    def commit(self, position, n):
        self.calls.append(("commit", position, n))
        if not self.skip_commit:
            self.state = self.slots[n - 1]
        self.position += n

    def restore(self):
        self.calls.append(("restore",))
        self.on_rows = False


IDS = list(range(100, 151))  # 51 tokens, the served prompt's length


def reference(observe=True):
    return rf.run(Toy(), IDS, 1, 0, observe)


@pytest.mark.parametrize("rows", [2, 3, 5])
@pytest.mark.parametrize("start", [16, 17, 18, 19])  # every residue class of the start position
def test_groups_bit_equal_to_one_row(rows, start):
    got = rf.run(Toy(), IDS, rows, start, observe=True)
    res = rf.compare(reference(), got)
    assert all(same for same, _ in res.values()), res
    assert set(got) == set(rf.KEYS)
    assert got["logits"].dtype == np.float32 and got["layers"].shape == (len(IDS), LAYERS, WIDTH)


def test_commit_between_groups():
    toy = Toy()
    rf.run(toy, IDS, 3, 17)
    kinds = [c[0] for c in toy.calls]
    for i, k in enumerate(kinds):
        if k == "group":
            assert kinds[i + 1] == "commit", "every group is followed by its commit"
    assert ("commit", 17, 3) in toy.calls and ("commit", 20, 3) in toy.calls


def test_missing_commit_shows_at_the_second_group():
    got = rf.run(Toy(skip_commit=True), IDS, 3, 17, observe=True)
    res = rf.compare(reference(), got)
    assert res["logits"] == (False, 20) and res["layers"] == (False, 20)


def test_rows_in_the_wrong_order_show_at_the_first_group():
    got = rf.run(Toy(swap_rows=True), IDS, 3, 17)
    assert rf.compare(reference(False), got)["logits"] == (False, 17)


def test_switch_restores_before_p1():
    toy = Toy()
    got = rf.run(toy, IDS, 5, 16, observe=True, switch=True)
    assert all(same for same, _ in rf.compare(reference(), got).values())
    i = toy.calls.index(("commit", 16, 5))
    assert toy.calls[i + 1] == ("restore",) and toy.calls[i + 2] == ("step", 21)
    assert ("group", 26, 5) in toy.calls


def test_tail_shorter_than_r_runs_one_row():
    units = rf.schedule(51, 17, 5)
    assert units[-1] == ("one", [50]) and ("group", [42, 43, 44, 45, 46]) in units
    assert [t for _, ts in units for t in ts] == list(range(51))


def test_saved_npz_is_cmp_npz_compatible(tmp_path):
    got = rf.run(Toy(), IDS, 2, 18, observe=True)
    rf.save(tmp_path / "rows2.npz", got)
    back = dict(np.load(tmp_path / "rows2.npz"))
    assert all(same for same, _ in rf.compare(reference(), back).values())
    assert set(back) == {"ids", "logits", "hidden", "final", "layers"}


def test_chip_backend_names_its_stubs():
    with pytest.raises(RuntimeError, match="served build"):
        rf.ChipBackend().step(1, 0, False)
    with pytest.raises(RuntimeError, match="served build"):
        rf.ChipBackend().group([1, 2], 0, True)
    with pytest.raises(RuntimeError, match="served build"):
        rf.ChipBackend(layers=4).group([1, 2], 0, True)
    with pytest.raises(RuntimeError, match="before any group"):
        rf.ChipBackend().commit(0, 2)
    with pytest.raises(RuntimeError, match="P_R not in"):
        rf.ChipBackend().restore()
    assert rf.ChipBackend.STUBS == {}


class Switching:
    """ServedRows' switch state, for ChipBackend's calls."""

    def __init__(self):
        self.inside, self.calls, self.R = True, [], 2

    def leave(self):
        self.calls.append("leave")
        self.inside = False

    def commit(self, position, n):
        self.calls.append(("commit", position, n))


def test_chip_backend_restores_before_a_one_row_step():
    backend = rf.ChipBackend()
    backend.rows = Switching()
    backend.model = object()
    with pytest.raises(RuntimeError, match="restore program runs first"):
        backend.step(1, 0, False)
    backend.commit(4, 2)
    backend.commit(6, 1)  # a commit of fewer rows goes to P_R like any other
    backend.restore()
    assert backend.rows.calls == [("commit", 4, 2), ("commit", 6, 1), "leave"]
    with pytest.raises(RuntimeError, match="P_R not in"):
        backend.restore()


class FirstLayers(Toy):
    """A group computes the first N layers alone, as ChipBackend's at --layers N."""

    def __init__(self, n):
        super().__init__()
        self.n = n

    def group(self, tokens, position, observe):
        rows = super().group(tokens, position, observe)
        return [rf.Row(logits=None, hidden=None, final=None, layers=r.layers[: self.n].copy()) for r in rows]


@pytest.mark.parametrize("rows,start", [(2, 17), (3, 18), (5, 16)])
def test_groups_of_the_first_layers(rows, start):
    """--layers 4: a group row has its first four layers alone; the rest of it is NaN and the comparison skips it."""

    got = rf.run(FirstLayers(4), IDS, rows, start, observe=True)
    assert got["layers"].shape == (len(IDS), LAYERS, WIDTH) and got["logits"].shape == (len(IDS), VOCAB)
    assert np.isnan(got["layers"][start:, 4:]).all() and not np.isnan(got["layers"][:, :4]).any()
    assert np.isnan(got["logits"][start:]).all() and not np.isnan(got["logits"][:start]).any()
    res = rf.compare(rf.first_layers(reference(), 4), rf.first_layers(got, 4))
    assert all(same for same, _ in res.values()), res
    assert not rf.compare(reference(), got)["logits"][0]
    lines = rf.layer_lines(reference()["layers"][:, :4], got["layers"][:, :4])
    assert lines == [f"layer {l}: BIT-EQUAL over {len(IDS)} tokens" for l in range(4)]


def test_every_row_a_group_keeps_no_logits():
    got = rf.run(FirstLayers(4), IDS[:50], 5, 0, observe=True)
    assert set(got) == {"ids", "layers"} and got["layers"].shape == (50, 4, WIDTH)


def test_layer_lines_name_the_first_tokens():
    ref = reference()["layers"][:, :4]
    got = ref.copy()
    got[20, 2, 3] += 0.5
    lines = rf.layer_lines(ref, got)
    assert lines[2].startswith("layer 2: DIFFERENT at tokens [20] (1), largest difference 0.5") and lines[3].endswith("tokens")


def test_layers_runs_every_token_in_groups(tmp_path):
    ref = tmp_path / "ref.npz"
    rf.save(ref, reference())
    for argv in (["--rows", "3", "--start", "17"], ["--rows", "2", "--start", "17", "--switch"]):
        with pytest.raises(SystemExit):
            rf.main([*argv, "--layers", "4", "--observe", "--out", str(tmp_path), "--reference", str(ref)])


def test_served_flags_are_the_best_preset():
    """P_1 is the reference's build: full.py's parser on SERVED gives serving.install's "best" options, with the observer."""

    from models.demos.blackhole.qwen38_flash_next.persistent import full
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import install

    a = full.parser().parse_args([*rf.SERVED, "--out", "unused"])
    assert install.Options.from_args(a, launches=True) == install.preset_options("best")
    assert a.observe and a.allocated_context == 262144 and a.tokens == 51 and not a.qsa_check and not a.time


def test_first_layers_compares_ids_and_the_first_layers():
    got = rf.run(Toy(), IDS, 3, 17, observe=True)
    ref = reference()
    ref["layers"] = ref["layers"].copy()
    ref["layers"][30, 5] += 1  # a difference in a layer past the first four
    ref["logits"] = ref["logits"] + 1
    res = rf.compare(rf.first_layers(ref, 4), rf.first_layers(got, 4))
    assert set(res) == {"ids", "layers"} and all(same for same, _ in res.values())
    ref["layers"][30, 2] += 1
    assert rf.compare(rf.first_layers(ref, 4), rf.first_layers(got, 4))["layers"] == (False, 30)
    with pytest.raises(ValueError, match="observe"):
        rf.first_layers({"ids": got["ids"]}, 4)


def test_conv_slots_follow_the_served_window():
    """The commit's slots and the next group's older slots, against the served conv window run one token at a time."""

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    for R in (2, 3, 5):
        for p0 in range(16, 20):
            ring = {s: None for s in range(4)}  # slot -> the token it holds, the served one-row way
            for t in range(p0):
                window = [(t + 1 + i) % 4 for i in range(4)]  # Qwen38TTNNGDNState.conv_window at phase t % 4
                ring[window[3]] = t
            mine = dict(ring)
            for g in range(3):
                p = p0 + g * R
                assert [mine[s] for s in rs.older_slots(p)] == [p - 3, p - 2, p - 1]
                for r, s in rs.committed_slots(p, R):
                    mine[s] = p + r
                for t in range(p, p + R):
                    ring[[(t + 1 + i) % 4 for i in range(4)][3]] = t
                assert mine == ring


def test_layers_needs_the_observer(tmp_path):
    ref = tmp_path / "ref.npz"
    rf.save(ref, reference())
    with pytest.raises(SystemExit):
        rf.main(["--rows", "2", "--layers", "4", "--out", str(tmp_path), "--reference", str(ref)])
    with pytest.raises(SystemExit):
        rf.main(["--rows", "2", "--layers", "0", "--observe", "--out", str(tmp_path), "--reference", str(ref)])


class Topology:
    def __init__(self, name):
        self.name = name


class Placed:
    """A tensor stand-in with a topology, as a launch's tensors have."""

    def __init__(self, name):
        self.topology = Topology(name)

    def tensor_topology(self):
        return self.topology

    def update_tensor_topology(self, topology):
        self.topology = topology


def test_a_launch_leaves_every_tensors_topology():
    """generic_op imputes its output's topology from all its inputs; a P_R launch puts every tensor's back (the third group's
    PLE refused a layer-0 row the launch had left sharded on dim 0)."""

    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_pair_probe as pp

    rows = object.__new__(rs.ServedRows)
    ts = [Placed("weights"), None, Placed("state"), Placed("row 0"), pp.RowOf(Placed("block"), 1), Placed("row 1")]
    ran = []

    def run(rig, prog, tensors, timeout, what, on_hang=None):
        ran.append([t.topology.name for t in tensors])
        tensors[-1].update_tensor_topology(Topology("imputed"))

    rows.pp = types.SimpleNamespace(ring_tensors=pp.ring_tensors, run=run)
    rows.rig, rows.a, rows.rpq = None, types.SimpleNamespace(timeout=1.0), None
    rows._run("prog", ts, "a launch")
    assert ran == [["weights", "state", "row 0", "block", "row 1"]]
    assert [t.topology.name for t in pp.ring_tensors(ts)] == ["weights", "state", "row 0", "block", "row 1"]


def test_the_mock_build_runs_four_groups():
    """rows_served's mock build runs four groups and their commits: a state a commit leaves (the conv slots, the recurrent
    state) is read two groups on, and the mock's PLE checks its input's topology as the served one does."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    src = inspect.getsource(rs.main)
    assert '"--groups", type=int, default=4' in src
    assert "require_hidden_sharded" in inspect.getsource(rs.MockSource.ple)


def test_the_kinds_are_the_served_builds():
    """serving.install's rule: a tail on layers 1 to 46, the projection when the next layer is a GDN layer, the output
    projection on every GDN layer; the QSA layers every fourth from 3."""

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    assert rs.QSA_LAYERS == tuple(range(3, 48, 4)) and len(rs.QSA_LAYERS) == 12
    tail = set(range(1, 47))
    proj = {l for l in tail if l + 1 not in rs.QSA_LAYERS}
    outs = {l for l in range(48) if l not in rs.QSA_LAYERS}
    assert rs.KINDS == {l: (l in tail, l in proj, l in outs) for l in range(48)}
    assert [rs.KINDS[l] for l in (0, 1, 2, 3, 4, 46, 47)] == [(False, False, True), (True, True, True), (True, False, True), (True, True, False),
                                                              (True, True, True), (True, False, True), (False, False, False)]


class Strip:
    pass


def fake_one():
    import types

    one = types.SimpleNamespace(one_rect=True, helpers=[(1, 1)], plans={"k": "p1 plan"}, _uniform_caps={"c": 1}, lead_plan="p1 lead plan", infos={"k": "i"},
                                lead_info="li")
    one.t = {l: {"f": Strip(), "kind": "k"} for l in range(4)}
    one.lead_t = {l: {"f": Strip()} for l in (0, 1)}
    return one


def test_a_program_set_puts_p1s_own_objects_back():
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    one = fake_one()
    p1 = rs.ProgramSet.of(one)
    before = ({k: getattr(one, k) for k in rs.PLANNED}, {l: t["f"] for l, t in one.t.items()}, {l: t["f"] for l, t in one.lead_t.items()})
    pr = rs.ProgramSet(dict(one_rect=False, helpers=[], plans={"k": "pr plan"}, _uniform_caps=None, lead_plan="pr lead plan", infos={}, lead_info=None),
                       {l: Strip() for l in range(4)}, {0: Strip(), 1: Strip()})
    pr.put(one)
    assert not one.one_rect and one.helpers == [] and one.plans == {"k": "pr plan"} and all(one.t[l]["f"] is pr.strips[l] for l in range(4))
    p1.put(one)
    after = ({k: getattr(one, k) for k in rs.PLANNED}, {l: t["f"] for l, t in one.t.items()}, {l: t["f"] for l, t in one.lead_t.items()})
    assert all(after[0][k] is before[0][k] for k in rs.PLANNED)
    assert all(after[1][l] is before[1][l] for l in range(4)) and all(after[2][l] is before[2][l] for l in (0, 1))


def test_the_served_state_advances_as_one_row_steps_do():
    """ServedSource.advance: the positions, the GDN conv phases and the QSA states as qstep's hook moves them, n tokens at once."""

    import dataclasses
    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    @dataclasses.dataclass(frozen=True)
    class Qsa:
        epoch: int
        view_id: int
        next_position: int
        compressed_blocks: int
        raw_tail_count: int
        raw_index_tail: object
        kv_staging_owned: bool
        last_selection: object

    @dataclasses.dataclass
    class Gdn:
        conv_phase: int

    @dataclasses.dataclass(frozen=True)
    class Layer:
        position: int
        attention: object

    @dataclasses.dataclass(frozen=True)
    class State:
        position: int
        layers: tuple

    class Module:
        def __init__(self):
            self._next_view_id, self._live_views, self._protected_views = 100, {7: 0}, {7}

        def _allocate_view_id(self, epoch):
            self._next_view_id += 1
            self._live_views[self._next_view_id] = epoch
            return self._next_view_id

    p = 17
    layers = tuple(Layer(p, Qsa(0, 7, p, p // 4, p % 4, None, True, "sel") if rs.is_qsa(l) else Gdn(p % 4)) for l in range(48))
    modules = [types.SimpleNamespace(attention=Module()) for _ in range(48)]
    backend = types.SimpleNamespace(state=State(p, layers))
    import sys

    model_mod = types.ModuleType("model")
    model_mod.Qwen38TTNNTextModelState = lambda position, layers, owner: State(position, layers)
    checked = []
    src = object.__new__(rs.ServedSource)
    src._backend, src._model = backend, types.SimpleNamespace(layers=modules, _state_owner="owner", _validate_state=checked.append)
    name = "models.demos.blackhole.qwen38_flash_next.ttnn.model"
    saved = sys.modules.get(name)
    sys.modules[name] = model_mod
    try:
        src.advance(3)
    finally:
        if saved is None:
            del sys.modules[name]
        else:
            sys.modules[name] = saved
    assert checked == [backend.state]
    st = backend.state
    assert st.position == 20 and all(ls.position == 20 for ls in st.layers)
    for l, ls in enumerate(st.layers):
        if rs.is_qsa(l):
            q = ls.attention
            assert (q.next_position, q.compressed_blocks, q.raw_tail_count, q.raw_index_tail, q.kv_staging_owned, q.last_selection) == (20, 5, 0, None, False, None)
            assert q.view_id in modules[l].attention._live_views and 7 not in modules[l].attention._live_views
        else:
            assert ls.attention.conv_phase == 0 and ls.attention is layers[l].attention  # the fixed-address state, in place


class Memory:
    """L1 as a dict: (chip, NoC x y) -> bytearray, for the snapshot's reads."""

    def __init__(self, size: int):
        self.size, self.cores = size, {}

    def core(self, d, noc) -> bytearray:
        return self.cores.setdefault((d, tuple(noc)), bytearray(self.size))

    def read(self, d, noc, address, n) -> bytes:
        return bytes(self.core(d, noc)[address : address + n])

    def poke(self, d, noc, address, value: int):
        self.core(d, noc)[address : address + 4] = value.to_bytes(4, "little")


def snap_rig(log):
    """A snapshot over three cores of two chips: CTRL (route hub 0 in P_R), a helper (a P_R head core) and a streamer, a hub
    range of 4 KB at 8,192 with CTRL's two fields, P_1's activation range of 256 bytes at 4,096, and two words a one-row launch
    reads first: CTRL's at hub + 1,024 and every core's GO at act + 192."""

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    noc = {(0, 0): (1, 2), (1, 0): (2, 2), (2, 0): (3, 2)}
    kinds = rs.snap_kinds(sorted(noc), (0, 0), [(2, 0)], (9, 9), [], [(1, 0)], {(0, 0): "route hub 0", (1, 0): "P_R head"})
    ranges = {"hub": (8192, 4096), "act": (4096, 256)}
    fields = {("CTRL", "hub"): rs.layout_fields("HUB", {"MAILBOX": 0, "ONES_OFF": 1024, "REGION": 2048}),
              **{(role, "act"): rs.layout_fields("ACT", {"ACT_U": 0, "ACT_IDS": 128, "ACT_GO": 192}) for role in rs.P1_ROLES}}
    reads = [(("hub0",), 8192 + 1024, 8192 + 1028, "CTRL's word"), (("streamer", "helper"), 4096 + 192, 4096 + 256, "GO")]
    mem = Memory(16384)
    return rs.Snap([0, 1], noc, kinds, ranges, fields, reads, mem.read, log), mem, noc


def test_snap_kinds_name_p1s_role_first():
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    kinds = rs.snap_kinds([(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)], (0, 0), [(1, 0)], (2, 0), [(3, 0)], [(4, 0)],
                          {(0, 0): "route hub 0", (4, 0): "aggregator", (5, 0): "fabric"})
    assert kinds == {(0, 0): ("CTRL", "CTRL / route hub 0"), (1, 0): ("streamers", "streamers"), (2, 0): ("hub 2", "hub 2"),
                     (3, 0): ("GDN heads", "GDN heads"), (4, 0): ("helpers", "helpers / aggregator"), (5, 0): ("idle", "idle / fabric")}
    assert rs.layout_fields("QC", {"PARAM": 128, "STAMP": 256, "REGION": 512, "FLAG": True}) == [(128, "QC.PARAM"), (256, "QC.STAMP"), (512, "past QC")]


def test_snap_reports_what_differs_by_kind_and_field():
    """CTRL's word in a named field, a helper's GO word and bytes no layout names: each kind's lines, the words a one-row launch
    reads first marked, and the kinds that are the same listed."""

    lines = []
    snap, mem, noc = snap_rig(lines.append)
    for d in (0, 1):
        mem.poke(d, noc[(0, 0)], 8192 + 1024, 0x3F80)  # CTRL's ONES_OFF at enter
    snap.take()
    assert snap.nonzero((0, 0), "hub") == ["HUB.ONES_OFF 4 bytes"]
    mem.poke(0, noc[(0, 0)], 8192 + 1024, 0)  # CTRL's word lost on chip 0
    mem.poke(1, noc[(1, 0)], 4096 + 192, 7)  # a helper's GO left at 7 on chip 1
    mem.poke(0, noc[(1, 0)], 8192 + 512, 1)  # P_R's scratch on a helper, in the hub range
    mem.poke(0, noc[(1, 0)], 8192 + 540, 1)
    out = snap.compare()
    assert out == lines[1:] and snap.done and lines[0].startswith("rows_served: snap: 3 cores on 2 chips, ranges hub [8,192, 12,288)")
    text = "\n".join(out)
    assert "snap: CTRL / route hub 0 (1 a chip): the same: act\n" in text
    assert "snap: streamers (1 a chip): the same: hub, act\n" in text
    assert "snap: helpers / P_R head (1 a chip): every range differs\n" in text
    assert "snap:   hub range: 4 bytes differ on 1 of 2 cores\nrows_served: snap:     HUB.ONES_OFF" in text
    assert "HUB.ONES_OFF: 4 bytes on 1 cores, e.g. chip 0 core (0, 0) +0x400: 0x00003f80 -> 0x00000000" in text
    assert "A ONE-ROW LAUNCH READS IT FIRST: CTRL's word: 4 bytes differ" in text
    assert "snap:   act range: 4 bytes differ on 1 of 2 cores\nrows_served: snap:     ACT.ACT_GO" in text
    assert "ACT.ACT_GO: 4 bytes on 1 cores, e.g. chip 1 core (1, 0) +0xc0: 0x00000000 -> 0x00000007" in text
    assert "A ONE-ROW LAUNCH READS IT FIRST: GO: 4 bytes differ" in text
    assert "snap:   hub range: 8 bytes differ on 1 of 2 cores\nrows_served: snap:     1 runs" in text
    assert "1 runs: [+0x200, +0x220); e.g. chip 0 core (1, 0) +0x200" in text  # 28 bytes apart: one run


def test_snap_start_check_names_the_cores_whose_slots_are_not_zero():
    lines = []
    snap, mem, noc = snap_rig(lines.append)
    snap.take()
    writes = [(d, noc[c], 4096 + 128, bytes(128)) for d in (0, 1) for c in noc]
    mem.poke(1, noc[(2, 0)], 4096 + 192, 3)
    line = snap.start_check(writes)
    assert line == lines[-1]
    assert "not zero on 1 of 6 cores (streamers; first [(1, (2, 0))])" in line


def test_the_restore_writes_ctrl_back_and_the_start_write():
    """leave: CTRL's hub range tensor allocated again and the host copy enter kept written into it, then OneShot's start write
    on every core of the route's rectangles, before P_1's objects go back; start_writes is oneshot.act_start's."""

    import inspect
    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    Rig = rs._rig_class()
    enter, leave = inspect.getsource(Rig.enter), inspect.getsource(Rig.leave)
    assert enter.index("self.p1_hub = ttnn.from_device(one.hub_t)") < enter.index("ttnn.deallocate(one.hub_t)")
    order = ["fl.sharded_l1(self.mesh, [self.geo.ctrl], osh.HUB_BYTES)", "ttnn.copy_host_to_device_tensor(self.p1_hub, hub_t)",
             "start = self.start_writes()", "ttnn.cluster.write_to_core(d, *noc, address, data)", "self.p1.put(one)"]
    assert [leave.index(x) for x in order] == sorted(leave.index(x) for x in order)
    geo = types.SimpleNamespace(noc={(0, 0): (1, 2), (1, 0): (2, 2), (5, 5): (9, 9)}, rects=[(1, 2, 2, 2)], device_ids=[0, 1])
    rig = types.SimpleNamespace(_osh=osh, geo=geo, p1_act=960256)
    writes = Rig.start_writes(rig)
    assert writes == osh.act_start(geo, 960256) and len(writes) == 4
    assert osh.act_start_missing(writes, geo, 960256) == []


# ---- the accept schedule: groups that keep n of their R rows, the rest rejected tokens


class Leaky(Toy):
    """A commit that keeps every row's state whatever n says: what a rejected row would leave behind."""

    def commit(self, position, n):
        self.calls.append(("commit", position, n))
        self.state = self.slots[-1]
        self.position += n


SCHEDULES = {2: "1,2,2,1,o,1,2,o,o,2,1,1,1,2,o,2,2,1", 3: "3,1,2,o,3,3,2,1,o,o,1,1,3,2,2,o,3", 5: "5,1,4,2,o,3,5,4,3,2,1,o,o,5,1,1,3,2,4,o,5"}


@pytest.mark.parametrize("rows", [2, 3, 5])
@pytest.mark.parametrize("start", [16, 17, 18, 19])
def test_a_group_that_keeps_n_rows_is_bit_equal_to_one_row_steps(rows, start):
    toy = Toy()
    got = rf.run(toy, IDS, rows, start, observe=True, accepts=rf.parse_accepts(SCHEDULES[rows], rows))
    res = rf.compare(reference(), got)
    assert all(same for same, _ in res.values()), res
    kept = {c[2] for c in toy.calls if c[0] == "commit"}
    assert kept >= set(range(1, rows + 1)), f"every n from 1 to {rows} is committed at least once, got {sorted(kept)}"


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_a_commit_that_keeps_a_rejected_row_shows(rows):
    got = rf.run(Leaky(), IDS, rows, 17, observe=True, accepts=rf.parse_accepts(SCHEDULES[rows], rows))
    res = rf.compare(reference(), got)
    assert not res["logits"][0] and res["logits"][1] is not None and res["logits"][1] >= 17


def test_the_rows_after_the_kept_ones_carry_rejected_tokens():
    toy = Toy()
    rf.run(toy, IDS, 5, 17, accepts=rf.parse_accepts("2,5,1,o,3", 5))
    assert toy.tokens[0][:2] == IDS[17:19] and all(t != IDS[19 + r] for r, t in enumerate(toy.tokens[0][2:]))
    assert toy.tokens[1] == IDS[19:24]  # a group that keeps all its rows carries the prompt's own
    assert toy.tokens[2][0] == IDS[24] and all(t != IDS[24 + r] for r, t in enumerate(toy.tokens[2]) if r)
    for tokens, (_, position, _) in zip(toy.tokens, [c for c in toy.calls if c[0] == "group"]):
        assert all(0 <= t < 10**6 for t in tokens) and set(tokens) <= set(IDS), "rejected tokens are the prompt's own other tokens"


def test_accept_units_cover_every_token_once_and_keep_what_is_left():
    for rows in (2, 3, 5):
        units = rf.accept_units(51, 17, rows, rf.parse_accepts(SCHEDULES[rows], rows))
        covered = [t for k, ts, n in units for t in ts[:n]]
        assert covered == list(range(51))
        assert all(len(ts) == rows for k, ts, n in units if k == "group") and all(1 <= n <= rows for k, ts, n in units if k == "group")
        assert units[-1][2] >= 1
    units = rf.accept_units(20, 17, 5, [5])
    assert units[-1] == ("group", [17, 18, 19, 20, 21], 3), "three tokens left: the group keeps three of its five rows"


def test_parse_accepts():
    assert rf.parse_accepts("1, 3,o,2", 3) == [1, 3, None, 2]
    for bad in ("4", "0", "x", "", " , "):
        with pytest.raises(ValueError):
            rf.parse_accepts(bad, 3)


def test_the_accept_schedule_has_its_own_one_row_steps():
    with pytest.raises(ValueError, match="no --switch"):
        rf.run(Toy(), IDS, 3, 17, switch=True, accepts=[1])
    toy = Toy()
    rf.run(toy, IDS, 3, 17, accepts=rf.parse_accepts("2,o", 3))
    kinds = [c[0] for c in toy.calls]
    i = kinds.index("commit")
    assert kinds[i + 1] == "restore" and kinds[i + 2] == "step", "a one-row step after a group runs the restore program first"


def test_main_checks_the_accept_schedule_flags(tmp_path):
    ref = tmp_path / "ref.npz"
    rf.save(ref, reference())
    base = ["--observe", "--out", str(tmp_path), "--reference", str(ref)]
    for argv in (["--rows", "3", "--accept-schedule", "4"], ["--rows", "1", "--accept-schedule", "1"],
                 ["--rows", "3", "--accept-schedule", "2", "--switch"], ["--rows", "3", "--accept-schedule", "2", "--layers", "4"]):
        with pytest.raises(SystemExit):
            rf.main([*argv, *base])


def test_restore_rebuilds_ctrl_constants_after_queued_zero_upload(monkeypatch):
    """A recycled L1 address does not preserve data across sharded_l1's upload."""
    from types import SimpleNamespace as NS

    from models.demos.blackhole.qwen38_flash_next.persistent import layer, oneshot, rows_served

    base = 982656
    ctrl = NS(buffer_address=lambda: base)
    memory = {}
    pending = []

    def allocate(mesh, cores, size):
        pending.append(memory.clear)
        return ctrl

    def sync(mesh):
        while pending:
            pending.pop(0)()

    monkeypatch.setattr(layer, "sharded_l1", allocate)
    one = object.__new__(oneshot.OneShot)
    one.geo = NS(ctrl=(5, 9), device_ids=[1, 0, 3, 2])
    one.poke = lambda d, off, data: memory.__setitem__((d, off), data)
    one.init_hub_constants()
    expected = memory.copy()
    assert len(expected) == 8 and all(any(tile) for tile in expected.values())
    rig = NS(one=one, geo=one.geo, snap=None, inside=True, mesh=object(), base=base, _osh=oneshot,
             _bench=NS(MOCK=False), _ttnn=NS(deallocate=lambda tensor: None, synchronize_device=sync),
             proj_t=object(), extra={}, hub_t=object(), p1=NS(put=lambda obj: None), p1_l1={"hub": base})
    rows_served._rig_class().leave(rig)
    sync(rig.mesh)
    assert not rig.inside and one.hub_t is ctrl
    assert memory == expected


def test_the_rows_program_takes_the_decodes_twelve_layers_and_carries_an_extra_slot_as_bytes(monkeypatch):
    """The served QSA step with the MTP draft layer installed (thirteen layers): the rows program's step, rings and launch index cover the
    decode's twelve; slot 12 is read before a switch and written back after its resets."""

    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    twelve = list(rs.QSA_LAYERS)
    assert rs.decode_layers(twelve) == (twelve, []) and rs.decode_layers(twelve + [48]) == (twelve, [48])
    for bad in (twelve[:-1], twelve + [47], twelve + [48, 48], [48] + twelve, twelve[::-1]):
        with pytest.raises(RuntimeError, match="the served QSA step's layers are"):
            rs.decode_layers(bad)
    mem = {}
    monkeypatch.setattr(qstep, "read", lambda d, noc, address, n: mem.get((d, address), bytes(n)))
    monkeypatch.setattr(qstep, "write", lambda d, noc, address, data: mem.__setitem__((d, address), bytes(data)))
    src = object.__new__(rs.ServedSource)
    src.p1_step = types.SimpleNamespace(layers=twelve + [48], base=1 << 20, geo=types.SimpleNamespace(ctrl_noc=(1, 2), device_ids=[0, 1, 2, 3]))
    at = (1 << 20) + qstep.QH["RING"] + 12 * 4096
    for d in range(4):
        mem[(d, at)] = bytes([d + 1]) * 4096
    kept = src.extra_rings()
    assert [q for q, _ in kept] == [12] and kept[0][1][2] == bytes([3]) * 4096
    assert len(src.p1_rings()) == 12, "the rows layout has twelve ring slots"
    for d in range(4):
        mem[(d, at)] = bytes(4096)  # the switch's reset
    src.write_extra_rings(kept)
    assert src.extra_rings() == kept
    src.p1_step.layers = twelve
    assert src.extra_rings() == [] and rs.MockSource.extra_rings(None) == []
    text = inspect.getsource(rs)
    assert "decode_layers(st.layers)[0], a.fixed" in text, "the rig's QSA step is built from the decode's layers"
    install = text[text.index("def _install_group") : text.index("def pause_group")]
    assert install.index("self.step.reset()") < install.index("self.rows.write_ring(q, ring") < install.index("self.src.write_extra_rings(self.extra_kept)")
    assert text.count("self.src.extra_rings()") == 3  # enter, resume_group, leave's check
