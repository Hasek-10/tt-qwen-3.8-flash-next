# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""state_snapshot.py over a fake device: a toy model whose step reads exactly what a decode step at position p reads (every
GDN and PLE tensor, the K|V rows and block keys below p, the open block's raw keys) and writes what one writes.  A state
that is saved, run on, restored and run on again must give the same rows bit for bit, and only then.
No device: bin/offchip fast79 py -m pytest -q .../persistent/test_state_snapshot.py"""

import dataclasses
import hashlib
import json

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss

CHIPS, ALLOCATED, QSA_LAYERS = 4, 1024, (3, 7)
N_LAYERS = 8


class T:
    """A device tensor: ``data`` is [chips, *shape]."""

    def __init__(self, shape, dtype="bf16", layout="TILE"):
        self.data = np.zeros((CHIPS, *shape), np.uint16 if dtype == "bf16" else np.float32)
        self.dtype, self.layout, self.allocated = dtype, layout, True


class Host:
    def __init__(self, data, dtype, layout):
        self.data, self.dtype, self.layout = data, dtype, layout


class Ops:
    def __init__(self):
        self.freed, self.kv_writes = 0, []

    def sync(self):
        pass

    def download(self, t):
        assert t.allocated, "a read of a freed tensor"
        return Host(t.data.copy(), t.dtype, t.layout)

    def describe(self, t):
        return {"dtype": t.dtype, "layout": t.layout, "shape": list(t.data.shape[1:]), "shards": int(t.data.shape[0])}

    def rows(self, t):
        return int(t.data.shape[-2])

    def shard_bytes(self, host):
        return [host.data[c].tobytes() for c in range(host.data.shape[0])]

    def dump(self, path, host):
        with open(path, "wb") as f:
            np.savez(f, data=host.data, meta=np.array([host.dtype, host.layout]))

    def load(self, path):
        with np.load(path) as z:
            return Host(z["data"], str(z["meta"][0]), str(z["meta"][1]))

    def copy_into(self, host, t):
        assert t.allocated and host.data.shape == t.data.shape and host.dtype == t.dtype
        t.data[...] = host.data

    def slice_rows(self, t, rows):
        part = T(t.data.shape[1:], t.dtype, t.layout)
        part.data = t.data[..., :rows, :].copy()
        return part

    def free(self, t):
        assert t.allocated, "a tensor freed twice"
        t.allocated = False
        self.freed += 1

    def write_kv(self, cache, host, rows):
        assert rows % 32 == 0 and not cache.data.any(), "the K|V cache is written into a fresh, zeroed cache"
        self.kv_writes.append(rows)
        cache.data[..., :rows, :] = host.data[..., :rows, :]

    def write_keys(self, cache, host, rows):
        cache.data[...] = 0
        cache.data[..., :rows, :] = host.data

    def read_rings(self, step):
        return None if step is None else [[step.rings[q][c].tobytes() for c in range(CHIPS)] for q in range(len(step.layers))]

    def write_rings(self, step, rings):
        for q, per_chip in enumerate(rings):
            for c, data in enumerate(per_chip):
                step.rings[q][c] = np.frombuffer(data, np.uint8).copy()

    def context_list(self, context):
        return None if context is None else list(context)

    def token_context(self, values):
        return None if values is None else list(values)


@dataclasses.dataclass
class Gdn:
    recurrent: T
    conv: tuple
    conv_phase: int = 0


@dataclasses.dataclass
class Ple:
    conv: tuple
    token_context: list | None = None


@dataclasses.dataclass(frozen=True)
class Qsa:
    next_position: int
    compressed_blocks: int
    raw_tail_count: int
    raw_index_tail: object
    packed_kv_cache: T
    compressed_index_cache: T
    kv_staging: T
    kv_staging_owned: bool = True
    last_selection: object = None


@dataclasses.dataclass(frozen=True)
class Layer:
    position: int
    attention: object
    ple: object


@dataclasses.dataclass(frozen=True)
class State:
    position: int
    layers: tuple
    _owner: object = None


class Step:
    """The QSA launch's stand-in: the rings in the hub's L1, on or off."""

    def __init__(self):
        self.layers, self.enabled, self._position_written = list(QSA_LAYERS), True, None
        self.rings = [[np.zeros(ss.RING_BYTES, np.uint8) for _ in range(CHIPS)] for _ in QSA_LAYERS]


class Built:
    def __init__(self, launch=True):
        self.step = Step() if launch else None


class Model:
    def __init__(self, allocated=ALLOCATED):
        self.allocated, self.resets = allocated, 0

    def _qsa(self):
        return Qsa(0, 0, 0, None, T((1, self.allocated, 8), layout="ROW_MAJOR"), T((1, self.allocated // 4, 4)), T((1, 32, 8), layout="ROW_MAJOR"))

    def allocate_state(self):
        layers = []
        for index in range(N_LAYERS):
            attention = self._qsa() if index in QSA_LAYERS else Gdn(T((3, 4, 4), "fp32"), tuple(T((1, 1, 6)) for _ in range(4)))
            layers.append(Layer(0, attention, Ple(tuple(T((1, 4, 6)) for _ in range(9))) if index == 1 else None))
        return State(0, tuple(layers), self)

    def reset_state(self, state):
        self._validate_state(state)
        self.resets += 1
        for layer in state.layers:  # the QSA caches are freed and allocated again; the GDN and PLE tensors zeroed in place
            if ss.is_qsa(layer.attention):
                for t in (layer.attention.packed_kv_cache, layer.attention.compressed_index_cache):
                    t.allocated = False
            else:
                layer.attention.recurrent.data[...] = 0
                for t in layer.attention.conv:
                    t.data[...] = 0
                layer.attention.conv_phase = 0
            if layer.ple is not None:
                for t in layer.ple.conv:
                    t.data[...] = 0
                layer.ple.token_context = None
        return State(0, tuple(dataclasses.replace(layer, position=0, attention=self._qsa() if ss.is_qsa(layer.attention) else layer.attention)
                              for layer in state.layers), self)

    def _validate_state(self, state):
        assert state._owner is self
        for layer in state.layers:
            assert layer.position == state.position, "a layer is not at the model's position"


def _fill(h, salt, array):
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(h + salt.encode()).digest()[:8], "little"))
    if array.dtype == np.float32:
        return rng.standard_normal(array.shape).astype(np.float32)
    return rng.integers(1, 65535, array.shape, dtype=np.uint16)  # never zero: an unwritten row is told from a written one


def step(state, token, built):
    """One decode step of the toy at the state's position.  -> (the state after, the row: a hash of everything read)."""

    p, launch = state.position, built.step is not None and built.step.enabled
    h, layers = hashlib.sha256(f"{token}/{p}".encode()), []
    for index, layer in enumerate(state.layers):
        a = layer.attention
        if ss.is_qsa(a):
            q = QSA_LAYERS.index(index)
            assert a.next_position == p and a.packed_kv_cache.allocated
            h.update(a.packed_kv_cache.data[..., :p, :].tobytes())
            h.update(a.compressed_index_cache.data[..., : p // 4, :].tobytes())
            row = _fill(h.digest(), f"kv{index}", a.packed_kv_cache.data[..., 0, :])
            raw = _fill(h.digest(), f"raw{index}", np.zeros((CHIPS, 64), np.uint16))
            if launch:
                assert a.raw_index_tail is None
                ring = built.step.rings[q]
                for c in range(CHIPS):
                    h.update(ring[c][: 128 * (p % 4)].tobytes())  # the open block's raw keys, slots 0 .. p % 4 - 1
                    ring[c][128 * (p % 4): 128 * (p % 4 + 1)] = raw[c].view(np.uint8)
                a.packed_kv_cache.data[..., p, :] = row
                tail, staging, owned = None, a.kv_staging, False
                block = np.stack([ring[c][:512] for c in range(CHIPS)])
            else:
                tail = (a.raw_index_tail or []) + [raw]
                h.update(b"".join(r.tobytes() for r in tail[:-1]))
                h.update(a.kv_staging.data[..., : p % 32, :].tobytes())
                staging, owned = a.kv_staging, True
                staging.data[..., p % 32, :] = row
                a.packed_kv_cache.data[..., p - p % 32: p - p % 32 + 32, :] = staging.data  # the whole tile, as today's write
                if p % 32 == 31:
                    staging = T((1, 32, 8), layout="ROW_MAJOR")
                block = np.concatenate([r.view(np.uint8) for r in tail], axis=1) if p % 4 == 3 else None
                tail = None if p % 4 == 3 else tail
            if p % 4 == 3:
                key = hashlib.sha256(block.tobytes()).digest()
                a.compressed_index_cache.data[..., p // 4, :] = np.frombuffer(key[:8], np.uint16)
            a = dataclasses.replace(a, next_position=p + 1, compressed_blocks=(p + 1) // 4, raw_tail_count=(p + 1) % 4, raw_index_tail=tail,
                                    kv_staging=staging, kv_staging_owned=owned)
        else:
            assert a.conv_phase == p % 4
            h.update(a.recurrent.data.tobytes())
            for t in a.conv:
                h.update(t.data.tobytes())
            a.recurrent.data[...] = _fill(h.digest(), f"rec{index}", a.recurrent.data)
            a.conv[a.conv_phase].data[...] = _fill(h.digest(), f"conv{index}", a.conv[0].data)
            a.conv_phase = (a.conv_phase + 1) % 4
        if layer.ple is not None:
            for t in layer.ple.conv:
                h.update(t.data.tobytes())
            h.update(repr(layer.ple.token_context).encode())
            layer.ple.conv[p % 9].data[...] = _fill(h.digest(), "ple", layer.ple.conv[0].data)
            layer.ple.token_context = ((layer.ple.token_context or [0, 0]) + [token])[-2:]
        layers.append(dataclasses.replace(layer, position=p + 1, attention=a))
    return State(p + 1, tuple(layers), state._owner), h.hexdigest()


IDS = list(range(100, 200))
OPTIONS = {name: False for name in ss.OPTION_CLASS}


def made(**changes):
    env = {name: "" for name in (*ss.ENV_BITS, *ss.ENV_SPEED)}
    base = {"commit": "c" * 40, "dirty": False, "path": "hybrid", "options": dict(OPTIONS), "allocated_context": ALLOCATED, "context": 51,
            "corpus_item": "", "env": env}
    options = {k: v for k, v in changes.items() if k in OPTIONS}
    base["options"].update(options)
    base.update({k: v for k, v in changes.items() if k not in OPTIONS})
    return base


def run(model, built, n, state=None, first=0):
    state = model.allocate_state() if state is None else state
    rows = []
    for t in range(first, first + n):
        state, row = step(state, IDS[t], built)
        rows.append(row)
    return state, rows


def quiet(message):
    pass


def test_a_saved_state_restored_in_place_gives_the_same_tokens(tmp_path):
    model, built, ops = Model(), Built(), Ops()
    state, _ = run(model, built, 47)
    ss.save(tmp_path / "s", state=state, built=built, ops=ops, made=made(), ids=IDS, log=quiet)
    state, first = run(model, built, 4, state, 47)
    state = ss.restore(ss.Snapshot(tmp_path / "s"), model=model, state=state, built=built, ops=ops, now=made(), ids=IDS, log=quiet)
    assert state.position == 47 and model.resets == 1
    _, again = run(model, built, 4, state, 47)
    assert again == first


@pytest.mark.parametrize("position", [47, 48, 50, 51, 64])
def test_a_new_process_with_one_warm_up_step_continues_bit_for_bit(tmp_path, position):
    model, built, ops = Model(), Built(), Ops()
    state, _ = run(model, built, position)
    manifest = ss.save(tmp_path / "s", state=state, built=built, ops=ops, made=made(), ids=IDS, log=quiet)
    _, want = run(model, built, 6, state, position)
    assert (manifest["rings"] is not None) and manifest["qsa_form"] == "launch"
    other, other_built = Model(), Built()  # another process: its own model, launches and rings
    warm, _ = run(other, other_built, 1)
    state2 = ss.restore(ss.Snapshot(tmp_path / "s"), model=other, state=warm, built=other_built, ops=Ops(), now=made(), ids=IDS, log=quiet)
    _, got = run(other, other_built, 6, state2, position)
    assert got == want
    assert other_built.step._position_written is None


def test_only_the_filled_part_of_the_caches_is_saved(tmp_path):
    model, built, ops = Model(), Built(), Ops()
    state, _ = run(model, built, 51)
    manifest = ss.save(tmp_path / "s", state=state, built=built, ops=ops, made=made(), ids=IDS, log=quiet)
    entries = {e["name"]: e for e in manifest["tensors"]}
    assert entries["L03.qsa.kv"]["rows"] == 64 + ss.MARGIN and entries["L03.qsa.kv"]["filled"] == 51 and entries["L03.qsa.kv"]["allocated"] == ALLOCATED
    assert entries["L03.qsa.keys"]["rows"] == 32 + ss.MARGIN and entries["L03.qsa.keys"]["filled"] == 12
    assert not any(name.endswith("staging") for name in entries)  # the launches keep no staging rows
    assert manifest["bytes"] == sum(e["file_bytes"] for e in manifest["tensors"]) + len(QSA_LAYERS) * CHIPS * ss.RING_BYTES
    restore_ops = Ops()
    ss.restore(ss.Snapshot(tmp_path / "s"), model=model, state=state, built=built, ops=restore_ops, now=made(), ids=IDS, log=quiet)
    assert restore_ops.kv_writes == [64] * len(QSA_LAYERS)


def test_a_state_of_todays_attention_is_saved_at_a_tile_boundary_and_serves_both_forms(tmp_path):
    model, today, ops = Model(), Built(launch=False), Ops()
    state, _ = run(model, today, 64)
    manifest = ss.save(tmp_path / "s", state=state, built=today, ops=ops, made=made(), ids=IDS, log=quiet)
    assert manifest["qsa_form"] == "today" and manifest["rings"] is None and any(e["kind"] == "staging" for e in manifest["tensors"])
    _, want_today = run(model, today, 5, state, 64)
    a = Model()
    warm, _ = run(a, today, 1)
    got_state = ss.restore(ss.Snapshot(tmp_path / "s"), model=a, state=warm, built=today, ops=Ops(), now=made(), ids=IDS, log=quiet)
    assert run(a, today, 5, got_state, 64)[1] == want_today
    # the long context's way: the fill on today's attention, then the launches take over at the block boundary
    b, launches = Model(), Built()
    ref_state, _ = run(Model(), today, 64)
    want_launch = run(None, launches, 5, ref_state, 64)[1]
    b_built = Built()
    warm, _ = run(b, b_built, 1)
    got_state = ss.restore(ss.Snapshot(tmp_path / "s"), model=b, state=warm, built=b_built, ops=Ops(), now=made(), ids=IDS, log=quiet)
    assert run(b, b_built, 5, got_state, 64)[1] == want_launch


def test_todays_attention_inside_a_block_is_refused_at_save(tmp_path):
    model, today = Model(), Built(launch=False)
    state, _ = run(model, today, 50)
    with pytest.raises(ss.Refused, match="inside a block"):
        ss.save(tmp_path / "s", state=state, built=today, ops=Ops(), made=made(), ids=IDS, log=quiet)
    assert not (tmp_path / "s").exists() and not list(tmp_path.iterdir())


def test_forms_that_cannot_be_restored_are_refused_before_the_state_is_touched(tmp_path):
    model, built = Model(), Built()
    state, _ = run(model, built, 51)
    ss.save(tmp_path / "ring", state=state, built=built, ops=Ops(), made=made(), ids=IDS, log=quiet)
    state48, _ = run(Model(), built, 48)
    ss.save(tmp_path / "b48", state=state48, built=built, ops=Ops(), made=made(), ids=IDS, log=quiet)
    today_model, today = Model(), Built(launch=False)
    warm, _ = run(today_model, today, 1)
    for name, why in (("ring", "inside a block"), ("b48", "staging")):
        with pytest.raises(ss.Refused, match=why):
            ss.restore(ss.Snapshot(tmp_path / name), model=today_model, state=warm, built=today, ops=Ops(), now=made(), ids=IDS, log=quiet)
    assert today_model.resets == 0 and warm.position == 1
    assert ss.check_forms("launch", "launch", 51) is None and ss.check_forms("today", "launch", 8192) is None
    assert ss.check_forms("today", "today", 8192) is None and ss.check_forms("launch", "today", 64) is None
    assert ss.check_forms("launch", "today", 48) and ss.check_forms("today", "launch", 50)


@pytest.mark.parametrize("now, ignore, why", [
    (dict(allocated_context=2048), (), "allocated_context"),
    (dict(path="today"), (), "path"),
    (dict(lead_tail=True), (), "lead_tail"),
    (dict(fixed=True), (), "bits"),
    (dict(fuse_gdn_row_sfpu=4), (), "fuse_gdn_row_sfpu"),
    (dict(commit="d" * 40), (), "commit"),
    (dict(commit="d" * 40, lead_tail=True), ("commit",), "lead_tail"),
    (dict(corpus_item="long-moby-dick-32704"), (), "corpus item"),
    (dict(), ("everything",), "state-ignore"),
])
def test_a_snapshot_of_another_build_is_refused(tmp_path, now, ignore, why):
    model, built = Model(), Built()
    state, _ = run(model, built, 51)
    ss.save(tmp_path / "s", state=state, built=built, ops=Ops(), made=made(), ids=IDS, log=quiet)
    with pytest.raises(ss.Refused, match=why):
        ss.restore(ss.Snapshot(tmp_path / "s"), model=model, state=state, built=built, ops=Ops(), now=made(**now), ids=IDS, ignore=ignore, log=quiet)
    assert model.resets == 0


def test_env_that_chooses_kernels_is_bits(tmp_path):
    model, built = Model(), Built()
    state, _ = run(model, built, 51)
    ss.save(tmp_path / "s", state=state, built=built, ops=Ops(), made=made(), ids=IDS, log=quiet)
    now = made()
    now["env"]["QWEN38_FUSED"] = "final_mixer"
    with pytest.raises(ss.Refused, match="QWEN38_FUSED"):
        ss.restore(ss.Snapshot(tmp_path / "s"), model=model, state=state, built=built, ops=Ops(), now=now, ids=IDS, log=quiet)


def test_speed_switches_share_a_snapshot_and_the_log_says_which(tmp_path):
    model, built = Model(), Built()
    state, _ = run(model, built, 51)
    ss.save(tmp_path / "s", state=state, built=built, ops=Ops(), made=made(), ids=IDS, log=quiet)
    notes = []
    now = made(qsa_tight_rects=True, ple_hoist=True, qsa_tail_proj=True, lm_head=True, fuse_gdn_row_sfpu=2, commit="d" * 40, lead_tail=True)
    now["options"]["a_new_switch"] = True
    now["env"]["QWEN38_QSA_POS"] = "device"
    ss.restore(ss.Snapshot(tmp_path / "s"), model=model, state=state, built=built, ops=Ops(), now=now, ids=IDS, ignore=("commit", "bits"), log=notes.append)
    text = "\n".join(notes)
    assert "speed switches differ" in text and "qsa_tail_proj" in text and "fuse_gdn_row_sfpu" not in text  # 0 and 2 are the same bits
    assert "logits alone" in text and "does not classify" in text and "a_new_switch" in text and "QWEN38_QSA_POS" in text
    assert "change the state's bits differ: lead_tail" in text and "the commit was" in text


def test_other_tokens_another_model_or_a_damaged_directory_are_refused(tmp_path):
    model, built = Model(), Built()
    state, _ = run(model, built, 51)
    ss.save(tmp_path / "s", state=state, built=built, ops=Ops(), made=made(), ids=IDS, log=quiet)
    with pytest.raises(ss.Refused, match="exists"):
        ss.save(tmp_path / "s", state=state, built=built, ops=Ops(), made=made(), ids=IDS, log=quiet)
    snapshot = ss.Snapshot(tmp_path / "s")
    with pytest.raises(ss.Refused, match="tokens"):
        ss.restore(snapshot, model=model, state=state, built=built, ops=Ops(), now=made(), ids=[1] + IDS[1:], log=quiet)
    small = Model(allocated=512)  # --allocated-context, were the manifest's own check passed
    with pytest.raises(ss.Refused, match="rows allocated"):
        ss.restore(snapshot, model=small, state=small.allocate_state(), built=built, ops=Ops(), now=made(), ids=IDS, log=quiet)
    with pytest.raises(ss.Refused, match="holds no snapshot"):
        ss.Snapshot(tmp_path / "nothing")
    manifest = json.loads((tmp_path / "s" / ss.MANIFEST).read_text())
    (tmp_path / "v").mkdir()
    (tmp_path / "v" / ss.MANIFEST).write_text(json.dumps({**manifest, "version": 99}))
    with pytest.raises(ss.Refused, match="version 99"):
        ss.Snapshot(tmp_path / "v")
    # a file whose values changed (same size): refused when it is read, before the state is reset
    name = "L00.gdn.recurrent"
    host = Ops().load(tmp_path / "s" / f"{name}.tensorbin")
    host.data[0, 0, 0, 0] += 1
    Ops().dump(tmp_path / "s" / f"{name}.tensorbin", host)
    with pytest.raises(ss.Refused, match="not the ones the manifest records"):
        ss.restore(ss.Snapshot(tmp_path / "s"), model=model, state=state, built=built, ops=Ops(), now=made(), ids=IDS, log=quiet)
    assert model.resets == 0
    (tmp_path / "s" / ss.RINGS).write_bytes(b"x")
    with pytest.raises(ss.Refused, match="rings"):
        ss.Snapshot(tmp_path / "s")


def test_rows_written_beyond_the_position_are_refused_at_save(tmp_path):
    model, built = Model(), Built()
    state, _ = run(model, built, 51)
    state.layers[3].attention.packed_kv_cache.data[0, 0, 60, 0] = 7  # a rolled-back branch's row
    with pytest.raises(ss.Refused, match="beyond row 51"):
        ss.save(tmp_path / "s", state=state, built=built, ops=Ops(), made=made(), ids=IDS, log=quiet)


def test_a_state_inside_a_step_is_refused(tmp_path):
    model, built = Model(), Built()
    state, _ = run(model, built, 8)
    broken = dataclasses.replace(state, layers=(dataclasses.replace(state.layers[0], position=7), *state.layers[1:]))
    with pytest.raises(ss.Refused, match="inside a step"):
        ss.save(tmp_path / "s", state=broken, built=built, ops=Ops(), made=made(), ids=IDS, log=quiet)
    state.layers[0].attention.conv_phase = 2
    with pytest.raises(ss.Refused, match="phase"):
        ss.save(tmp_path / "s", state=state, built=built, ops=Ops(), made=made(), ids=IDS, log=quiet)


def test_the_read_back_names_what_a_restore_missed(tmp_path):
    model, built, ops = Model(), Built(), Ops()
    state, _ = run(model, built, 51)
    ss.save(tmp_path / "s", state=state, built=built, ops=ops, made=made(), ids=IDS, log=quiet)
    snapshot = ss.Snapshot(tmp_path / "s")
    assert ss.verify_state(snapshot, state, built, ops) == []
    state.layers[1].ple.conv[2].data[0, 0, 0, 0] ^= 1
    state.layers[3].attention.compressed_index_cache.data[1, 0, 3, 0] ^= 1
    built.step.rings[1][2][5] ^= 1
    state.layers[2].attention.conv_phase = 0
    assert ss.verify_state(snapshot, state, built, ops) == ["L01.ple.conv2", "L03.qsa.keys", "rings", "L02.conv_phase"]

    class Lossy(Ops):
        def write_rings(self, step, rings):
            pass

    for q in range(len(QSA_LAYERS)):
        built.step.rings[q][0][:] = 0
    with pytest.raises(RuntimeError, match="does not read back"):
        ss.restore(snapshot, model=model, state=state, built=built, ops=Lossy(), now=made(), ids=IDS, log=quiet)


def test_every_option_of_the_wiring_is_classified():
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import install

    fields = {f.name for f in dataclasses.fields(install.Options)}
    assert fields == set(ss.OPTION_CLASS), (fields ^ set(ss.OPTION_CLASS))
    assert set(ss.OPTION_CLASS.values()) == {ss.BITS, ss.OUTPUT, ss.SPEED}
    assert ss.OPTION_CLASS["lead_tail"] == ss.BITS  # the one change admitted on the acceptance replay, not on bit equality
    best = dataclasses.asdict(install.PRESETS["best"])
    six = {"qsa_tight_rects": True, "ple_hoist": True, "ple_pair": True, "qsa_relay": True, "qsa_pack": True, "qsa_tail_proj": True}
    assert list(ss.option_differences(best, {**best, **six})) == [ss.SPEED]  # the session's snapshot is shared by the six switches
    assert ss.BITS in ss.option_differences(best, {**best, "lead_tail": False})


def test_made_with_records_the_options_and_the_environment():
    m = ss.made_with(options={"tail": True}, allocated_context=262144, context=51, environ={"QWEN38_FUSED": "final_mixer", "HOME": "/x"},
                     identity={"commit": "abc", "dirty": True})
    assert m["options"] == {"tail": True} and m["env"]["QWEN38_FUSED"] == "final_mixer" and "HOME" not in m["env"]
    assert m["commit"] == "abc" and m["allocated_context"] == 262144 and m["path"] == "hybrid"
    assert ss.ids_digest([1, 2, 3, 4], 3) == ss.ids_digest([1, 2, 3, 9], 3) != ss.ids_digest([1, 2, 4, 9], 3)


def test_compare_arrays_counts_tokens_from_the_references_start():
    rng = np.random.default_rng(0)
    ref = {"ids": np.arange(51), "logits": rng.standard_normal((51, 16)).astype(np.float32), "layers": rng.standard_normal((51, 3, 8)).astype(np.float32),
           "hidden": rng.standard_normal((51, 8)).astype(np.float32), "final": rng.standard_normal((51, 8)).astype(np.float32)}
    got = {name: value[47:].copy() for name, value in ref.items()}
    result = ss.compare_arrays(ref, got, 47)
    assert ss.all_equal(result) and list(result) == list(ss.ARRAYS) and ss.compare_line(result).startswith("bit-equal (5 arrays")
    got["layers"][2, 1, 3] = np.nextafter(got["layers"][2, 1, 3], np.float32(9))  # one bit, in token 49
    got["logits"][0, 0] = -got["logits"][0, 0]
    result = ss.compare_arrays(ref, got, 47)
    assert result["layers"] == "DIFFERENT from token 49 on (1 of 4 tokens differ)" and result["logits"].startswith("DIFFERENT from token 47")
    assert not ss.all_equal(result) and "3 bit-equal, 2 DIFFERENT" in ss.compare_line(result)
    del got["hidden"]
    assert ss.compare_arrays(ref, got, 47)["hidden"] == "only in the reference"
    assert ss.compare_arrays(ref, {"ids": np.arange(47, 51).astype(np.int32)}, 47)["ids"].startswith("shapes")
    assert -0.0 == 0.0 and ss.compare_arrays({"final": np.zeros((2, 2), np.float32)}, {"final": -np.zeros((2, 2), np.float32)})["final"].startswith("DIFFERENT")
    assert ss.compare_line({}) == "nothing to compare" and not ss.all_equal({})


def test_restored_tensors_pass_the_models_own_checks_on_the_mock_cluster(tmp_path):
    """state_snapshot_check.py, in a process of its own (it opens the mock mesh): today's GDN and PLE states and QSA caches
    tagged as the model tags them, both snapshot forms restored into both builds through TtnnOps, every tensor through the
    model's placement checks.  The first 8K load on the chips failed these (block keys with a flat (4,) distribution)."""

    import os
    import subprocess
    import sys

    if not os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        pytest.skip("the mock cluster is not the environment (bin/offchip)")
    run = subprocess.run([sys.executable, "-m", "models.demos.blackhole.qwen38_flash_next.persistent.state_snapshot_check", str(tmp_path / "check")],
                         capture_output=True, text=True, timeout=900)
    lines = [l for l in run.stdout.splitlines() if l.startswith("a ") or l.startswith("STATE CHECK")]
    assert run.returncode == 0 and lines[-1:] == ["STATE CHECK OK"] and len(lines) == 5, run.stdout[-1500:] + run.stderr[-3000:]
