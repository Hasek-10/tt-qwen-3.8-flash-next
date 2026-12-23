"""start_hunt's bisection against a synthetic follower (no device)."""

from __future__ import annotations

import types

import numpy as np

from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import start_hunt as sh

BASE = 0x10000


def test_image_merges_writes():
    im = sh.Image()
    k = (0, (1, 2))
    im.write(k, 100, b"\x00" * 10)
    im.write(k, 200, b"\x01" * 4)
    im.write(k, 105, b"\x02" * 10)  # overlaps the first, reaches 115
    im.write(k, 115, b"\x03" * 2)  # touches it
    assert im.extents(k) == [(100, 117), (200, 204)]
    assert im.get(k, 104, 108) == b"\x00\x02\x02\x02"
    assert im.get(k, 115, 117) == b"\x03\x03"


def test_recording_writes_nothing():
    sent = []
    mod = types.SimpleNamespace(write=lambda *a: sent.append(a))
    im = sh.Image()
    with sh.recording(mod, im):
        mod.write(0, (3, 4), 64, b"ab")
    mod.write(0, (3, 4), 0, b"x")
    assert im.get((0, (3, 4)), 64, 66) == b"ab" and len(sent) == 1


def _rig(needed: dict):
    """A fake device: two kinds; B zeros; the leader leaves 0xff on every byte; the follower is right iff every byte of ``needed``
    (kind -> [(lo, hi)] offsets) is B's."""

    kinds = {(0, (1, 1)): "hub", (0, (2, 2)): "streamers", (0, (2, 3)): "streamers", (1, (1, 1)): "hub"}
    b = sh.Image()
    for key in kinds:
        b.write(key, BASE, bytes(4096))
    dev = {}

    def leader():
        for key in kinds:
            dev[key] = bytearray(b"\xff" * 4096)

    def write(d, noc, addr, data):
        dev[(d, noc)][addr - BASE : addr - BASE + len(data)] = data

    def right() -> bool:
        return all(not any(dev[key][lo:hi]) for key, kind in kinds.items() for lo, hi in needed.get(kind, []))

    return kinds, b, dev, leader, write, right


def test_reduce_finds_the_needed_bytes():
    needed = {"hub": [(0x240, 0x248)], "streamers": [(0x800, 0x804), (0xF00, 0xF40)]}
    kinds, b, dev, leader, write, right = _rig(needed)
    leader()
    a = sh.dump(b, lambda d, noc, addr, n: bytes(dev[(d, noc)][addr - BASE : addr - BASE + n]))
    diff = sh.differences(a, b, kinds, BASE, 64)
    assert diff == {"hub": [(0, 4096)], "streamers": [(0, 4096)]}
    fields = {"hub": [(0, "H.A", 0, 0), (0x200, "H.B", 0, 0), (0x400, "H.C", 0, 0)], "streamers": [(0, "S.A", 0, 0), (0x800, "S.B", 0, 0)]}
    top = [sh.Section(k, tuple(r), k, 0) for k, r in diff.items()]

    def trial(sections):
        leader()
        sh.apply(b, sections, kinds, BASE, write)
        return right()

    def split(s):
        return sh.by_field(s, fields[s.kind]) if s.level == 0 else sh.halves(s, 64)

    res = sh.reduce(top, trial, split)
    assert res.complete
    got = {k: sh._union(r for s in res.keep if s.kind == k for r in s.runs) for k in kinds.values()}
    assert got == {"hub": [(0x240, 0x280)], "streamers": [(0x800, 0x840), (0xF00, 0xF40)]}
    assert res.trials < 60
    assert any("0x240" in w for s in res.keep for w in sh.words(a, b, s, kinds, BASE))


def test_reduce_reports_the_ends():
    kinds, b, dev, leader, write, right = _rig({})
    top = [sh.Section("hub", ((0, 4096),), "hub", 0)]
    res = sh.reduce(top, lambda s: (leader(), sh.apply(b, s, kinds, BASE, write), right())[-1], lambda s: sh.halves(s, 64))
    assert res.keep == [] and "did not reproduce" in res.note
    res = sh.reduce(top, lambda s: False, lambda s: [])
    assert not res.complete and "even with every section" in res.note


def test_halves_and_fields():
    s = sh.Section("k", ((0, 256), (512, 640)), "k", 0)
    a, b = sh.halves(s, 64)
    assert a.nbytes + b.nbytes == s.nbytes and abs(a.nbytes - b.nbytes) <= 64
    assert sh.halves(sh.Section("k", ((0, 64),), "k", 2), 64) == []
    parts = sh.by_field(s, [(0, "A", 0, 0), (128, "B", 0, 0), (600, "C", 0, 0)])
    assert sorted(p.label for p in parts) == ["k A", "k B", "k C"]
    assert sh.field_of([(0, "A", 0, 0), (128, "B", 0, 0)], 200) == "B"
    assert sh.field_of([(0, "A", 64, 4), (1024, "B", 0, 0)], 300) == "after A"


def test_reduce_finds_a_word_every_slot_needs_in_few_trials():
    """Six slots of 512 bytes; the follower needs the last 64 bytes of four of them: found as one periodic section."""

    needed = {"hub": [(0x400 + 512 * j + 448, 0x400 + 512 * j + 512) for j in range(4)], "streamers": []}
    kinds, b, dev, leader, write, right = _rig(needed)
    fields = {"hub": [(0, "H.LOW", 0, 0), (0x400, "H.PART", 512, 6)], "streamers": [(0, "S", 0, 0)]}
    top = [sh.Section("hub", ((0, 4096),), "hub", 0), sh.Section("streamers", ((0, 4096),), "streamers", 0)]

    def trial(sections):
        leader()
        sh.apply(b, sections, kinds, BASE, write)
        return right()

    res = sh.reduce(top, trial, lambda s: sh.by_field(s, fields[s.kind]) if s.level == 0 else sh.halves(s, 64))
    assert res.complete and len(res.keep) == 1
    s = res.keep[0]
    assert s.period == (0x400, 512, 6) and sh._in_slot(s) == [(448, 512)]
    assert res.trials < 20, res.trials
    assert "slots of 512 bytes" in sh.describe(s)
