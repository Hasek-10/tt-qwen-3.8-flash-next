"""P_1's start write of the activation row's ids and GO slots (oneshot.act_start), on the mock's geometry."""

from __future__ import annotations

import inspect

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

ACT = 960_000  # the activation tensor's address on the chips (full.py's install)


@pytest.fixture(scope="module")
def geo():
    mesh = osh.open_mesh()
    try:
        yield bench.geometry(mesh, fl.R)
    finally:
        osh.close_mesh(mesh)


def test_the_window_is_the_ids_and_go_slots():
    assert osh.ACT_START == (fl.ACT["ACT_IDS"], fl.ACT_BYTES) == (22_528, 22_656)
    assert fl.ACT["ACT_GO"] - fl.ACT["ACT_IDS"] == 64 and fl.ACT_BYTES - fl.ACT["ACT_GO"] == 64


def test_act_start_writes_every_core_of_the_rectangles(geo):
    cores = osh.rect_cores(geo)
    assert len(cores) == sum(r[4] for r in geo.rects) == geo.grid[0] * geo.grid[1]
    assert {tuple(c) for c in geo.streamers} <= set(cores) and tuple(geo.ctrl) in cores
    w = osh.act_start(geo, ACT)
    assert len(w) == len(cores) * len(geo.device_ids)
    assert {a for _, _, a, _ in w} == {ACT + fl.ACT["ACT_IDS"]} and {bytes(x) for *_, x in w} == {bytes(128)}
    assert osh.act_start_missing(w, geo, ACT) == []


@pytest.mark.parametrize("cut", ["the GO word alone", "the ids slot alone", "the streamers alone", "one chip", "a byte not zero"])
def test_a_partial_start_write_is_caught(geo, cut):
    w = osh.act_start(geo, ACT)
    go = ACT + fl.ACT["ACT_GO"]
    if cut == "the GO word alone":
        w = [(d, n, go, bytes(4)) for d, n, _, _ in w]
    elif cut == "the ids slot alone":
        w = [(d, n, a, x[:64]) for d, n, a, x in w]
    elif cut == "the streamers alone":
        nocs = {tuple(geo.noc[tuple(c)]) for c in geo.streamers}
        w = [x for x in w if x[1] in nocs]
    elif cut == "one chip":
        if len(geo.device_ids) == 1:
            pytest.skip("one chip")
        w = [x for x in w if x[0] == geo.device_ids[0]]
    else:
        w = w + [(w[-1][0], w[-1][1], go + 60, b"\x01")]
    assert osh.act_start_missing(w, geo, ACT)


def test_oneshot_writes_it_before_any_launch():
    src = inspect.getsource(osh.OneShot.__init__)
    assert src.index("self.act_t = fl.sharded_l1(") < src.index("act_start(self.geo, self.act)")
    assert "ttnn.cluster.write_to_core(d, *noc, address, data)" in src
