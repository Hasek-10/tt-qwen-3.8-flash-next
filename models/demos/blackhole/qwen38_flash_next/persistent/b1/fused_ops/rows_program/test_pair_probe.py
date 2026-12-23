"""rows_program_pair_probe's bookkeeping (no device): the conv ring's windows, a tail's block row, a launch's tensors, and the
OneShot both layers share."""

from __future__ import annotations

import os

import pytest

_POS = os.environ.get("QWEN38_QSA_POS")
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_pair_probe as pp  # noqa: E402

# the probe sets the QSA position source for its own process; the other tests keep theirs
if _POS is None:
    os.environ.pop("QWEN38_QSA_POS", None)
else:
    os.environ["QWEN38_QSA_POS"] = _POS


class Tensor:
    def __init__(self, address: int):
        self.address = address

    def buffer_address(self) -> int:
        return self.address


@pytest.mark.parametrize("R", [2, 3, 4, 5])
def test_each_group_reads_the_three_slots_before_its_first_token(R):
    slots = ["h0", "h1", "h2"] + [f"t{k}" for k in range(2 * R)]  # the history's three, then a slot a token
    assert slots[pp.window(0, R)] == ["h0", "h1", "h2"]
    # token k's one-row launch reads ring[k : k + 3]: the second group's first token reads what the commit wrote
    assert slots[pp.window(1, R)] == slots[R : R + 3]
    assert slots[pp.window(1, R)][-1] == f"t{R - 1}"


def test_the_second_group_at_two_rows_still_reads_the_history():
    slots = ["h0", "h1", "h2", "t0", "t1", "t2", "t3"]
    assert slots[pp.window(1, 2)] == ["h2", "t0", "t1"]


def test_row_r_of_the_block_tensor_is_32_r_above_it():
    t = Tensor(0x40000)
    assert [pp.RowOf(t, r).buffer_address() for r in (0, 1, 4, 15)] == [0x40000, 0x40020, 0x40080, 0x401E0]
    with pytest.raises(ValueError):
        pp.RowOf(t, pp.BLOCK_ROWS_MAX)


def test_a_launch_takes_each_tensor_once():
    a, b = Tensor(1), Tensor(2)
    assert pp.ring_tensors([a, None, pp.RowOf(b, 1), b, a, pp.RowOf(b, 0)]) == [a, b]


def test_the_rig_loads_the_gdn_layer_before_the_qsa_layer(monkeypatch):
    calls = []
    monkeypatch.setattr(pp.osh, "OneShot", lambda *a, **k: calls.append((a, k)) or "one")
    plain = pp.osh.OneShot
    with pp.two_layers(2):
        assert pp.osh.OneShot("mesh", [3], {"fixed": "bf8"}, tail=[3], defer=True) == "one"
    assert pp.osh.OneShot is plain
    assert calls == [(("mesh", [2, 3], {"fixed": "bf8"}), {"tail": [2, 3], "out": [2], "defer": True})]
