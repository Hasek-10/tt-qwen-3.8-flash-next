# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the position bookkeeping (serving/position.py) against the spike's and production's rules."""

from __future__ import annotations

import types

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent.serving import _source
from models.demos.blackhole.qwen38_flash_next.persistent.serving import position as pos

QSTEP = _source.PERSISTENT / "qstep.py"


def spike_plan_rows():
    fl = types.SimpleNamespace(S=pos.STREAMERS, RING=pos.RING)
    return _source.load_function(QSTEP, "plan_rows", {"fl": fl})


def spike_row_places():
    # the ring branch only reads QH["RING"]; the other keys are for the other branches
    qh = {"RING": 0, "SLOT": 1 << 20, "SS": 2 << 20, "GATEF": 3 << 20}
    names = {"QH": qh, "S_IQ": 0, "SS_IQ": 0, "S_K": 0, "SS_K": 0, "S_V": 0, "S_Q": 0, "SS_Q": 0}
    return _source.load_function(QSTEP, "row_places", names)


@pytest.mark.parametrize("tile_rows", [0, 1, 3, 4, 159, 160, 161, 1000, 2048, 2560])
def test_plan_rows_is_the_spikes(tile_rows):
    assert pos.plan_rows(tile_rows) == spike_plan_rows()(tile_rows)


@pytest.mark.parametrize("tile_rows", [0, 1, 7, 160, 333, 2048, 2560])
def test_closed_form_rows_equal_the_plan(tile_rows):
    plan = pos.plan_rows(tile_rows)
    for chip in range(pos.RING):
        for streamer in range(pos.STREAMERS):
            assert pos.streamer_rows(tile_rows, chip, streamer) == plan[chip][streamer]
    assert pos.rows_per_streamer_max(tile_rows) == max(len(r) for chip in plan for r in chip)
    assert sorted(r for chip in plan for rows in chip for r in rows) == list(range(tile_rows))


def test_rows_plan_limit_covers_the_production_allocation():
    top = pos.max_supported_position()
    assert pos.rows_per_streamer_max(pos.key_tile_rows((top + 1) // 4)) == pos.MAX_ROWS
    assert pos.rows_per_streamer_max(pos.key_tile_rows((top + 2) // 4)) == pos.MAX_ROWS + 1
    # 262,144 allocated (the unit's --allocated-context): 65,536 blocks, 2,048 key tile rows, 13 a streamer
    last = 262_144 - 1
    assert pos.step_args(last).tile_rows == 2048
    assert pos.step_args(last).max_rows == 13
    assert top >= last


@pytest.mark.parametrize("position", range(0, 12))
@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_ring_places_are_the_spikes(n, position):
    assert pos.ring_places(n, position) == spike_row_places()(n, position, 0)


def production_derivation(p: int) -> dict:
    """ttnn/qsa.py:979-1047 (derive_qsa_position_inputs) as integer arithmetic on the UINT32 scalar."""

    context_length = p + 1
    complete = context_length >> 2
    selected = min(complete, 512)
    lo = selected << 2
    return {"kv_block_start": p & 0xFFFFFFE0, "kv_staging_row": p & 31, "ring_slot": p & 3, "block_index": p >> 2,
            "complete": complete, "selected_blocks": selected, "expanded_lo": lo, "expanded_hi": lo + (context_length & 3)}


def spike_derivation(p: int) -> dict:
    """persistent/qstep.py:283-285 and 324."""

    complete = (p + 1) // 4
    tail_rows = p + 1 - 4 * complete
    return {"complete": complete, "tail_rows": tail_rows, "completing": int(p % 4 == 3), "hub_tail_arg": complete if tail_rows else 0,
            "tile_rows": -(-complete // 32)}


@pytest.mark.parametrize("p", [0, 1, 2, 3, 4, 31, 32, 33, 127, 128, 2047, 2048, 2051, 8191, 65_535, 262_143])
def test_step_args_match_both_derivations(p):
    a = pos.step_args(p)
    for name, value in {**production_derivation(p), **spike_derivation(p)}.items():
        assert int(getattr(a, name)) == value, name
    assert (a.kv_bank, a.kv_offset) == (p % 8, (p // 8) * 1024)


def test_which_launch_values_a_residue_trace_cannot_bake():
    """The kernel-side list of SERVING.md section 5: a trace per residue class may keep these as runtime arguments only
    if they depend on P % 4 alone."""

    varying = pos.values_varying_within_residue(range(0, 4096))
    assert varying == {"position", "complete", "hub_tail_arg", "tile_rows", "kv_bank", "kv_offset", "rope_row", "rope_block_start_row"}
    fixed = set(pos.QSA_LAUNCH_VALUES) - varying
    assert fixed == {"tail_rows", "completing", "ring_slot"}


def test_conv_window_reads_the_last_three_tokens_oldest_first():
    ring = [None] * pos.CONV_KERNEL_SIZE
    history = []
    for p in range(40):
        a = pos.step_args(p)
        expected = ([None] * 3 + history)[-3:]
        assert [ring[s] for s in a.conv_older] == expected
        ring[a.conv_newest] = p
        history.append(p)


def test_layer_pattern():
    assert len(pos.QSA_LAYERS) == 12 and len(pos.GDN_LAYERS) == 36
    assert pos.QSA_LAYERS[0] == 3 and pos.QSA_LAYERS[-1] == 47
    assert pos.PLE_CHECKPOINT_LAYER not in pos.QSA_LAYERS


def test_rope_shift_rule():
    assert pos.step_args(9, rope_shift=8).rope_row == 1
    assert pos.step_args(9, rope_shift=8).rope_block_start_row == 0
    with pytest.raises(pos.PositionError):
        pos.step_args(9, rope_shift=9)  # S <= P & ~3


def test_tracker_takeover_rule_and_limits():
    t = pos.PositionTracker(64)
    t.reset(5)
    assert not t.can_take_over() and t.steps_to_block_boundary() == 3
    with pytest.raises(pos.PositionError):
        t.take_over()
    t.reset(8)
    assert t.take_over() == 8
    with pytest.raises(pos.PositionError):
        t.take_over()
    last = t.advance(3)
    assert last.position == 10 and t.position == 11
    t.check_device(11)
    with pytest.raises(pos.PositionError):
        t.check_device(12)
    with pytest.raises(pos.PositionError):
        t.advance(54)  # past 64
    t.hand_back()
    loose = pos.PositionTracker(64, block_boundary_takeover=False)
    loose.reset(5)
    assert loose.take_over() == 5


def test_tracker_refuses_allocations_the_launch_cannot_cover():
    with pytest.raises(pos.PositionError):
        pos.PositionTracker(-(-(pos.max_supported_position() + 2) // 32) * 32)  # a multiple of 32 past the limit
    with pytest.raises(pos.PositionError):
        pos.PositionTracker(100)  # not a multiple of 32
    pos.PositionTracker(262_144)
