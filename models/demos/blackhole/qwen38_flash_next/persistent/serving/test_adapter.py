# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""End-to-end CPU tests of the adapter (serving/adapter.py) on the simulated backend: whole requests through the
persistent path, with and without production's prefill and a hand back, against an all-production run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent.serving import _source
from models.demos.blackhole.qwen38_flash_next.persistent.serving import adapter as ad
from models.demos.blackhole.qwen38_flash_next.persistent.serving import lifecycle as lc
from models.demos.blackhole.qwen38_flash_next.persistent.serving import position as pos

A = 256


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.001
        return self.t


def reference(upto: int, **kw) -> ad.SimulatedBackend:
    """All-production run of positions 0 .. upto - 1."""

    b = ad.SimulatedBackend(A, **kw)
    for p in range(upto):
        b.production_step(pos.step_args(p), 0)
    return b


def assert_same_state(b: ad.SimulatedBackend, ref: ad.SimulatedBackend, upto: int):
    assert b.position == ref.position == upto
    for q in b.qsa_layers:
        np.testing.assert_array_equal(b.cache[q][:upto], ref.cache[q][:upto])
        complete = upto // 4
        np.testing.assert_allclose(b.keys[q][:complete], ref.keys[q][:complete], rtol=0, atol=1e-6)
    for g in b.gdn_layers:
        np.testing.assert_array_equal(np.stack(b.conv_inputs[g]), np.stack(ref.conv_inputs[g]))


def adapter(**config) -> tuple[ad.PersistentDecodeAdapter, ad.SimulatedBackend]:
    backend = ad.SimulatedBackend(A, hang_at=config.pop("hang_at", None))
    a = ad.PersistentDecodeAdapter(ad.AdapterConfig(A, **config), backend, clock=Clock())
    a.prepare()
    return a, backend


def test_teacher_forced_request_matches_production():
    a, b = adapter()
    prompt = list(range(37))
    a.begin(len(prompt))
    a.prefill(prompt[:-1])
    a.step(prompt[-1])
    for t in range(20):
        a.step(t)
    a.finish("length")  # 36 prefill steps, the prompt's last token, 20 generated
    assert_same_state(b, reference(57), 57)
    assert a.health()[0] == 200 and a.watchdog.completed == 57


def test_production_prefill_handover_hand_back_matches_production():
    a, b = adapter(prefill="production", block_boundary_takeover=False)
    prompt = list(range(43))  # prefill 42 positions: the handover lands mid-block (42 % 4 == 2) and mid-staging
    a.begin(len(prompt))
    a.prefill(prompt[:-1])
    assert a.handoffs[-1].direction == "to_persistent" and a.handoffs[-1].bytes_per_chip == 12 * 4096
    for t in range(29):  # 42 .. 70
        a.step(t)
    report = a.hand_back()  # at 71: 71 % 32 == 7 staging rows and 3 ring rows
    assert report.position == 71
    a.production_steps(list(range(9)))
    a.finish("length")
    assert_same_state(b, reference(80), 80)


def test_hand_back_without_the_staging_rebuild_corrupts_the_cache():
    a, b = adapter(prefill="production", block_boundary_takeover=False)
    a.begin(43)
    a.prefill(list(range(42)))
    for t in range(29):
        a.step(t)
    b.write_staging = lambda layer, staging: None  # skip the rebuild
    a.hand_back()
    a.production_steps(list(range(9)))
    ref = reference(80)
    q = b.qsa_layers[0]
    assert not np.array_equal(b.cache[q][64:71], ref.cache[q][64:71])


def test_ring_in_dram_needs_no_ring_handover():
    a, b = adapter(prefill="production", ring_in_dram=True)
    a.begin(43)
    b.write_hub_ring = b.read_hub_ring = None  # must not be called
    a.prefill(list(range(42)))
    assert a.handoffs[-1].bytes_per_chip == 0
    for t in range(29):
        a.step(t)
    assert a.hand_back().bytes_per_chip == 12 * 2 * 7 * 1024  # the staging rows alone
    a.production_steps(list(range(9)))
    a.finish("length")
    assert_same_state(b, reference(80), 80)


def test_block_rule_refuses_a_mid_block_handover_without_poisoning():
    a, b = adapter(prefill="production")
    a.begin(43)
    with pytest.raises(pos.PositionError):
        a.prefill(list(range(42)))
    assert a.life.phase is lc.Phase.FAILED and not a.life.decision.poison
    a.recover()
    assert a.life.accepting


def test_a_hang_fails_the_request_and_marks_the_server_unhealthy():
    a, b = adapter(hang_at=12)
    a.begin(30)
    with pytest.raises(ad.StepHang) as caught:
        a.prefill(list(range(29)))
    decision = caught.value.decision
    assert decision.exit_status == 1 and decision.board_reset == "supervisor" and decision.bounded_close_seconds
    status, body = a.health()
    assert status == 503 and "position 12" in body["reason"]
    with pytest.raises(lc.LifecycleError):
        a.recover()


def test_second_turn_with_production_prefill_converts_first():
    a, b = adapter(prefill="production", block_boundary_takeover=False)
    a.begin(9)
    a.prefill(list(range(8)))
    for t in range(14):  # 8 .. 21
        a.step(t)
    a.finish("stop")
    # the next prompt extends the 22 committed tokens; production prefills 22 .. 39, the persistent path decodes on
    a.begin(41, reused=22)
    a.prefill(list(range(18)))
    for t in range(10):
        a.step(t)
    a.finish("length")
    assert_same_state(b, reference(50), 50)


def test_reset_between_requests():
    a, b = adapter()
    a.begin(5)
    a.prefill(list(range(4)))
    a.step(0)
    a.finish("stop")
    a.begin(3)  # a different prompt: reset to 0
    assert b.position == 0 and a.tracker.position == 0
    a.prefill(list(range(2)))
    a.step(0)
    a.finish("stop")
    assert_same_state(b, reference(3), 3)


def test_chip_backend_is_all_stubs():
    chip = ad.ChipBackend()
    for name in ("install", "launch_step", "wait_step", "production_step", "device_position", "set_device_position",
                 "read_generic_ring", "write_generic_ring", "read_hub_ring", "write_hub_ring", "read_cache_rows", "write_staging",
                 "reset_state"):
        method = getattr(chip, name)
        assert method.__doc__ is None or method.__doc__.strip()
        with pytest.raises(ad.ChipRequired):
            method(*([None] * (method.__code__.co_argcount - 1)))
    with pytest.raises(ad.ChipRequired):
        ad.PersistentDecodeAdapter(ad.AdapterConfig(A), chip).prepare()


def test_the_package_does_not_import_ttnn():
    here = Path(__file__).resolve().parent
    for path in here.glob("*.py"):
        if not path.name.startswith("test_"):
            assert "ttnn" not in _source.top_level_imports(path), path.name
    code = ("import sys; import models.demos.blackhole.qwen38_flash_next.persistent.serving as s; "
            "print('ttnn' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False"
