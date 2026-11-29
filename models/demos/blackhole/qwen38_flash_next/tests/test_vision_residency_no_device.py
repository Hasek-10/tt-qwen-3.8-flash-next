# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The vision tower's residency rules without a device: the two ladders and the pad-up rule, the refusal above the
stock maximum, the padding's work bound, the DRAM admission against the measured line readings (the tower fits beside
the 32k chain; a synthetic lanes/128k reading decides on the numbers), the prewarm plan and its READY cost model
against the measured buckets, the ladder comparison's rule, the residency object's warm hook on a fake mesh (admit
before load; a shortfall leaves the process text-only with the reason every image refusal carries; a fit loads then
prewarms every bucket ascending; release), the builder's ``enable_vision`` wiring, and the source pins: the tower
always builds its attention windows (one program set per row count) and the served entry passes the bucket's rows."""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import vision_residency as residency
from models.demos.blackhole.qwen38_flash_next.ttnn.vision_layout import padded_rows

ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = ROOT / "ttnn" / "vision.py"
BUILDER_SOURCE = ROOT / "ttnn" / "builder.py"

# The line, beside the 32k chunked chain, 2026-09-29 (stage-1 note): the warm hook's reading before the tower.
LINE_32K_BEFORE_TOWER = {
    "free_bytes_per_bank": 1_733_694_464,
    "largest_contiguous_bytes_free_per_bank": 1_733_608_960,
    "num_banks": 8,
}
LINE_32K_MEASURED_TOWER_BYTES_PER_BANK = 125_231_104
LINE_32K_MEASURED_PEAK_65536_PER_BANK = 141_557_760
# The lanes B=4 / 128k server's headroom of record (WAVE-F): 305 MB per bank after its captures.
LANES_128K_AFTER_CAPTURES = {
    "free_bytes_per_bank": 305_000_000,
    "largest_contiguous_bytes_free_per_bank": 290_000_000,
    "num_banks": 8,
}


def test_both_ladders_are_powers_of_two_to_the_stock_maximum_and_the_eight_is_the_ladder_of_record() -> None:
    eight, four = residency.EIGHT_BUCKET_LADDER, residency.FOUR_BUCKET_LADDER
    assert eight == (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536) and four == (1024, 4096, 16384, 65536)
    for ladder in (eight, four):
        assert all(b & (b - 1) == 0 and b % 32 == 0 for b in ladder)
        assert ladder[-1] == residency.STOCK_MAXIMUM_PATCHES == 4096 * 4096 // 16 // 16
    assert set(four) < set(eight)
    assert (
        residency.VISION_ROW_BUCKETS == eight
    )  # the measured READY costs picked eight (43.7 vs 33.5 s, under 30 s apart)


@pytest.mark.parametrize(
    "patches, eight_rows, four_rows",
    [
        (1, 512, 1024),
        (256, 512, 1024),
        (396, 512, 1024),
        (512, 512, 1024),
        (513, 1024, 1024),
        (960, 1024, 1024),
        (1024, 1024, 1024),
        (1025, 2048, 4096),
        (4096, 4096, 4096),
        (4097, 8192, 16384),
        (16384, 16384, 16384),
        (16385, 32768, 65536),
        (65535, 65536, 65536),
        (65536, 65536, 65536),
    ],
)
def test_pad_up_rule_takes_the_smallest_bucket_that_holds_the_image(patches, eight_rows, four_rows) -> None:
    assert residency.bucket_rows(patches, residency.EIGHT_BUCKET_LADDER) == eight_rows
    assert residency.bucket_rows(patches, residency.FOUR_BUCKET_LADDER) == four_rows
    assert residency.bucket_rows(patches) == eight_rows  # the ladder of record
    assert min(eight_rows, four_rows) >= padded_rows(patches)  # never below the tile padding the tower needs anyway


def test_images_above_the_largest_bucket_are_refused_with_the_reason() -> None:
    for ladder in (residency.EIGHT_BUCKET_LADDER, residency.FOUR_BUCKET_LADDER):
        with pytest.raises(ValueError, match="stock maximum"):
            residency.bucket_rows(65537, ladder)
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError):
            residency.bucket_rows(bad)


def test_padding_costs_at_most_twice_the_rows_on_eight_buckets_and_four_times_on_four() -> None:
    # From the processor's minimum image (65,536 px = 256 patches) up: the eight-bucket ladder pads at most 2x the rows,
    # the four-bucket ladder at most 4x; the padded patches are windowed out of attention, so the attention work grows
    # by the pad window's square only (at most 2x / 10x of the image's own).  Below the smallest bucket (an
    # under-minimum image the processor would upscale) the floor is a fixed cost, pinned separately.
    worst = {}
    for name, ladder in (("eight", residency.EIGHT_BUCKET_LADDER), ("four", residency.FOUR_BUCKET_LADDER)):
        linear = attention = 0.0
        for patches in list(range(256, 4096, 4)) + [65533, 65536, 32769, 16385, 8193, 4097, 1025]:
            cost = residency.padding_cost(patches, ladder)
            assert cost["rows"] == residency.bucket_rows(patches, ladder) and cost["pad_rows"] == cost["rows"] - patches
            linear, attention = max(linear, cost["linear_work_factor"]), max(attention, cost["attention_work_factor"])
        worst[name] = (linear, attention)
    assert worst["eight"][0] <= 2.0 and worst["eight"][1] <= 2.0
    assert worst["four"][0] <= 4.0 and worst["four"][1] <= 10.0
    assert (
        residency.padding_cost(1024)["linear_work_factor"]
        == 1.0
        == residency.padding_cost(1024)["attention_work_factor"]
    )
    assert residency.padding_cost(4, residency.EIGHT_BUCKET_LADDER)["rows"] == 512
    assert residency.padding_cost(4)["rows"] == 512 and residency.padding_cost(4)["linear_work_factor"] == 128.0


def test_admission_fits_the_line_reading_and_its_terms_cover_the_measurements() -> None:
    admission = residency.vision_capacity_admission(
        dies=4, live=LINE_32K_BEFORE_TOWER, reserved_bytes_per_bank=12_000_000
    )
    assert admission["fits"] and admission["decided_by"]["shortfalls"] == []
    # the modeled weights term is within 0.3 % of the measured residency on the line
    weights = admission["resident_weights_bytes_per_bank"]
    assert abs(weights - LINE_32K_MEASURED_TOWER_BYTES_PER_BANK) / LINE_32K_MEASURED_TOWER_BYTES_PER_BANK < 0.003
    # the peak term (18 KiB per row, 65,536 rows) covers the measured 65,536-row peak beside the chain
    assert admission["peak_activation_bytes_per_bank_largest_bucket"] >= LINE_32K_MEASURED_PEAK_65536_PER_BANK
    assert admission["required_free_bytes_per_bank"] == weights + -(
        -admission["peak_activation_bytes_per_bank_largest_bucket"] * 110 // 100
    )
    # the largest single buffer is the largest bucket's fused qkv activation, over the banks
    assert admission["required_largest_contiguous_bytes_per_bank"] == -(-65536 * 3 * 16 * 96 * 2 // 8)
    assert (
        admission["headroom_bytes_per_bank"]
        == LINE_32K_BEFORE_TOWER["free_bytes_per_bank"] - 12_000_000 - admission["required_free_bytes_per_bank"]
    )
    assert set(admission) >= {
        "required_free_bytes_per_bank",
        "required_largest_contiguous_bytes_per_bank",
        "headroom_bytes_per_bank",
        "decided_by",
        "fits",
        "buckets",
    }


def test_admission_decides_the_lanes_128k_form_on_the_numbers() -> None:
    admission = residency.vision_capacity_admission(dies=4, live=LANES_128K_AFTER_CAPTURES)
    # 125 MB of weights + 151 MB of peak x 1.1 = 291 MB against 305 MB free: the largest bucket fits with ~14 MB spare
    assert admission["fits"], admission["decided_by"]
    assert 0 < admission["headroom_bytes_per_bank"] < 30_000_000
    smaller = residency.vision_capacity_admission(
        dies=4, live=LANES_128K_AFTER_CAPTURES, buckets=residency.VISION_ROW_BUCKETS[:-1]
    )
    assert smaller["headroom_bytes_per_bank"] > admission["headroom_bytes_per_bank"]
    tight = dict(
        LANES_128K_AFTER_CAPTURES, free_bytes_per_bank=280_000_000, largest_contiguous_bytes_free_per_bank=280_000_000
    )
    refused = residency.vision_capacity_admission(dies=4, live=tight)
    assert not refused["fits"] and refused["decided_by"]["shortfalls"] == ["free_bytes_below_estimate"]
    fragmented = dict(LINE_32K_BEFORE_TOWER, largest_contiguous_bytes_free_per_bank=50_000_000)
    assert residency.vision_capacity_admission(dies=4, live=fragmented)["decided_by"]["shortfalls"] == [
        "largest_contiguous_below_largest_buffer"
    ]


def test_admission_refuses_inconsistent_inputs() -> None:
    with pytest.raises(ValueError, match="banks"):
        residency.vision_capacity_admission(dies=4, live=dict(LINE_32K_BEFORE_TOWER, num_banks=12))
    with pytest.raises(ValueError, match="inconsistent"):
        residency.vision_capacity_admission(
            dies=4, live=dict(LINE_32K_BEFORE_TOWER, largest_contiguous_bytes_free_per_bank=10**12)
        )
    with pytest.raises(ValueError):
        residency.vision_capacity_admission(dies=0, live=LINE_32K_BEFORE_TOWER)
    with pytest.raises(ValueError):
        residency.vision_capacity_admission(dies=4, live=LINE_32K_BEFORE_TOWER, reserved_bytes_per_bank=-1)


def test_prewarm_plan_names_every_bucket_once_ascending_with_a_ready_cost_near_the_measured_ones() -> None:
    eight = residency.prewarm_plan(residency.EIGHT_BUCKET_LADDER)
    four = residency.prewarm_plan(residency.FOUR_BUCKET_LADDER)
    assert [row["rows"] for row in eight["buckets"]] == list(residency.EIGHT_BUCKET_LADDER) and eight["count"] == 8
    assert [row["rows"] for row in four["buckets"]] == list(residency.FOUR_BUCKET_LADDER) and four["count"] == 4
    for row in eight["buckets"]:
        measured = residency.PREWARM_SECONDS_MEASURED.get(row["rows"])
        if measured is not None:
            assert row["ready_seconds_measured"] == measured
            assert abs(row["ready_seconds_modeled"] - measured) / measured < 0.35  # the model is within the load band
    # MODELED: about two minutes for the eight buckets, about one for the four (the compiles dominate)
    assert 100 < eight["ready_seconds_modeled_total"] < 180 and 50 < four["ready_seconds_modeled_total"] < 100
    comparison = residency.ladder_comparison()  # the measured steady-state totals of record
    assert comparison["measured"] and comparison["pick"] == "eight"
    assert comparison["ready_seconds_difference"] == pytest.approx(43.65 - 33.47)
    assert comparison["eight"]["ready_seconds"] == residency.PREWARM_READY_SECONDS_MEASURED["eight"] == 43.65
    assert comparison["four"]["ready_seconds"] == residency.PREWARM_READY_SECONDS_MEASURED["four"] == 33.47
    assert comparison["eight"]["ready_seconds_cold_modeled"] == eight["ready_seconds_modeled_total"]
    assert residency.PREWARM_READY_SECONDS_COLD_MEASURED["eight"] > comparison["eight"]["ready_seconds"]
    # the steady state per bucket is dominated by the 65,536-row bucket (its two forwards): the rest cost under 14 s
    steady = residency.PREWARM_SECONDS_STEADY_MEASURED
    assert set(steady) == set(residency.EIGHT_BUCKET_LADDER) and steady[65536] > sum(
        v for k, v in steady.items() if k != 65536
    )
    assert (
        residency.ladder_comparison(100.0, 80.0)["pick"] == "eight"
    )  # a measured difference under the rule picks eight
    assert residency.ladder_comparison(120.0, 80.0)["pick"] == "four"
    # the warm forward law reproduces the measured warm device times within 25 %
    for rows_, measured in ((1024, 0.028), (4096, 0.122), (16384, 0.92), (65536, 12.4)):
        assert abs(residency.warm_forward_seconds_modeled(rows_) - measured) / measured < 0.25


class _FakeTower:
    """Stands in for ttnn.vision.VisionTower inside the residency's warm hook."""

    instances: list["_FakeTower"] = []

    def __init__(self, mesh_device, state_dict, config, *, weight_cache_dir=None):
        self.weight_cache_dir = weight_cache_dir
        self.loaded = False
        self.freed = False
        self.prewarmed: list[int] = []
        self.prewarmed_blocks: list[int | None] = []
        self.images: list[tuple[int, int]] = []
        _FakeTower.instances.append(self)

    def load(self):
        self.loaded = True
        return 1

    def free(self):
        self.freed = True

    def prewarm_rows(self, rows, *, blocks=None):
        assert self.loaded
        self.prewarmed.append(rows)
        self.prewarmed_blocks.append(blocks)
        return {"total_s": 0.0}

    def run_image(self, pixel_patches, grid_thw, *, rows, **kwargs):
        self.images.append((int(pixel_patches.shape[0]), rows))
        return SimpleNamespace(rows=rows)

    def resident_bytes_per_bank(self):
        return 124_939_776


def _residency(monkeypatch, live, **kwargs):
    import models.demos.blackhole.qwen38_flash_next.ttnn.vision as vision_module

    monkeypatch.setattr(vision_module, "VisionTower", _FakeTower)
    _FakeTower.instances.clear()
    if "prewarm_mode" not in kwargs:
        monkeypatch.delenv(residency.VISION_PREWARM_VARIABLE, raising=False)
    mesh = SimpleNamespace(shape=(1, 4))
    return residency.Qwen38VisionResidency(mesh_device=mesh, state_dict={}, dram_view=lambda: dict(live), **kwargs)


def test_warm_hook_admits_then_loads_then_prewarms_every_bucket_ascending(monkeypatch) -> None:
    pytest.importorskip("ttnn")
    r = _residency(monkeypatch, LINE_32K_BEFORE_TOWER, reserved_bytes_per_bank=12_000_000)
    assert not r.tower_resident and r.dies == 4
    r.vision_warm_hook(chain=None)
    tower = _FakeTower.instances[-1]
    assert r.tower_resident and tower.loaded and tower.prewarmed == list(residency.VISION_ROW_BUCKETS)
    assert r.admission["fits"] and r.load_seconds is not None
    assert len(r.prewarm_records) == len(residency.VISION_ROW_BUCKETS)
    summary = r.vision_summary()
    assert summary["resident"] and summary["shortfall"] is None and summary["shortfall_bytes_per_bank"] is None
    assert summary["largest_bucket_rows"] == 65536 and summary["resident_bytes_per_bank"] == 124_939_776
    assert [row["rows"] for row in summary["prewarm"]] == list(residency.VISION_ROW_BUCKETS)
    assert summary["ladders"]["pick"] in ("four", "eight")
    # the served entry runs an image in its bucket; the refusal reason is None while it would run
    assert r.refusal_reason(960) is None
    r.run_image_in_bucket(SimpleNamespace(shape=(960, 1536)), None)
    assert tower.images == [(960, 1024)]
    assert "stock maximum" in r.refusal_reason(65537)
    with pytest.raises(residency.Qwen38VisionResidencyError, match="stock maximum"):
        r.run_image_in_bucket(SimpleNamespace(shape=(65537, 1536)), None)
    r.release_vision()
    assert tower.freed and not r.tower_resident and r.vision_summary()["resident_bytes_per_bank"] is None


def test_warm_hook_leaves_the_process_text_only_on_a_shortfall_with_the_reason(monkeypatch) -> None:
    pytest.importorskip("ttnn")
    tight = dict(
        LANES_128K_AFTER_CAPTURES, free_bytes_per_bank=200_000_000, largest_contiguous_bytes_free_per_bank=200_000_000
    )
    r = _residency(monkeypatch, tight)
    r.vision_warm_hook(chain=None)  # no raise: the server starts text-only
    assert not r.tower_resident and _FakeTower.instances == [] and not r.admission["fits"]
    summary = r.vision_summary()
    assert summary["resident"] is False and summary["shortfall_bytes_per_bank"] > 0
    assert "not resident" in summary["shortfall"] and "B per bank short" in summary["shortfall"]
    assert summary["shortfall_bytes_per_bank"] == r.admission["required_free_bytes_per_bank"] - 200_000_000
    # every image request is refused with that reason (the server's HTTP 400 text)
    assert r.refusal_reason(64) == summary["shortfall"]
    with pytest.raises(residency.Qwen38VisionResidencyError, match="B per bank short"):
        r.run_image_in_bucket(SimpleNamespace(shape=(64, 1536)), None)
    fragmented = dict(LINE_32K_BEFORE_TOWER, largest_contiguous_bytes_free_per_bank=50_000_000)
    r2 = _residency(monkeypatch, fragmented)
    r2.vision_warm_hook(chain=None)
    assert not r2.tower_resident and "largest contiguous block" in r2.vision_summary()["shortfall"]
    assert residency.shortfall_reason({"fits": True}) is None


def test_prewarm_mode_reads_the_variable_and_refuses_unknown_values() -> None:
    variable = residency.VISION_PREWARM_VARIABLE
    assert variable == "QWEN38_VISION_PREWARM" and residency.VISION_PREWARM_DEFAULT_MODE == "block"
    assert residency.vision_prewarm_mode({}) == "block"
    assert residency.vision_prewarm_mode({variable: ""}) == "block"
    assert residency.vision_prewarm_mode({variable: "block"}) == "block"
    assert residency.vision_prewarm_mode({variable: "full"}) == "full"
    for bad in ("Full", "fast", "1", " block"):
        with pytest.raises(ValueError, match=variable):
            residency.vision_prewarm_mode({variable: bad})
    assert residency.prewarm_blocks("block", 27) == 1 and residency.prewarm_blocks("full", 27) == 27
    with pytest.raises(ValueError, match="prewarm mode"):
        residency.prewarm_blocks("fast", 27)


def test_warm_hook_prewarms_one_block_by_default_and_the_whole_tower_under_full(monkeypatch) -> None:
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.vision_reference import VisionTowerConfig

    depth = VisionTowerConfig().depth
    buckets = list(residency.VISION_ROW_BUCKETS)
    r = _residency(monkeypatch, LINE_32K_BEFORE_TOWER)
    assert r.prewarm_mode == "block" and r.prewarm_blocks == 1
    r.vision_warm_hook(chain=None)
    tower = _FakeTower.instances[-1]
    assert tower.prewarmed == buckets and tower.prewarmed_blocks == [1] * len(buckets)
    assert [row["blocks"] for row in r.prewarm_records] == [1] * len(buckets)
    summary = r.vision_summary()
    assert summary["prewarm_mode"] == "block" and summary["prewarm_blocks"] == 1
    # the variable decides at construction; "full" is the A/B reference of every block
    monkeypatch.setenv(residency.VISION_PREWARM_VARIABLE, "full")
    full = residency.Qwen38VisionResidency(
        mesh_device=SimpleNamespace(shape=(1, 4)), state_dict={}, dram_view=lambda: dict(LINE_32K_BEFORE_TOWER)
    )
    full.vision_warm_hook(chain=None)
    assert full.prewarm_mode == "full" and _FakeTower.instances[-1].prewarmed_blocks == [depth] * len(buckets)
    assert full.vision_summary()["prewarm_blocks"] == depth
    # an unknown value refuses the residency before any device act
    monkeypatch.setenv(residency.VISION_PREWARM_VARIABLE, "fast")
    count = len(_FakeTower.instances)
    with pytest.raises(ValueError, match="QWEN38_VISION_PREWARM"):
        residency.Qwen38VisionResidency(
            mesh_device=SimpleNamespace(shape=(1, 4)), state_dict={}, dram_view=lambda: dict(LINE_32K_BEFORE_TOWER)
        )
    assert len(_FakeTower.instances) == count
    # an explicit mode wins over the variable
    explicit = _residency(monkeypatch, LINE_32K_BEFORE_TOWER, prewarm_mode="full")
    assert explicit.prewarm_blocks == depth
    # a served image is never cut short
    with pytest.raises(ValueError, match="whole tower"):
        r.run_image_in_bucket(SimpleNamespace(shape=(960, 1536)), None, blocks=1)


def test_prewarm_records_the_program_cache_entries_before_and_after_each_bucket(monkeypatch) -> None:
    pytest.importorskip("ttnn")
    import models.demos.blackhole.qwen38_flash_next.ttnn.vision as vision_module

    entries = {"count": 1000}

    class _CountingTower(_FakeTower):
        def prewarm_rows(self, rows, *, blocks=None):
            entries["count"] += rows // 512  # a stand-in for the programs a bucket adds
            return super().prewarm_rows(rows, blocks=blocks)

    monkeypatch.setattr(vision_module, "VisionTower", _CountingTower)
    monkeypatch.delenv(residency.VISION_PREWARM_VARIABLE, raising=False)
    mesh = SimpleNamespace(shape=(1, 4), num_program_cache_entries=lambda: entries["count"])
    r = residency.Qwen38VisionResidency(mesh_device=mesh, state_dict={}, dram_view=lambda: dict(LINE_32K_BEFORE_TOWER))
    r.vision_warm_hook(chain=None)
    expected = [1000]
    for rows in residency.VISION_ROW_BUCKETS:
        expected.append(expected[-1] + rows // 512)
    assert r.vision_summary()["prewarm_program_cache_entries"] == expected
    assert [row["program_cache_entries"] for row in r.prewarm_records] == expected[1:]
    # a mesh without the count records None (the fakes above)
    plain = _residency(monkeypatch, LINE_32K_BEFORE_TOWER)
    plain.vision_warm_hook(chain=None)
    assert plain.vision_summary()["prewarm_program_cache_entries"] is None
    assert {row["program_cache_entries"] for row in plain.prewarm_records} == {None}


def _vision_module(monkeypatch):
    pytest.importorskip("ttnn")
    import models.demos.blackhole.qwen38_flash_next.ttnn.vision as vision_module

    released: list[object] = []
    monkeypatch.setattr(vision_module.ttnn, "deallocate", released.append)
    monkeypatch.setattr(vision_module.ttnn, "synchronize_device", lambda mesh: None)
    return vision_module, released


def test_tower_prewarm_runs_both_window_forms_through_the_requested_blocks(monkeypatch) -> None:
    vision_module, released = _vision_module(monkeypatch)
    from models.demos.blackhole.qwen38_flash_next.vision_reference import VisionTowerConfig

    calls: list[tuple[int, list[int], int, int | None]] = []

    def run_image(pixel_patches, grid_thw, *, rows, blocks=None):
        calls.append((int(pixel_patches.shape[0]), grid_thw.tolist()[0], rows, blocks))
        return SimpleNamespace(features=f"features{len(calls)}", timing={"total_s": 1.5, "device_s": 1.0})

    monkeypatch.setenv(vision_module.VISION_PREWARM_INPUTS_VARIABLE, "host")
    fake = SimpleNamespace(
        config=VisionTowerConfig(),
        run_image=run_image,
        prewarm_inputs_report=vision_module.empty_prewarm_inputs_report(),
    )
    timing = vision_module.VisionTower.prewarm_rows(fake, 1024, blocks=1)
    assert calls == [(1024, [1, 2, 512], 1024, 1), (1020, [1, 2, 510], 1024, 1)]
    assert released == ["features1", "features2"] and timing == {"total_s": 3.0, "device_s": 2.0}
    calls.clear()
    vision_module.VisionTower.prewarm_rows(fake, 512)
    assert [call[3] for call in calls] == [None, None]  # the default is the whole tower (run_image's own default)
    with pytest.raises(ValueError, match="multiple of 64"):
        vision_module.VisionTower.prewarm_rows(fake, 1000, blocks=1)


def test_tower_prewarm_uploads_the_first_form_and_runs_the_second_on_vouched_zeros(monkeypatch, expect_error) -> None:
    vision_module, released = _vision_module(monkeypatch)
    from models.demos.blackhole.qwen38_flash_next.vision_reference import VisionTowerConfig

    monkeypatch.delenv(vision_module.VISION_PREWARM_INPUTS_VARIABLE, raising=False)
    calls: list[tuple] = []
    vouched = {"zeros": "device-zeros"}

    def prewarm_forward(patches, grid_thw, *, rows, blocks, device_zeros=None):
        calls.append((patches, grid_thw.tolist()[0], rows, blocks, device_zeros))
        following = vouched["zeros"] if device_zeros is None and patches == rows else None
        return SimpleNamespace(features=f"features{len(calls)}", timing={"total_s": 1.0}), following

    def run_image(*args, **kwargs):
        raise AssertionError("the device mode does not prepare host images")

    fake = SimpleNamespace(
        config=VisionTowerConfig(),
        run_image=run_image,
        _prewarm_forward=prewarm_forward,
        prewarm_inputs_report=vision_module.empty_prewarm_inputs_report(),
    )
    assert vision_module.VisionTower.prewarm_rows(fake, 1024, blocks=1) == {"total_s": 2.0}
    assert calls == [(1024, [1, 2, 512], 1024, 1, None), (1020, [1, 2, 510], 1024, 1, "device-zeros")]
    assert released == ["features1", "features2"]
    report = fake.prewarm_inputs_report
    assert report["mode"] == "device" and report["zero_upload_forms"] == 1 and report["device_zero_forms"] == 1

    # Zeros the uploads do not vouch for: the second form uploads as well.
    calls.clear()
    vouched["zeros"] = None
    vision_module.VisionTower.prewarm_rows(fake, 512, blocks=1)
    assert [call[4] for call in calls] == [None, None] and report["zero_upload_forms"] == 3

    # "host": every form is prepared and uploaded as a served image.
    monkeypatch.setenv(vision_module.VISION_PREWARM_INPUTS_VARIABLE, "host")
    hosted: list[int] = []
    fake.run_image = lambda pixels, grid_thw, *, rows, blocks=None: (
        hosted.append(int(pixels.shape[0])) or SimpleNamespace(features="host", timing={})
    )
    vision_module.VisionTower.prewarm_rows(fake, 512, blocks=1)
    assert hosted == [512, 508] and report["prepared_forms"] == 2 and report["mode"] == "host"

    monkeypatch.setenv(vision_module.VISION_PREWARM_INPUTS_VARIABLE, "zeros")
    with expect_error(ValueError, "QWEN38_VISION_PREWARM_INPUTS"):
        vision_module.VisionTower.prewarm_rows(fake, 512, blocks=1)


class _SpecTensor:
    def __init__(self, name, *, spec="bf16 tile dram", storage="DEVICE", topology="replicated 1x4") -> None:
        self.name, self.spec, self._storage, self._topology = name, spec, storage, topology

    def storage_type(self):
        return self._storage

    def tensor_topology(self):
        return self._topology


_ZERO_KEYS = ("pixels", "position_embedding", "cos", "sin")


def _zeros_fake(vision_module, overrides=None):
    def zero_inputs(rows):
        return {key: _SpecTensor(f"zero-{key}", **(overrides or {}).get(key, {})) for key in _ZERO_KEYS}

    return SimpleNamespace(
        _prewarm_zero_inputs=zero_inputs, prewarm_inputs_report=vision_module.empty_prewarm_inputs_report()
    )


def test_vouched_device_zeros_are_kept_when_they_match_the_uploads(monkeypatch) -> None:
    vision_module, released = _vision_module(monkeypatch)
    fake = _zeros_fake(vision_module)
    uploaded = {key: _SpecTensor(f"upload-{key}") for key in _ZERO_KEYS}
    zeros = vision_module.VisionTower._vouched_device_zeros(fake, 512, uploaded)
    assert sorted(zeros) == sorted(_ZERO_KEYS) and released == []
    assert fake.prewarm_inputs_report["mismatches"] == []


@pytest.mark.parametrize(
    "override, field",
    (
        ({"cos": {"spec": "fp32 tile dram"}}, "cos spec"),
        ({"pixels": {"storage": "HOST"}}, "pixels storage type"),
        ({"sin": {"topology": "sharded"}}, "sin topology"),
    ),
)
def test_device_zeros_that_differ_from_the_uploads_are_released_and_recorded(monkeypatch, override, field) -> None:
    vision_module, released = _vision_module(monkeypatch)
    fake = _zeros_fake(vision_module, override)
    uploaded = {key: _SpecTensor(f"upload-{key}") for key in _ZERO_KEYS}
    assert vision_module.VisionTower._vouched_device_zeros(fake, 2048, uploaded) is None
    assert sorted(tensor.name for tensor in released) == sorted(f"zero-{key}" for key in _ZERO_KEYS)
    (mismatch,) = fake.prewarm_inputs_report["mismatches"]
    assert mismatch["rows"] == 2048 and mismatch["input"] == field


def test_prewarm_zero_uploads_are_the_served_uploads_of_prepare(monkeypatch) -> None:
    """The first form uploads, through the served ``_upload_activation``, host tensors of exactly the shapes, dtypes
    and layouts ``prepare`` gives a served image of the same grid and bucket, and the windows ``prepare`` computes:
    the served upload programs (``from_torch``'s device tilize) compile for every bucket."""

    vision_module, _ = _vision_module(monkeypatch)
    import torch

    from models.demos.blackhole.qwen38_flash_next.vision_reference import VisionTowerConfig, vision_tensor_shapes

    config = VisionTowerConfig()
    uploads: list[torch.Tensor] = []
    seen: dict[str, object] = {}
    fake = SimpleNamespace(config=config, position_table=torch.zeros(vision_tensor_shapes(config)["pos_embed.weight"]))
    fake._image_input_widths = lambda: vision_module.VisionTower._image_input_widths(fake)
    fake._depth = lambda blocks: vision_module.VisionTower._depth(fake, blocks)

    def upload_activation(host):
        uploads.append(host)
        return f"upload{len(uploads)}"

    def upload_windows(windows):
        seen["windows"] = windows
        return "windows"

    def vouched_device_zeros(rows, inputs):
        seen["vouched"] = (rows, dict(inputs))
        return "zeros"

    def run_device(inputs, sizes, **kwargs):
        seen["run"] = (dict(inputs), sizes)
        return "output"

    fake._upload_activation = upload_activation
    fake._upload_windows = upload_windows
    fake._vouched_device_zeros = vouched_device_zeros
    fake._run_device = run_device

    rows = 1024
    for patches in (rows, rows - 4):
        uploads.clear(), seen.clear()
        grid_thw = torch.tensor([[1, 2, patches // 2]], dtype=torch.long)
        output, following = vision_module.VisionTower._prewarm_forward(fake, patches, grid_thw, rows=rows, blocks=1)
        served = vision_module.VisionTower.prepare(fake, torch.zeros(patches, config.patch_dim), grid_thw, rows)
        assert [(tuple(t.shape), t.dtype, t.is_contiguous()) for t in uploads] == [
            (tuple(getattr(served, key).shape), getattr(served, key).dtype, getattr(served, key).is_contiguous())
            for key in _ZERO_KEYS
        ]
        assert torch.equal(seen["windows"], served.windows)
        assert seen["run"][1] == (served.tokens, served.patches, served.rows)
        assert ("vouched" in seen) == (patches == rows) and following == ("zeros" if patches == rows else None)

    # With device zeros the form uploads only its windows.
    uploads.clear(), seen.clear()
    zeros = {key: f"zero-{key}" for key in _ZERO_KEYS}
    grid_thw = torch.tensor([[1, 2, 510]], dtype=torch.long)
    _, following = vision_module.VisionTower._prewarm_forward(
        fake, 1020, grid_thw, rows=rows, blocks=1, device_zeros=zeros
    )
    assert uploads == [] and following is None
    assert seen["run"][0] == {**zeros, "windows": "windows"}


def test_served_upload_sends_prepare_outputs_through_upload_activation() -> None:
    pytest.importorskip("ttnn")
    import models.demos.blackhole.qwen38_flash_next.ttnn.vision as vision_module

    source = inspect.getsource(vision_module.VisionTower._upload_inputs)
    for key in _ZERO_KEYS:
        assert f'"{key}": self._upload_activation(inputs.{key})' in source


def test_prewarm_attention_windows_are_the_served_images() -> None:
    pytest.importorskip("ttnn")
    import torch

    import models.demos.blackhole.qwen38_flash_next.ttnn.vision as vision_module
    from models.demos.blackhole.qwen38_flash_next.vision_reference import attention_segments

    for patches, expected in ((1024, [0, 1024]), (1020, [0, 1020, 1024])):
        grid_thw = torch.tensor([[1, 2, patches // 2]], dtype=torch.long)
        windows = vision_module.attention_windows(attention_segments(grid_thw), patches, 1024)
        assert windows.dtype == torch.int32 and windows.tolist() == expected


def test_run_image_runs_the_requested_blocks_then_the_merger(monkeypatch) -> None:
    vision_module, _ = _vision_module(monkeypatch)
    from models.demos.blackhole.qwen38_flash_next.vision_reference import VisionTowerConfig

    config = VisionTowerConfig()
    seen: dict[str, list] = {"blocks": [], "merged": []}

    def tower_block(index, hidden, cos, sin, windows, probe=None):
        seen["blocks"].append((index, hidden))
        return f"h{index + 1}"

    def merge_patches(hidden, probe=None):
        seen["merged"].append(hidden)
        return "features"

    fake = SimpleNamespace(
        config=config,
        mesh_device=None,
        prepare=lambda patches, grid, rows: SimpleNamespace(tokens=rows // 4, patches=rows, rows=rows),
        _upload_inputs=lambda inputs: {
            "pixels": "p",
            "position_embedding": "e",
            "cos": "c",
            "sin": "s",
            "windows": "w",
        },
        embed_patches=lambda pixels, position: "h0",
        tower_block=tower_block,
        merge_patches=merge_patches,
    )
    # run_image's device stages (shared with the prewarm's device-zero forms) on the fake.
    fake._depth = lambda blocks: vision_module.VisionTower._depth(fake, blocks)
    fake._run_device = lambda *args, **kwargs: vision_module.VisionTower._run_device(fake, *args, **kwargs)
    run = vision_module.VisionTower.run_image
    output = run(fake, None, None, rows=1024, blocks=1)
    assert seen["blocks"] == [(0, "h0")] and seen["merged"] == ["h1"] and output.features == "features"
    seen["blocks"].clear(), seen["merged"].clear()
    run(fake, None, None, rows=1024)  # the served form: every block, in order, each on the previous output
    assert [index for index, _ in seen["blocks"]] == list(range(config.depth))
    assert seen["blocks"][1] == (1, "h1") and seen["merged"] == [f"h{config.depth}"]
    for bad in (0, config.depth + 1, True, 1.0):
        with pytest.raises(ValueError, match="blocks must be"):
            run(fake, None, None, rows=1024, blocks=bad)


def test_source_pins_only_the_prewarm_cuts_the_tower_short() -> None:
    hook = inspect.getsource(residency.Qwen38VisionResidency.vision_prewarm)
    assert "prewarm_rows(rows, blocks=self.prewarm_blocks)" in hook
    served = inspect.getsource(residency.Qwen38VisionResidency.run_image_in_bucket)
    assert 'if "blocks" in kwargs:' in served and "blocks=" not in served
    server = (ROOT / "tools" / "qwen38_chat_server.py").read_text(encoding="utf-8")
    assert "blocks=" not in "".join(line for line in server.splitlines() if "run_image" in line)


def test_compose_warm_hooks_runs_in_order_and_is_none_without_hooks() -> None:
    order: list[str] = []
    hook = residency.compose_warm_hooks(
        None, lambda chain: order.append("lanes"), None, lambda chain: order.append("vision")
    )
    hook("chain")
    assert order == ["lanes", "vision"]
    assert residency.compose_warm_hooks(None, None) is None


def test_source_pins_the_tower_always_windows_and_the_served_entry_passes_the_bucket() -> None:
    source = VISION_SOURCE.read_text(encoding="utf-8")
    prepare = ast.unparse(
        next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "prepare")
    )
    assert "windows = attention_windows(segments, patches, rows)" in prepare and "windows = None" not in prepare
    windows = ast.unparse(
        next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "attention_windows")
    )
    assert "return torch.tensor(boundaries, dtype=torch.int32)" in windows and "if rows != patches" in windows
    assert "if rows < patches or rows % TILE" in prepare
    residency_source = inspect.getsource(residency.Qwen38VisionResidency.run_image_in_bucket)
    assert "rows = self.rows_for(" in residency_source and "rows=rows" in residency_source
    hook = inspect.getsource(residency.Qwen38VisionResidency.vision_warm_hook)
    assert (
        hook.index("self.vision_admission()")
        < hook.index("VisionTower(")
        < hook.index(".load()")
        < hook.index("self.vision_prewarm()")
    )
    assert "raise" not in hook  # a shortfall never refuses the start
    prewarm = ast.unparse(
        next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "prewarm_rows")
    )
    # both window forms of a bucket compile: the filling image ([0, rows]) and a padded one ([0, rows - 4, rows])
    assert "for patches in (rows, rows - 4):" in prewarm and "rows=rows" in prewarm
    assert "ttnn.deallocate(output.features)" in prewarm


def test_builder_enable_vision_reads_the_tower_once_and_hands_out_the_warm_hook() -> None:
    source = BUILDER_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    builder = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Qwen38TTNNBuilder")
    enable = ast.unparse(next(n for n in builder.body if isinstance(n, ast.FunctionDef) and n.name == "enable_vision"))
    assert "self.checkpoint.vision_state_dict()" in enable and "Qwen38VisionResidency(" in enable
    assert "already enabled" in enable and "self._assert_resident_builder_usable()" in enable
    assert "vision_residency: Qwen38VisionResidency | None = None" in source
    # no other builder method touches the tower: enabling is the only entry, the chain's warm hook the only device act
    others = [n for n in builder.body if isinstance(n, ast.FunctionDef) and n.name != "enable_vision"]
    word = re.compile(r"(?<![a-z])vision(?![a-z])", re.I)  # the word, not checkpoint_re-vision
    assert not any(word.search(ast.unparse(n)) for n in others)


# -- the served path (tools/qwen38_chat_server.py): source pins and the parser with an image part --------------------

SERVER_SOURCE = ROOT / "tools" / "qwen38_chat_server.py"


def _server_function(name: str) -> str:
    tree = ast.parse(SERVER_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"no function {name} in the server")


def test_server_collects_and_decodes_image_parts_before_the_device() -> None:
    parse = _server_function("parse_chat_request")
    assert "protocol.normalize_messages(document.get('messages'), images=image_parts)" in parse
    assert "vision_inputs.decode_image(part.data, part.detail)" in parse
    assert "code='invalid_image'" in parse
    assert "'images': images" in parse and "'raw_messages': document.get('messages')" in parse


def test_server_refuses_or_renders_with_the_grids_then_runs_the_tower_on_the_device_thread() -> None:
    source = SERVER_SOURCE.read_text(encoding="utf-8")
    handler = source[
        source.index("prompt_ids = protocol.render_prompt(") - 800 : source.index("**vision_inputs_kw,") + 40
    ]
    assert handler.index('refusal = self.server.vision_refusal(request["images"])') < handler.index(
        "prompt_ids = protocol.render_prompt("
    )
    assert 'code="vision_unavailable"' in handler
    assert 'image_grids=[image.grid for image in request["images"]]' in handler
    assert 'request["vision_positions"] = mrope.mrope_positions(' in handler
    assert handler.index("self.server.vision_prompt_for(") < handler.index("completion = session.complete(")
    assert 'vision_inputs_kw = {"vision": vision_prompt}' in handler and "**vision_inputs_kw," in handler
    refusal = _server_function("vision_refusal")
    # the lanes serve images since the follow-ups (the tower inside the lane admission): no lanes clause
    assert "self.lanes" not in refusal and "--lanes" not in refusal
    assert "self.vision is None" in refusal and "self.vision.refusal_reason(grid.t * grid.h * grid.w)" in refusal
    prompt_for = _server_function("vision_prompt_for")
    assert "vision_inputs.pixel_patches(image)" in prompt_for
    assert "self.vision.run_image_in_bucket(patches, grid_thw)" in prompt_for
    assert "features_to_torch(output).to(torch.bfloat16)" in prompt_for
    assert "vision_splice.Qwen38VisionPrompt(" in prompt_for and "prompt.validate_prompt(prompt_ids)" in prompt_for
    assert "vision_inputs.request_digest(images)" in prompt_for


def test_server_makes_the_residency_in_the_composed_warm_hook_and_records_it() -> None:
    source = SERVER_SOURCE.read_text(encoding="utf-8")
    hook = source[
        source.index("def vision_warm_hook(opened_chain)") : source.index(
            "warm_hook = compose_warm_hooks(warm_hook, vision_warm_hook)"
        )
    ]
    assert "opened_chain.construction.builder.enable_vision(" in hook
    assert "hardware_profiles.symmetric_mesh_dram_memory(mesh, hardware_profile.route)" in hook
    assert (
        "RESIDENT_POST_BUILD_BYTES_PER_BANK_UPPER_BOUND" in hook and "LONG_CHUNKS_BYTES_PER_BANK_AFTER_CAPTURES" in hook
    )
    assert 'opened_chain.mtp.admission["mtp_growth_estimate_bytes_per_bank"]["traces"]' in hook
    assert "residency.vision_warm_hook(opened_chain)" in hook
    assert 'summary["vision"] = residency.vision_summary()' in hook
    # the hook composes with the lanes' (theirs first), the residency reaches the HTTP server and the report
    assert source.index("lanes_session.prepare(opened_chain)") < source.index("def vision_warm_hook(opened_chain)")
    assert 'server.vision = vision_state["residency"]' in source
    assert '"vision": summary["vision"],' in source  # report["chain"]
    assert '"vision": None if self.server.vision is None else _vision_health(self.server.vision),' in source
    health = _server_function("_vision_health")
    for key in ("resident", "shortfall", "shortfall_bytes_per_bank", "buckets", "resident_bytes_per_bank"):
        assert f'"{key}"' in health or f"'{key}'" in health
    # the table fallback carries the modeled tower terms (the live decision stays the warm hook's)
    assert "vision_resident_bytes_per_bank=-(-vision_resident_layout(mesh_size=4)" in source
    assert (
        "vision_peak_activation_bytes_per_bank=" in source
        and "VISION_ROW_BUCKETS[-1] * PEAK_ACTIVATION_BYTES_PER_ROW_PER_DIE" in source
    )
    assert 'extension["vision"] = vision_record' in source and "if vision_record is not None:" in source


def test_parser_takes_an_image_part_and_refuses_undecodable_bytes() -> None:
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as server_module

    pytest.importorskip("PIL")
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (512, 512), (10, 20, 30)).save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    document = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "hi"}],
            }
        ],
        "max_tokens": 8,
    }
    request = server_module.parse_chat_request(document, sampling_available=False)
    assert len(request["images"]) == 1 and request["images"][0].grid.as_tuple() == (1, 32, 32)
    assert request["images"][0].merged_tokens == 256 and request["raw_messages"] is document["messages"]
    bad = {
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
        ],
        "max_tokens": 8,
    }
    with pytest.raises(server_module.Qwen38ChatRequestRejected) as caught:
        server_module.parse_chat_request(bad, sampling_available=False)
    assert caught.value.code == "invalid_image" and "messages[0].content[0].image_url" in str(caught.value)
    text_only = server_module.parse_chat_request(
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}, sampling_available=False
    )
    assert text_only["images"] == []
