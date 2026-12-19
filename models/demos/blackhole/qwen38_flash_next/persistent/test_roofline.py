# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Off-chip tests of roofline.py (no device; run under bin/offchip):

  py -m pytest -q -p no:cacheprovider models/demos/blackhole/qwen38_flash_next/persistent/test_roofline.py

- the per-chip byte counts against the checkpoint's tensor shapes (the safetensors headers only; skipped without the checkpoint);
- the per-chip and per-bank splits summing to the whole, and lane 4's 729,440 fixed tiles a step;
- the plans against the build's own plan functions (layer.fixed_plan, oneshot.launch_plan, qlayer.layer_plan; skipped where
  ttnn cannot be imported);
- QSA's reads at 51 and 8,232 tokens;
- the gap tool on a saved run (skipped without it), on its bench.log, and on a synthetic run with all 48 layers timed."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import roofline as rf

RUNS = Path(os.environ.get("PD_RUNS", str(Path.home() / "flash-next-persistent" / "runs")))
BEST51 = RUNS / "full-rowsilu2r51-20261219T042412Z"
BEST8K = RUNS / "full-rowsilu28k-20261219T043315Z"


@pytest.fixture(scope="module")
def cfg():
    return rf.load_config()


@pytest.fixture(scope="module")
def shapes():
    """name -> shape, from the safetensors headers (8-byte length, then JSON); no tensor is read."""

    root = rf.CHECKPOINT
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        pytest.skip(f"no checkpoint at {root}")
    files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    out = {}
    for name in files:
        with open(root / name, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            for k, v in json.loads(fh.read(n)).items():
                if k != "__metadata__":
                    out[k] = tuple(v["shape"])
    return out


def numel(shape) -> int:
    return math.prod(shape)


def layer_shape(shapes, layer: int, tail: str) -> tuple:
    return shapes[f"model.language_model.layers.{layer}.{tail}"]


# ------------------------------------------------------------------------------------------------ against the checkpoint


def test_config_matches_checkpoint(cfg, shapes):
    assert len(cfg["layer_types"]) == 48
    assert cfg["layer_types"].count("linear_attention") == 36
    assert [i for i, t in enumerate(cfg["layer_types"]) if t == "full_attention"] == list(range(3, 48, 4))
    assert shapes["lm_head.weight"] == (cfg["vocab_size"], cfg["hidden_size"])


def test_gated_residual_pair_against_shapes(shapes):
    """GRD: 4 branches x 11 N-tiles x 20 K-tiles a chip hold the down weight (320 low-rank rows) and the 4 injection rows of the
    chip's 2,560 of the 10,240 residual values; GRU the up weight.  Over four chips the real tile-equivalents are the whole."""

    plan = rf.fixed_units(1)
    grd = sum(u.real for p in plan for u in p if u.phase == "GRD0") * 1024
    gru = sum(u.real for p in plan for u in p if u.phase == "GRU0") * 1024
    for side in ("attn_hyper_connection", "mlp_hyper_connection"):
        down = numel(layer_shape(shapes, 0, f"{side}.input_mix_weight_down.weight"))
        inject = numel(layer_shape(shapes, 0, f"{side}.block_inject_weight.weight"))
        up = numel(layer_shape(shapes, 0, f"{side}.input_mix_weight_up.weight"))
        assert rf.CHIPS * grd == down + inject
        assert rf.CHIPS * gru == up
    assert sum(u.tiles for p in plan for u in p if u.phase == "GRD0") == 880
    assert sum(u.tiles for p in plan for u in p if u.phase == "GRU0") == 800


def test_router_and_shared_expert_against_shapes(shapes):
    plan = rf.fixed_units(1)
    rtr = sum(u.real for p in plan for u in p if u.phase == "RTR") * 1024
    gate = numel(layer_shape(shapes, 0, "mlp.gate.weight"))
    sgate = numel(layer_shape(shapes, 0, "mlp.shared_expert_gate.weight"))
    assert rf.CHIPS * rtr == gate + sgate  # each chip its 640 of K for all 513 outputs
    shg = sum(u.tiles for p in plan for u in p if u.phase == "SHG") * 1024
    shd = sum(u.tiles for p in plan for u in p if u.phase == "SHD") * 1024
    assert rf.CHIPS * shg == numel(layer_shape(shapes, 0, "mlp.shared_expert.gate_proj.weight")) + numel(layer_shape(shapes, 0, "mlp.shared_expert.up_proj.weight"))
    assert rf.CHIPS * shd == numel(layer_shape(shapes, 0, "mlp.shared_expert.down_proj.weight"))


def test_experts_against_shapes(shapes):
    """A chip streams a quarter of each selected expert: 1,200 BFP4 tiles (W01 800, W2 400), 30 a streamer."""

    gu = layer_shape(shapes, 0, "mlp.experts.gate_up_proj")
    dn = layer_shape(shapes, 0, "mlp.experts.down_proj")
    assert gu[0] == dn[0] == rf.EXPERTS
    per_expert = (numel(gu) + numel(dn)) // rf.EXPERTS
    assert rf.CHIPS * rf.SHARE * rf.S * 1024 == per_expert
    assert rf.EXPERT_BYTES == rf.N_SEL * per_expert // rf.CHIPS // 1024 * rf.TILE["bfp4"] == 6_912_000
    assert rf.BANKS * rf.EXPERT_BANK == rf.EXPERT_BYTES


def test_gdn_projections_against_shapes(shapes):
    rows = sum(layer_shape(shapes, 0, f"linear_attn.in_proj_{n}.weight")[0] for n in ("qkv", "z", "a", "b"))
    assert rf.CHIPS * rf.PROJ_REAL_COLUMNS == rows
    plan = rf.route_plan(True, True, True)
    prj = [u for p in plan for u in p if u.phase == "PRJ"]
    assert sum(u.tiles for u in prj) == rf.PROJ_TILES * 80 == 10_400
    assert sum(u.real for u in prj) * 1024 * rf.CHIPS == rows * 2560
    out = [u for p in plan for u in p if u.phase == "OUT"]
    assert sum(u.tiles for u in out) == 4000
    assert sum(u.real for u in out) * 1024 * rf.CHIPS == numel(layer_shape(shapes, 0, "linear_attn.out_proj.weight"))


def test_gdn_state_and_conv_against_shapes(cfg, shapes):
    g = rf.gdn_head_bytes(cfg)
    heads = cfg["linear_num_value_heads"]
    assert rf.CHIPS * g["state"] == heads * cfg["linear_key_head_dim"] * cfg["linear_value_head_dim"] * 4
    conv = layer_shape(shapes, 0, "linear_attn.conv1d.weight")
    channels = (2 * cfg["linear_num_key_heads"] // rf.CHIPS + heads // rf.CHIPS) * cfg["linear_key_head_dim"]
    assert rf.CHIPS * channels == conv[0] and conv[2] == cfg["linear_conv_kernel_dim"]
    assert layer_shape(shapes, 0, "linear_attn.A_log") == (heads,)


def test_qsa_weights_against_shapes(shapes):
    """A chip's 120 projection tiles: index query 128 + raw index key 128 (on every chip) + key 256 + value 256 (two chips a
    head) + 6 query heads with their gates (3,072 rows of q_proj); its output projection is 640 of o_proj's 2,560 rows."""

    q = layer_shape(shapes, 3, "self_attn.q_proj.weight")
    k = layer_shape(shapes, 3, "self_attn.k_proj.weight")
    v = layer_shape(shapes, 3, "self_attn.v_proj.weight")
    idx = layer_shape(shapes, 3, "self_attn.indexer.index_qk_proj.weight")
    o = layer_shape(shapes, 3, "self_attn.o_proj.weight")
    per_chip_rows = q[0] // rf.CHIPS + 128 + 128 + k[0] // 2 + v[0] // 2
    assert per_chip_rows == 3840 and idx[0] == 4 * 128 + 128
    plan = rf.qsa_plan()
    assert sum(u.tiles for p in plan for u in p if u.phase == "QPRJ") * 32 // 80 == per_chip_rows
    assert sum(u.real for p in plan for u in p if u.phase == "QOUT") * 1024 * rf.CHIPS == numel(o)
    assert sum(u.tiles for p in plan for u in p) == 13_600


def test_outside_ops_against_shapes(cfg, shapes):
    items = {it.key: it for it in rf.step_items(cfg, 51, 0) if it.group == "today's ops"}
    lm = shapes["lm_head.weight"]
    assert rf.CHIPS * items["lmhead"].read == numel(lm) // 1024 * rf.TILE["bf8"]
    mix = "model.language_model.hyper_connection_mixer."
    assert rf.CHIPS * items["mixer"].required == (numel(shapes[mix + "input_mix_weight_down.weight"]) + numel(shapes[mix + "input_mix_weight_up.weight"])) // 1024 * rf.TILE["bf8"]
    ple = "model.language_model.layers.1.ple."
    assert rf.CHIPS * items["ple"].required == 2 * (numel(shapes[ple + "key_proj.weight"]) + numel(shapes[ple + "value_proj.weight"]))
    assert rf.CHIPS * items["proj01"].required == 2 * sum(numel(layer_shape(shapes, 0, f"linear_attn.in_proj_{n}.weight")) for n in ("qkv", "z", "a", "b")) * rf.TILE["bf8"] // 1024
    gr = sum(numel(layer_shape(shapes, 0, f"attn_hyper_connection.{n}.weight")) for n in ("input_mix_weight_down", "block_inject_weight", "input_mix_weight_up"))
    assert rf.CHIPS * items["gr01"].required == 2 * gr * 2


# ------------------------------------------------------------------------------------------------ splits and sums


def test_plan_sums_and_lane4_total(cfg):
    assert sum(u.tiles for p in rf.fixed_units(1) for u in p) == 3220
    assert sum(u.tiles for p in rf.fixed_units(2) for u in p) == 3220 + 1680
    assert sum(u.tiles for p in rf.route_plan(True, True, True) for u in p) == 4900 + 10_400 + 4000
    ls = rf.launches(cfg)
    assert sum(l.tail for l in ls) == 46 and sum(l.proj for l in ls) == 34 and sum(l.out for l in ls) == 36
    total = sum(u.tiles for l in ls for p in rf.route_plan(l.tail, l.proj, l.out) for u in p)
    assert total == 729_440 == 48 * 3220 + 46 * 1680 + 36 * 4000 + 34 * 10_400
    for l in ls:
        plan = rf.route_plan(l.tail, l.proj, l.out)
        assert len(plan) == rf.S
        assert sum(rf.bank_tiles(plan)) == sum(u.tiles for p in plan for u in p)
    assert rf.bank_tiles(rf.qsa_plan()) == [1700] * rf.BANKS


def test_projection_deal_spreads_the_banks(cfg):
    """oneshot.proj_plan deals the 130 units with the banks interleaved: the 10 past three rounds go to banks 0-7, then 0 and 1, so
    banks 0 and 1 carry 17 projection units and the rest 16 (n % 40 gave banks 0 and 1 twenty each: 2,730 tiles against 2,310)."""

    banks = rf.bank_tiles(rf.route_plan(True, True, True))
    assert banks[0] - banks[2] == 80 + 20 and banks[1] - banks[2] == 80 and banks[2:] == [banks[2]] * 6
    assert max(banks) == 2490 and sum(banks) == 19_300


def test_items_add_up(cfg):
    for position in (51, 8232):
        items = rf.step_items(cfg, position, 0)
        launches = sum(rf.launch_bytes(cfg, l, position, 0)[0] for l in rf.launches(cfg))
        assert sum(it.bytes for it in items if it.group != "today's ops") == launches
        t = rf.totals(items)
        assert t["step"] == t["gdn launches"] + t["qsa launches"] + t["today's ops"]
        assert rf.required_total(items) < t["step"] <= rf.bank_floor_bytes(cfg, position, 0)


def test_per_chip_splits_sum_to_whole(cfg):
    """Every chip's byte count differs only by the QSA key tile rows (row r on chip r mod 4), which add up to all the rows."""

    for position in (51, 8232):
        per = [rf.step_items(cfg, position, c) for c in range(rf.CHIPS)]
        keys = [sum(it.bytes for it in items if it.name.startswith("QSA block keys")) for items in per]
        q = rf.qsa_bytes(cfg, position, 0)
        assert sum(keys) == 12 * q["tile_rows"] * 4 * rf.TILE["bf16"]
        rest = {sum(it.bytes for it in items) - k for items, k in zip(per, keys)}
        assert len(rest) == 1
        chip, totals = rf.busiest_chip(cfg, position)
        assert chip == 0 and totals[0] - min(totals) == 12 * 8192


def test_qsa_reads(cfg):
    q = rf.qsa_bytes(cfg, 51, 0)
    assert (q["complete"], q["kept"], q["tail_rows"], q["tile_rows"], q["mine"]) == (13, 13, 0, 1, 1)
    assert q["kv"] == 13 * 4 * 1024 and q["zero_fill"] == 13 * 7 * 4096
    q = rf.qsa_bytes(cfg, 8232, 0)
    assert (q["complete"], q["kept"], q["tail_rows"], q["tile_rows"], q["mine"]) == (2058, 512, 1, 65, 17)
    assert q["kv"] == 512 * 4096 + 1024
    assert q["zero_fill"] == (40 * 16 - 513) * 4096 + 3 * 1024
    assert rf.qsa_bytes(cfg, 8232, 1)["mine"] == 16


def test_serial_chain_is_ordered_like_the_stamps(cfg):
    for l in rf.launches(cfg):
        names = [n for n, _, _ in rf.serial_phases(cfg, l, 51, 512e9)]
        assert names == [n for n, _, _ in rf.stamp_phases(l)]
        assert all(t > 0 for _, t, _ in rf.serial_phases(cfg, l, 51, 512e9))


# ------------------------------------------------------------------------------------------------ against the build's code


def test_plans_match_the_build():
    try:
        from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
        from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
        from models.demos.blackhole.qwen38_flash_next.persistent import qlayer
    except Exception as e:  # no ttnn here
        pytest.skip(f"the build's modules do not import here: {e!r}")
    for tail, proj, out in ((False, False, True), (True, False, True), (True, True, True), (True, True, False), (False, False, False)):
        theirs = [sum(u.tiles for _, u, _, _ in units) for units in osh.launch_plan(tail, proj, out)]
        mine = [sum(u.tiles for u in units) for units in rf.route_plan(tail, proj, out)]
        assert theirs == mine, (tail, proj, out)
    assert [sum(u.tiles for _, u, _, _ in units) for units in qlayer.layer_plan()] == [sum(u.tiles for u in p) for p in rf.qsa_plan()]
    assert (fl.RING, fl.BANKS, fl.R, fl.S) == (rf.CHIPS, rf.BANKS, rf.R, rf.S)
    assert (fl.EXPERTS, fl.SHARE, fl.N_SEL) == (rf.EXPERTS, rf.SHARE, rf.N_SEL)
    assert (osh.PROJ_WIDTH, osh.PROJ_TILES, osh.F_RING) == (4160, rf.PROJ_TILES, rf.F_RING)


# ------------------------------------------------------------------------------------------------ the gap tool


def need(run: Path):
    if not (run / "hybrid.json").is_file():
        pytest.skip(f"no saved run at {run}")


def test_gap_on_the_best_run(cfg):
    need(BEST51)
    rep = rf.gap_report(BEST51, cfg)
    assert abs(rep["step_us"] - 9907.0) < 1.0 and rep["position"] == 51
    timed = {t["layer"]: t for t in rep["timed"]}
    assert set(timed) == {3, 4, 44, 47}
    assert abs(timed[4]["window_us"] - (100.75 + 61.57)) < 0.05  # chip 0: word 18 - word 31
    assert abs(timed[4]["alone_us"] - 193.2) < 0.1
    for t in timed.values():
        assert abs(sum(t["phases"].values()) - t["window_us"]) < 1e-6
    rows = {r["layer"]: r for r in rep["rows"]}
    assert rows[4]["how"] == rf.MEASURED and rows[8]["how"].startswith(rf.MEASURED) and rows[2]["how"].startswith(rf.ESTIMATED)
    assert not rep["missing_layers"]
    # every launch is serial-bound, so the ranked gaps add up to the step less the practical optimum
    assert all(r["serial_us"] >= r["dram_bank_us"] for r in rep["rows"])
    assert abs(sum(g[3] for g in rep["gaps"]) - (rep["step_us"] - rep["practical_us"])) < 0.5
    assert rep["dram_floor_us"] < rep["practical_us"] < rep["step_us"]


def test_gap_reads_bench_log(tmp_path):
    lines = [
        "== hybrid: 9.907 ms a step (9.907, 9.907, 9.907) over 120 traced launches at position 51 (context 51 tokens); the trace's first launch",
        "== hybrid: layer 4 (linear_attention) alone: 193.2 us a launch at position 52; hub chip 0: step 100.8 us to word 18, handoffs 58.5 us "
        "after its start, then 3.0 us to the step's start",
        "== hybrid: layer 47 (full_attention) alone: 190.7 us a launch at position 52; hub chip 0: step 51.0 us to word 15, handoffs 110.0 us "
        "after its start, then 1.1 us to the step's start",
    ]
    (tmp_path / "bench.log").write_text("\n".join(lines) + "\n")
    run = rf.read_run(tmp_path)
    assert abs(run["us_per_step"] - 9907.0) < 1e-6 and run["position"] == 51
    assert run["log_layers"][0] == {"layer": 4, "type": "linear_attention", "alone_us": 193.2, "step_us": 100.8, "handoffs_us": 58.5, "then_us": 3.0}
    assert run["log_layers"][1]["layer"] == 47


def test_gap_on_all_48_layers_timed(cfg, tmp_path):
    """A run of ``--time-layers`` over all 48 layers: every launch measured, nothing derived."""

    need(BEST51)
    rec = json.loads((BEST51 / "hybrid.json").read_text())
    by_type = {}
    for e in rec["layers_timed"]:
        by_type.setdefault((e["type"], e["layer"] != 47), e)
    ls = rf.launches(cfg)
    entries = []
    for l in ls:
        donor = by_type[("full_attention" if l.kind == "qsa" else "linear_attention", l.layer != 47 if l.kind == "qsa" else True)]
        e = json.loads(json.dumps(donor))
        e["layer"] = l.layer
        if l.kind == "gdn" and not l.proj:  # without the projection the tail ends at word 17 (or 15 without a tail)
            for w in e["hub"]["words_us"]:
                if l.tail:
                    w[17] = w[16] + 6.0
                w[18] = None
        entries.append(e)
    rec["layers_timed"] = entries
    (tmp_path / "hybrid.json").write_text(json.dumps(rec))
    rep = rf.gap_report(tmp_path, cfg)
    assert not rep["missing_layers"]
    assert all(r["how"] == rf.MEASURED for r in rep["rows"])
    assert len(rep["timed"]) == 48
    win = {r["layer"]: r["window_us"] for r in rep["rows"]}
    assert win[2] < win[4] and win[0] < win[2]


def test_gap_on_the_8k_run(cfg):
    need(BEST8K)
    rep = rf.gap_report(BEST8K, cfg)
    assert rep["position"] == 8232 and abs(rep["step_us"] - 10197.5) < 1.0
    rows = {r["layer"]: r for r in rep["rows"]}
    assert rows[3]["window_us"] > 220  # the attention reads and selects over 2,058 blocks
    l3 = rf.launches(cfg)[3]
    assert rf.launch_bytes(cfg, l3, 8232)[0] - rf.launch_bytes(cfg, l3, 51)[0] == (
        sum(rf.qsa_bytes(cfg, 8232, 0)[k] for k in ("kv", "zero_fill", "keys", "hub_reads", "writes"))
        - sum(rf.qsa_bytes(cfg, 51, 0)[k] for k in ("kv", "zero_fill", "keys", "hub_reads", "writes")))
