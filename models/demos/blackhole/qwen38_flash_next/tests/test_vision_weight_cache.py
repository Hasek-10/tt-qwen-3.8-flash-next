# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The vision tower's cached device weights (``ttnn/vision_weights.py``) on the device: a cold load (the cache
written) and a warm one (only read) hold every one of the 333 weights bitwise as the layout path's ``from_torch``
uploads, on every die, with the same topology, memory config, dtype and layout; a warm load builds no layout; and the
warm tower's features for an image equal the layout tower's bitwise.

Run (the line; the no-device sets are masked):
  QWEN38_FUSED_DEVICE_TEST=1 pytest tests/test_vision_weight_cache.py -s
Env: QWEN38_CHECKPOINT (or MODEL_WEIGHTS_DIR); QWEN38_VISION_MESH 1x4 (default) or 1x1.
"""

from __future__ import annotations

import os

import pytest
import torch

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.tests.tp_harness import DEVICE_PARAMS, checkpoint_root
from models.demos.blackhole.qwen38_flash_next.ttnn import vision_weights as vw
from models.demos.blackhole.qwen38_flash_next.ttnn.vision import VisionTower
from models.demos.blackhole.qwen38_flash_next.vision_reference import VisionTowerConfig

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held line (the no-device sets are masked)",
)
MESH = tuple(int(v) for v in os.environ.get("QWEN38_VISION_MESH", "1x4").split("x"))
SINGLE_DEVICE_PARAMS = {"l1_small_size": DEVICE_PARAMS["l1_small_size"], "trace_region_size": 0}
PARAMS = DEVICE_PARAMS if MESH == (1, 4) else SINGLE_DEVICE_PARAMS


def _by_name(tower: VisionTower, config: VisionTowerConfig) -> dict[str, ttnn.Tensor]:
    weights = tower.weights
    tensors = {"patch_weight": weights.patch_weight, "patch_bias": weights.patch_bias}
    for index, block in enumerate(weights.blocks):
        for name in vw.BLOCK_TENSORS:
            tensors[vw.block_name(index, name)] = getattr(block, name)
    for name in (
        "merger_norm_weight",
        "merger_norm_bias",
        "merger_fc1_weight",
        "merger_fc1_bias",
        "merger_fc2_weight",
        "merger_fc2_bias",
        "rotary_transformation",
    ):
        tensors[name] = getattr(weights, name)
    assert list(tensors) == list(vw.tower_weight_names(config))
    return tensors


def _per_die(tensor: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]


def _assert_same_weights(reference: VisionTower, other: VisionTower, config: VisionTowerConfig, label: str) -> None:
    expected, actual = _by_name(reference, config), _by_name(other, config)
    differing = []
    for name, want in expected.items():
        got = actual[name]
        meta = [
            (want.dtype, got.dtype),
            (want.layout, got.layout),
            (want.memory_config(), got.memory_config()),
            (tuple(want.shape), tuple(got.shape)),
        ]
        if any(a != b for a, b in meta) or want.tensor_topology() != got.tensor_topology():
            differing.append(f"{name}: spec or topology")
            continue
        for die, (a, b) in enumerate(zip(_per_die(want), _per_die(got), strict=True)):
            if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                differing.append(f"{name} on die {die}")
    assert not differing, f"{label}: {len(differing)} weights differ from the layout upload: {differing[:8]}"


@run_for_blackhole()
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS], indirect=True)
def test_the_cached_weights_are_the_layout_uploads_bitwise(mesh_device, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(vw.VISION_WEIGHT_CACHE_VARIABLE, raising=False)
    config = VisionTowerConfig()
    state = Qwen38Checkpoint(checkpoint_root()).vision_state_dict()
    names = vw.tower_weight_names(config)

    reference = VisionTower(mesh_device, state, config)
    reference.load()
    assert reference.weight_load_report["mode"] == "layout"

    cold = VisionTower(mesh_device, state, config, weight_cache_dir=tmp_path / "vision")
    cold.load()
    assert (cold.weight_load_report["hits"], cold.weight_load_report["misses"]) == (0, len(names))
    _assert_same_weights(reference, cold, config, "cold (cache written)")
    cold.free()

    warm = VisionTower(mesh_device, state, config, weight_cache_dir=tmp_path / "vision")
    warm.load()
    report = warm.weight_load_report
    assert (report["hits"], report["misses"], report["layout_seconds"]) == (len(names), 0, 0.0)
    _assert_same_weights(reference, warm, config, "warm (cache read)")

    generator = torch.Generator().manual_seed(38)
    grid_thw = torch.tensor([[1, 32, 32]])
    patches = torch.rand(int(grid_thw.prod()), config.patch_dim, generator=generator) * 2 - 1
    features = [tower.features_to_torch(tower.run_image(patches, grid_thw)) for tower in (reference, warm)]
    assert torch.equal(features[0].view(torch.int32), features[1].view(torch.int32)), "the warm tower's features differ"
    warm.free()
    reference.free()
