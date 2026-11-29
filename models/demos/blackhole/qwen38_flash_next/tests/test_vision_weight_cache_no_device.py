# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The vision tower's device-weight cache (ttnn/vision_weights.py), without a device: the names and shapes it checks
equal the layout's, a warm load builds no layout, a miss builds it once, a mismatched tensor fails naming itself, and
the tower, the residency and the builder hand the directory down."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import vision_weights as vw
from models.demos.blackhole.qwen38_flash_next.ttnn.vision_layout import tower_layout
from models.demos.blackhole.qwen38_flash_next.vision_reference import VisionTowerConfig, vision_tensor_shapes

Q38 = Path(vw.__file__).resolve().parents[1]
SMALL = VisionTowerConfig(depth=2, hidden_size=128, num_heads=2, intermediate_size=200, out_hidden_size=64)


def _state_dict(config: VisionTowerConfig) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(38)
    return {
        name: torch.randn(shape, generator=generator).to(torch.bfloat16)
        for name, shape in vision_tensor_shapes(config).items()
    }


def test_the_shapes_from_the_config_are_the_layouts() -> None:
    layout = vw.flat_layout(tower_layout(_state_dict(SMALL), SMALL))
    shapes = vw.tower_weight_shapes(SMALL)
    assert list(layout) == list(shapes) == list(vw.tower_weight_names(SMALL))
    assert {name: tuple(tensor.shape) for name, tensor in layout.items()} == shapes


def test_the_checkpoint_tower_has_333_device_weights_in_the_upload_order() -> None:
    names = vw.tower_weight_names(VisionTowerConfig())
    assert len(names) == len(set(names)) == 333
    assert names[:2] == ("patch_weight", "patch_bias") and names[-1] == "rotary_transformation"
    assert names[2:14] == tuple(vw.block_name(0, tensor) for tensor in vw.BLOCK_TENSORS)
    assert vw.SHARDED_COLUMNS <= set(names)


def test_the_cache_is_on_unless_switched_off() -> None:
    assert vw.weight_cache_enabled({})
    assert vw.weight_cache_enabled({vw.VISION_WEIGHT_CACHE_VARIABLE: "1"})
    assert not vw.weight_cache_enabled({vw.VISION_WEIGHT_CACHE_VARIABLE: "0"})


class _FakeTensor:
    def __init__(self, shape, mapper, *, dtype="bf16", layout="tile") -> None:
        self.shape = tuple(shape)
        self.mapper = mapper
        self.dtype = dtype
        self.layout = layout

    def storage_type(self):
        return "device"

    def memory_config(self):
        return "dram"

    def tensor_topology(self):
        return self.mapper


class _FakeTTNN:
    """``as_tensor`` as ttnn's: the source is called only when the cache file is missing, then the file is written."""

    bfloat16 = SimpleNamespace(name="BFLOAT16")
    TILE_LAYOUT = SimpleNamespace(name="TILE")
    DRAM_MEMORY_CONFIG = "dram"
    StorageType = SimpleNamespace(DEVICE="device")

    def __init__(self, *, dies: int, corrupt: str | None = None) -> None:
        self.dies = dies
        self.corrupt = corrupt
        self.sources_called = 0
        self.deallocated = 0

    def from_torch(self, tensor, *, dtype, mesh_mapper):
        return _FakeTensor(tensor.shape, mesh_mapper)

    def _local(self, shape, mapper):
        shape = tuple(shape)
        return shape[:-1] + (shape[-1] // self.dies,) if mapper == "shard" else shape

    def as_tensor(self, source, *, dtype, layout, device, memory_config, mesh_mapper, cache_file_name):
        path = Path(f"{cache_file_name}_dtype_{dtype.name}_layout_{layout.name}.tensorbin")
        if path.is_file():
            shape = tuple(json.loads(path.read_text())["shape"])
        else:
            self.sources_called += 1
            shape = tuple(source().shape)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"shape": shape}))
        if self.corrupt is not None and path.name.startswith(self.corrupt + "_"):
            shape = shape[:-1] + (shape[-1] + 32,)
        return _FakeTensor(self._local(shape, mesh_mapper), mesh_mapper, dtype=dtype, layout=layout)

    def deallocate(self, tensor) -> None:
        self.deallocated += 1


def _load(monkeypatch, tmp_path: Path, fake: _FakeTTNN, layouts: list[int]):
    monkeypatch.setattr(vw, "ttnn", fake)
    real = vw.tower_layout

    def counted(state_dict, config):
        layouts.append(1)
        return real(state_dict, config)

    monkeypatch.setattr(vw, "tower_layout", counted)
    fake.bfloat16.name, fake.TILE_LAYOUT.name = "BFLOAT16", "TILE"
    return vw.tower_weights(
        "mesh", _state_dict(SMALL), SMALL, tmp_path / "vision", replicate="replicate", shard_columns="shard", dies=4
    )


def test_a_cold_load_builds_the_layout_once_and_a_warm_load_never(monkeypatch, tmp_path: Path) -> None:
    layouts: list[int] = []
    cold = _FakeTTNN(dies=4)
    tensors, record = _load(monkeypatch, tmp_path, cold, layouts)
    names = vw.tower_weight_names(SMALL)
    assert list(tensors) == list(names)
    assert layouts == [1] and cold.sources_called == len(names)
    assert record["mode"] == "cache" and (record["hits"], record["misses"]) == (0, len(names))
    assert record["layout_seconds"] > 0
    assert tensors["merger_fc2_weight"].shape[-1] == SMALL.out_hidden_size // 4  # the column shard per die

    warm = _FakeTTNN(dies=4)
    tensors, record = _load(monkeypatch, tmp_path, warm, layouts)
    assert layouts == [1] and warm.sources_called == 0  # nothing of the layout was built
    assert (record["hits"], record["misses"], record["layout_seconds"]) == (len(names), 0, 0.0)


def test_a_cached_tensor_that_does_not_match_fails_naming_it_and_frees_the_others(
    monkeypatch, tmp_path: Path, expect_error
) -> None:
    _load(monkeypatch, tmp_path, _FakeTTNN(dies=4), [])
    bad = vw.block_name(1, "qkv_weight")
    corrupt = _FakeTTNN(dies=4, corrupt=bad)
    with expect_error(RuntimeError, f"vision weight {bad} from the cache does not match the tower's layout: shape"):
        _load(monkeypatch, tmp_path, corrupt, [])
    assert corrupt.deallocated == list(vw.tower_weight_names(SMALL)).index(bad) + 1  # every tensor loaded so far


def test_the_tower_loads_through_the_cache_and_the_builder_gives_it_the_dense_root() -> None:
    vision = (Q38 / "ttnn/vision.py").read_text(encoding="utf-8")
    load = vision[vision.index("    def load(self) -> int:") : vision.index("    def free(self) -> None:")]
    assert "if self.weight_cache_dir is not None and vision_weights.weight_cache_enabled():" in load
    assert "return self._load_cached()" in load and "vision_weights.tower_weights(" in load
    assert "replicate=self._replicate" in load and "shard_columns=self._shard_columns" in load
    residency = (Q38 / "ttnn/vision_residency.py").read_text(encoding="utf-8")
    assert "VisionTower(self.mesh_device, self.state_dict, self.config, weight_cache_dir=self.weight_cache_dir)" in (
        residency
    )
    assert (
        '"weight_cache": None if self.tower is None else getattr(self.tower, "weight_load_report", None)' in residency
    )
    builder = (Q38 / "ttnn/builder.py").read_text(encoding="utf-8")
    assert "weight_cache_dir=Path(self.component_cache_root) / VISION_WEIGHTS_DIRECTORY" in builder
