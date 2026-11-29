# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The vision tower's device weights through the dense component cache.

``VisionTower.load`` built the tower's 333 device-layout host tensors (``vision_layout.tower_layout``: 1.98 GB of FP32
transposed, padded and permuted from the checkpoint's BF16) on every start, 0.54 s of host work on the QuietBox 2
(2026-11-29), and uploaded each with ``from_torch``.  ``tower_weights`` uploads the same tensors through
``ttnn.as_tensor`` with a cache file under ``<dense component root>/vision/``: the layout is a callable, built once
and only on a miss, so a warm start reads the BF16 tilized tensorbins and builds nothing.

The cached tensors are the dense cache's (``ttnn/dense_cache.py``): the component root is keyed by the checkpoint,
the mesh and the content revision, and this module and ``vision_layout.py`` are among the revision's sources, so a
change to either moves the cache.  ``vision.py`` (the forward) is not: it only calls ``tower_weights``.

Every loaded tensor is checked against the shape the layout gives it (``tower_weight_shapes``, derived from the
config alone), the BF16 tile layout, DRAM and its mapper's topology.  ``QWEN38_VISION_WEIGHT_CACHE=0`` builds the
layout and uploads with ``from_torch`` as before.
"""

from __future__ import annotations

import functools
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.vision_layout import (
    PADDED_HEAD_DIM,
    PADDED_INTERMEDIATE,
    TILE,
    tower_layout,
)
from models.demos.blackhole.qwen38_flash_next.vision_reference import VisionTowerConfig

VISION_WEIGHTS_DIRECTORY = "vision"
VISION_WEIGHT_CACHE_VARIABLE = "QWEN38_VISION_WEIGHT_CACHE"
# The merger's fc2 is column-sharded over the dies (each die computes its slice of the output hidden size).
SHARDED_COLUMNS = frozenset({"merger_fc2_weight", "merger_fc2_bias"})
_TOP = ("patch_weight", "patch_bias")
_MERGER = (
    "merger_norm_weight",
    "merger_norm_bias",
    "merger_fc1_weight",
    "merger_fc1_bias",
    "merger_fc2_weight",
    "merger_fc2_bias",
    "rotary_transformation",
)
BLOCK_TENSORS = (
    "norm1_weight",
    "norm1_bias",
    "qkv_weight",
    "qkv_bias",
    "proj_weight",
    "proj_bias",
    "norm2_weight",
    "norm2_bias",
    "fc1_weight",
    "fc1_bias",
    "fc2_weight",
    "fc2_bias",
)


def weight_cache_enabled(environ: Mapping[str, str] | None = None) -> bool:
    return (os.environ if environ is None else environ).get(VISION_WEIGHT_CACHE_VARIABLE, "1").strip() != "0"


def block_name(index: int, tensor: str) -> str:
    return f"block-{index:02d}-{tensor}"


def tower_weight_names(config: VisionTowerConfig) -> tuple[str, ...]:
    """Every device weight's cache name, in upload order (the order ``VisionTower.load`` always used)."""

    blocks = tuple(block_name(index, tensor) for index in range(config.depth) for tensor in BLOCK_TENSORS)
    return _TOP + blocks + _MERGER


def _four_d(shape: tuple[int, ...]) -> tuple[int, ...]:
    return (1,) * (4 - len(shape)) + tuple(shape)


def tower_weight_shapes(config: VisionTowerConfig) -> dict[str, tuple[int, int, int, int]]:
    """The global ``[1, 1, rows, columns]`` shape of every device weight, from the config alone (what
    ``vision_layout.tower_layout`` gives, unsqueezed as ``VisionTower`` uploads it; a test holds the two equal)."""

    hidden = config.hidden_size
    padded_heads = config.num_heads * PADDED_HEAD_DIM
    merged = hidden * config.merge_unit
    block = {
        "norm1_weight": (hidden,),
        "norm1_bias": (hidden,),
        "qkv_weight": (hidden, 3 * padded_heads),
        "qkv_bias": (3 * padded_heads,),
        "proj_weight": (padded_heads, hidden),
        "proj_bias": (hidden,),
        "norm2_weight": (hidden,),
        "norm2_bias": (hidden,),
        "fc1_weight": (hidden, PADDED_INTERMEDIATE),
        "fc1_bias": (PADDED_INTERMEDIATE,),
        "fc2_weight": (PADDED_INTERMEDIATE, hidden),
        "fc2_bias": (hidden,),
    }
    shapes: dict[str, tuple[int, ...]] = {
        "patch_weight": (config.patch_dim, hidden),
        "patch_bias": (hidden,),
    }
    for index in range(config.depth):
        for tensor, shape in block.items():
            shapes[block_name(index, tensor)] = shape
    shapes.update(
        {
            "merger_norm_weight": (hidden,),
            "merger_norm_bias": (hidden,),
            "merger_fc1_weight": (merged, merged),
            "merger_fc1_bias": (merged,),
            "merger_fc2_weight": (merged, config.out_hidden_size),
            "merger_fc2_bias": (config.out_hidden_size,),
            "rotary_transformation": (1, 1, TILE, TILE),
        }
    )
    return {name: _four_d(shapes[name]) for name in tower_weight_names(config)}


def flat_layout(layout: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """``tower_layout``'s nested dict flattened to the cache names (each tensor unsqueezed to four dimensions)."""

    flat: dict[str, torch.Tensor] = {name: layout[name] for name in _TOP}
    for index, block in enumerate(layout["blocks"]):
        for tensor in BLOCK_TENSORS:
            flat[block_name(index, tensor)] = block[tensor]
    flat.update({name: layout[name] for name in _MERGER})
    return {name: tensor.reshape(_four_d(tuple(tensor.shape))) for name, tensor in flat.items()}


def tower_weights(
    mesh_device,
    state_dict: Mapping[str, torch.Tensor],
    config: VisionTowerConfig,
    cache_dir: Path,
    *,
    replicate,
    shard_columns,
    dies: int,
) -> tuple[dict[str, ttnn.Tensor], dict[str, Any]]:
    """Every device weight (name -> tensor, in upload order) through the cache, and the record of how it loaded."""

    cache_dir = Path(cache_dir)
    layout_seconds: list[float] = []

    @functools.cache
    def layout() -> dict[str, torch.Tensor]:
        started = time.perf_counter()
        built = flat_layout(tower_layout(state_dict, config))
        layout_seconds.append(time.perf_counter() - started)
        return built

    def source(name: str) -> Callable[[], torch.Tensor]:
        return lambda: layout()[name]

    shapes = tower_weight_shapes(config)
    topologies = {
        "replicate": _host_topology(replicate, dies),
        "shard_columns": _host_topology(shard_columns, dies),
    }
    tensors: dict[str, ttnn.Tensor] = {}
    hits = 0
    try:
        for name in tower_weight_names(config):
            sharded = name in SHARDED_COLUMNS
            stem = cache_dir / name
            hits += _cache_file(stem).is_file()
            tensor = ttnn.as_tensor(
                source(name),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=shard_columns if sharded else replicate,
                cache_file_name=stem,
            )
            tensors[name] = tensor
            _validate_loaded(
                name,
                tensor,
                shapes[name],
                topologies["shard_columns" if sharded else "replicate"],
                dies=dies if sharded else 1,
            )
    except BaseException:
        for tensor in tensors.values():
            ttnn.deallocate(tensor)
        raise
    record = {
        "mode": "cache",
        "directory": str(cache_dir),
        "tensors": len(tensors),
        "hits": hits,
        "misses": len(tensors) - hits,
        "layout_seconds": layout_seconds[0] if layout_seconds else 0.0,
    }
    return tensors, record


def _cache_file(stem: Path) -> Path:
    """The file ``ttnn.as_tensor`` reads and writes for ``cache_file_name=stem`` with BF16 tiles."""

    return Path(f"{stem}_dtype_{ttnn.bfloat16.name}_layout_{ttnn.TILE_LAYOUT.name}.tensorbin")


def _host_topology(mapper, dies: int):
    """The topology ``mapper`` gives a tensor (a host-only tile-wide row: no device work, no program)."""

    probe = ttnn.from_torch(
        torch.zeros(1, 1, 1, TILE * dies, dtype=torch.bfloat16), dtype=ttnn.bfloat16, mesh_mapper=mapper
    )
    return probe.tensor_topology()


def _validate_loaded(name: str, tensor, shape: tuple[int, ...], topology, *, dies: int) -> None:
    local = shape[:-1] + (shape[-1] // dies,)
    problems = []
    if tuple(tensor.shape) != local:
        problems.append(f"shape {tuple(tensor.shape)} (expected {local})")
    if tensor.dtype != ttnn.bfloat16:
        problems.append(f"dtype {tensor.dtype}")
    if tensor.layout != ttnn.TILE_LAYOUT:
        problems.append(f"layout {tensor.layout}")
    if tensor.storage_type() != ttnn.StorageType.DEVICE:
        problems.append(f"storage {tensor.storage_type()}")
    if tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        problems.append(f"memory config {tensor.memory_config()}")
    if tensor.tensor_topology() != topology:
        problems.append("topology differs from its mapper's")
    if problems:
        raise RuntimeError(
            f"vision weight {name} from the cache does not match the tower's layout: {', '.join(problems)} "
            f"({VISION_WEIGHT_CACHE_VARIABLE}=0 uploads without the cache)"
        )
