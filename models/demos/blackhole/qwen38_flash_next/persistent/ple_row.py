# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The PLE row uploaded whole (``full.py --ple-full-row``).

Today the host writes a token's PLE embedding row as a ROW_MAJOR BF16 [1, 1, 1, 640] shard a chip, and the step's body first
tilizes it (``ttnn.to_layout``: one program on one core, 25 µs in the step's profile) and then all-gathers the four shards
into the replicated BF16 TILE [1, 1, 1, 2560] row that the key and value linears read (35 µs).  Both are data movement: the
gathered tile is the host's row in row 0 and zeros in rows 1 to 31.  Here the host writes that tile itself, replicated on
every chip, and the body starts at the two linears, which read it as they read the gather's output (the same shape, layout,
and topology). The persistent projection reads both faces directly from interleaved L1. The stock linears keep DRAM.  From the key on, the body is the fused PLE's
``_body`` unchanged.

Scope: the decode path of ``full.py`` (``prepare_decode_input`` and ``ple_layer_fused``); the MTP rows path and serving keep
today's upload.  ``install`` patches one PLE module instance and the fused PLE's ``_body``; ``uninstall`` restores both."""

from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fple

FULL_SHAPE = (1, 1, 1, pm.EMBEDDING_WIDTH)

# ``ple_proj.PleProj`` installs (module, full_embedding) -> (key_flat, value): both projections in one launch, into persistent
# outputs the body must not free.  None: today's two linears.
PROJECT = None


def _paired_gate(module, key, query, value):
    """One K/Q pair per rank, alternating tiles. Stride two preserves rank and reduction order."""
    def gather(local):
        local.update_tensor_topology(query.tensor_topology())
        module.mesh_contract.validate_tensor(local, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        result = ttnn.all_gather(local, dim=3, cluster_axis=fple.TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(local)
        module.mesh_contract.validate_tensor(result, placement=TensorPlacement.REPLICATED)
        return result

    if fple.FOLD_STATS:  # the stats tiles' all-gather inside the stats program
        stats = fple.stats_gather(key, query=query)
        module.mesh_contract.validate_tensor(stats, placement=TensorPlacement.REPLICATED)
    else:
        stats = gather(fple.stats(key, query=query))
    if fple.FOLD_NORMS:  # both normalized blocks' all-gather inside the normalize program
        both = fple.normalize_gather(
            key, stats, module.weights.norm_key, query=query, query_weight=module.weights.norm_query
        )
        ttnn.deallocate(stats)
        module.mesh_contract.validate_tensor(both, placement=TensorPlacement.REPLICATED)
    else:
        normalized = fple.normalize(
            key, stats, module.weights.norm_key, query=query, query_weight=module.weights.norm_query
        )
        ttnn.deallocate(stats)
        both = gather(normalized)
    gated = fple.gate(both, None, value)
    ttnn.deallocate(both)
    return gated


def is_full_row(tensor) -> bool:
    return tuple(tensor.shape) == FULL_SHAPE and tensor.layout == ttnn.TILE_LAYOUT and tensor.dtype == ttnn.bfloat16


def body_from_full_row(module, residual_rows, prepared, state, *, inject_residual=None, pair_norms=False):
    """``fused/ple._body`` from the key and value linears on: their input is the host's replicated tile (kept: the host
    rewrites it for the next token), not a tilized and gathered copy of the shards."""

    full_embedding = prepared.embedding_sharded
    module.mesh_contract.validate_tensor(full_embedding, placement=TensorPlacement.REPLICATED)
    # _project's two linears and its checks, without the gather and without freeing the input
    persistent = PROJECT is not None
    if persistent:
        key_flat, value = PROJECT(module, full_embedding)
    else:
        key_flat = ttnn.linear(full_embedding, module.weights.key, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               compute_kernel_config=module.compute_config)
        value = ttnn.linear(full_embedding, module.weights.value, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            compute_kernel_config=module.compute_config)
    module.mesh_contract.validate_tensor(key_flat, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    module.mesh_contract.validate_tensor(value, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    if pm._shape(key_flat) != (1, 1, 1, pm.RESIDUAL_WIDTH // pm.TP_SIZE):
        raise RuntimeError(f"PLE key projection has local shape {pm._shape(key_flat)}")
    if pm._shape(value) != (1, 1, 1, pm.LOCAL_HIDDEN_SIZE):
        raise RuntimeError(f"PLE value projection has local shape {pm._shape(value)}")
    key = ttnn.reshape(key_flat, pm.RESIDUAL_LOCAL_SHAPE)
    if not persistent:
        pm._deallocate(key_flat)
    module._validate_residual(key, label="PLE key projection")
    if pair_norms:
        gated = _paired_gate(module, key, residual_rows, value)
        ttnn.deallocate(key)
    else:
        key_norm = fple._group_norm(module, key, module.weights.norm_key)
        query_norm = fple._group_norm(module, residual_rows, module.weights.norm_query)
        ttnn.deallocate(key)
        key_global = ttnn.all_gather(key_norm, dim=3, cluster_axis=fple.TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        query_global = ttnn.all_gather(query_norm, dim=3, cluster_axis=fple.TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(key_norm)
        ttnn.deallocate(query_norm)
        for tensor in (key_global, query_global):
            module.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
        gated = fple.gate(key_global, query_global, value)
        ttnn.deallocate(key_global)
        ttnn.deallocate(query_global)
    if not persistent:
        ttnn.deallocate(value)
    gated.update_tensor_topology(residual_rows.tensor_topology())
    module._validate_residual(gated, label="PLE gated value")
    normalized = fple._group_norm(module, gated, module.weights.norm_conv)
    output = fple.conv(state.conv, normalized, module.weights.conv_taps, gated, shift=True, inject_residual=inject_residual)
    ttnn.deallocate(normalized)
    ttnn.deallocate(gated)
    output.update_tensor_topology(residual_rows.tensor_topology())
    return output


class FullRow:
    """Install on a built model: every layer with a PLE uploads its row whole and the fused body starts at the linears."""

    def __init__(self, model):
        self.model = model
        self.pair_norms = False
        self._saved = None

    def install(self):
        if self._saved is not None:
            raise RuntimeError("ple_row is already installed")
        modules = [layer.ple for layer in self.model.layers if getattr(layer, "ple", None) is not None]
        if not modules:
            raise RuntimeError("no layer has a PLE")
        original_body = fple._body
        saved = {"body": original_body, "modules": []}

        def body(module, residual_rows, prepared, state, *, inject_residual=None):
            if is_full_row(prepared.embedding_sharded):
                return body_from_full_row(
                    module, residual_rows, prepared, state, inject_residual=inject_residual, pair_norms=self.pair_norms
                )
            return original_body(module, residual_rows, prepared, state, inject_residual=inject_residual)

        for module in modules:
            mesh = module.mesh_device

            def upload(embedding: torch.Tensor, _mesh=mesh, _module=module):
                if tuple(embedding.shape) != (1, 1, pm.EMBEDDING_WIDTH) or embedding.dtype != torch.bfloat16:
                    raise RuntimeError(f"host PLE lookup must return BF16 [1,1,{pm.EMBEDDING_WIDTH}]")
                # The projection hook is installed after FullRow. Choose at upload time.
                target = ttnn.L1_MEMORY_CONFIG if PROJECT is not None else ttnn.DRAM_MEMORY_CONFIG
                tensor = ttnn.from_torch(embedding.reshape(FULL_SHAPE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                         device=_mesh, memory_config=target, mesh_mapper=ttnn.ShardTensor2dMesh(_mesh, mesh_shape=pm.MESH_SHAPE, dims=(None, None)))  # (1, 4), as the contract wants
                _module._validate_prepared_row(tensor, label="PLE upload")
                return tensor

            def validate(tensor, *, label: str, _module=module):
                _module.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
                if not is_full_row(tensor):
                    raise RuntimeError(f"{label} must be the replicated TILE BF16 {list(FULL_SHAPE)} row, got {tensor.layout} "
                                       f"{tensor.dtype} {tuple(tensor.shape)}")

            saved["modules"].append((module, module.__dict__.get("_upload_embedding"), module.__dict__.get("_validate_prepared_row")))
            module._upload_embedding = upload
            module._validate_prepared_row = validate
        fple._body = body
        self._saved = saved
        return self

    def uninstall(self):
        if self._saved is None:
            return
        fple._body = self._saved["body"]
        for module, upload, validate in self._saved["modules"]:
            for name, value in (("_upload_embedding", upload), ("_validate_prepared_row", validate)):
                if value is None:
                    module.__dict__.pop(name, None)
                else:
                    setattr(module, name, value)
        self._saved = None
