# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The PLE's key and value projections as one launch (``full.py --ple-proj``, with ``--ple-full-row``).

Today the PLE body's two linears (``fused/ple._project``, kept by ``ple_row.body_from_full_row``) are two ttnn matmul programs
on the replicated BF16 embedding tile: the key's on 80 cores (53 µs of kernel time in the step's profile, its 13.1 MB a chip of
BF16 weight at about 250 GB/s), the value's on 20 cores (36 µs, 3.3 MB).  Here one launch of the lm_head op
(``b1/fused_ops/lm_head``, its several-outputs writer) reads both weights at bank bandwidth on the route's forty streamers and
writes both rows:

- the weights: DRAM width-sharded copies of today's resident key and value (read back and uploaded once at install, in today's
  column order a chip; 16.4 MB a chip beside today's, which stay for the other paths).  The key's 80 tiles a chip are 10 a bank,
  the value's 20 are 3 a bank (bank 6 holds 2, bank 7 none), so the groups are one tile (the largest dividing both widths) and the
  busiest bank reads 1,040 tiles, 2.13 MB.  (Four value tiles a bank would allow two-tile groups, but today's sharding helper
  refuses two workers a bank at N = 640.);
- the arithmetic: each output tile one streamer's whole product, the 80 K tiles summed straight through in fp32 DST at HiFi4,
  packed to BF16.  Today's matmuls (``ttnn.linear``'s 1D-multicast factory on these DRAM-interleaved inputs, HiFi4, fp32 DST, no
  packer L1 accumulation) keep their partials in an fp32 buffer unpacked straight to DST (``UnpackToDestFp32``), so their K blocks
  sum exactly as one pass does: the same bits is the expectation, checked on the chips (``QWEN38_PLE_PROJ_CHECK``);
- the outputs: persistent BF16 rows allocated zeroed at install, [1, 1, 1, 2560] and [1, 1, 1, 640] a chip, sharded on dim 3 as
  today's outputs are.  The op writes rows 0 and 1 of each tile (row 1 zeros); rows 2 to 31 stay zero.  Today's rows 1 to 31 are
  the zero rows' sums, +0.  The body never frees them (``ple_row.PROJECT``).

The activation region is OneShot's (``act_t``): the route's per-launch scratch, free between launches, as the LM head uses it.
``QWEN38_PLE_PROJ_CHECK=n``: the first n calls (untraced: the teacher-forced tokens come before the capture) also run today's two
linears on the same input and print PLEPROJ lines (bit-equal elements a chip, max |diff|)."""

from __future__ import annotations

import os
import types

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent import ple_row
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm
from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm

KEY_COLUMNS = pm.RESIDUAL_WIDTH // pm.TP_SIZE  # 2,560 a chip: the four branches' local slices
VALUE_COLUMNS = pm.LOCAL_HIDDEN_SIZE  # 640 a chip


def _mapper(mesh):
    return ttnn.ShardTensor2dMesh(mesh, mesh_shape=pm.MESH_SHAPE, dims=(None, 3))


def sharded_copy(tensor, mesh, k: int, n: int):
    """A DRAM width-sharded copy of a weight sharded on dim 3 ([1, 1, k, n] a chip), in the chips' order."""

    parts = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]
    if len(parts) != pm.TP_SIZE or any(tuple(p.shape)[-2:] != (k, n) for p in parts):
        raise RuntimeError(f"expected {pm.TP_SIZE} chips of [.., {k}, {n}], got {[tuple(p.shape) for p in parts]}")
    host = torch.cat([p.reshape(1, 1, k, n) for p in parts], dim=3).contiguous()
    return ttnn.from_torch(host, dtype=tensor.dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=dm.dram_sharded_weight_memory_config(mesh, k, n),
                           mesh_mapper=_mapper(mesh))


def zero_row(mesh, n: int):
    """A persistent BF16 TILE [1, 1, 1, n] a chip, zeroed, sharded on dim 3 (today's output placement)."""

    return ttnn.from_torch(torch.zeros(1, 1, 1, n * pm.TP_SIZE, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=_mapper(mesh))


class PleProj:
    def __init__(self, model, act_t, check: int | None = None):
        self.model, self.act_t = model, act_t
        self.check = int(os.environ.get("QWEN38_PLE_PROJ_CHECK", "0")) if check is None else check
        self.calls = 0
        self._state = {}

    def install(self):
        if ple_row.PROJECT is not None:
            raise RuntimeError("a PLE projection is already installed")
        if self.act_t is None:
            raise RuntimeError("ple_proj needs a route launch's activation region")
        modules = [layer.ple for layer in self.model.layers if getattr(layer, "ple", None) is not None]
        if not modules:
            raise RuntimeError("no layer has a PLE")
        self.mesh = modules[0].weights.key.device()
        self.geo = bench.geometry(self.mesh, fl.R)
        for m in modules:
            weights = [sharded_copy(m.weights.key, self.mesh, pm.EMBEDDING_WIDTH, KEY_COLUMNS),
                       sharded_copy(m.weights.value, self.mesh, pm.EMBEDDING_WIDTH, VALUE_COLUMNS)]
            self._state[id(m)] = types.SimpleNamespace(weights=weights, outputs=[zero_row(self.mesh, KEY_COLUMNS), zero_row(self.mesh, VALUE_COLUMNS)])
        ple_row.PROJECT = self.project
        return self

    def uninstall(self):
        if ple_row.PROJECT == self.project:
            ple_row.PROJECT = None

    def parts(self, module, full_embedding):
        s = self._state[id(module)]
        return op.parts(self.mesh, self.geo, s.weights, full_embedding, mode="logits", outputs=s.outputs,
                        act=int(self.act_t.buffer_address()), go_off=fl.ACT["ACT_GO"], columns=(KEY_COLUMNS, VALUE_COLUMNS))

    def project(self, module, full_embedding):
        s = self._state[id(module)]
        p = self.parts(module, full_embedding)
        ttnn.generic_op(p.tensors + [self.act_t], op.program(p))
        self.calls += 1
        if self.calls <= self.check:
            self._compare(module, full_embedding, s)
        return s.outputs[0], s.outputs[1]

    def _compare(self, module, full_embedding, s):
        today = [ttnn.linear(full_embedding, w, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=module.compute_config)
                 for w in (module.weights.key, module.weights.value)]
        for name, mine, theirs in zip(("key", "value"), s.outputs, today):
            for chip, (x, y) in enumerate(zip(ttnn.get_device_tensors(mine), ttnn.get_device_tensors(theirs))):
                a, b = ttnn.to_torch(x).reshape(-1), ttnn.to_torch(y).reshape(-1)
                same = int((a.view(torch.int16) == b.view(torch.int16)).sum())
                diff = float((a.float() - b.float()).abs().max())
                print(f"PLEPROJ call {self.calls} {name} chip {chip}: {same}/{a.numel()} bit-equal, max |diff| {diff:.6g}", flush=True)
            ttnn.deallocate(theirs)
