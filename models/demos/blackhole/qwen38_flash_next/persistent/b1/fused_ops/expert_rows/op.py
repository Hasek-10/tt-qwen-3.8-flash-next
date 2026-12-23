# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""expert_rows, a fused op in the DeepSeek B1 format: the routed experts of a block of rows (a prefill chunk) on the persistent
decode's quarter-expert banks, one launch a chip, every worker core running the ExpertRows block
(``unified_kernels/expert_rows.hpp``).

It is a drop-in for ``moe_compute``'s local combine in the chunked prefill: for every (row r, top-k slot k) it writes the chip's
share of the routed expert's output, unweighted, into row k R + r of a ROW_MAJOR bf16 [10 R, 2560] buffer.  The four chips' shares
sum to the expert's output, so the caller's weighted reduce (with every expert owned by every chip) and its reduce-scatter complete
it.  The op knows nothing of the schedule: ``program`` takes the tensors; ``persistent/serving/prefill.py`` decides when it runs.
``reference.py`` is what it computes, in torch."""

from __future__ import annotations

import math
import types
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = Path(__file__).resolve().parent / "kernels"
KERNEL = KDIR / "expert_rows_kernel.cpp"
TOP_K, HIDDEN, EXPERTS = 10, 2560, 512
K_CHUNK, K_TILES, N_TILES, GATE = 20, 80, 10, 5
W_TILE, TILE_BF16, TILE_FP32 = 576, 2048, 4096
CTL_WORDS, GROUP = 34, 32
FIDELITY = ttnn.MathFidelity.HiFi3  # the decode's expert fidelity (--expert-fidelity HiFi3)


def ids() -> types.SimpleNamespace:
    cb = builder.Ids(32)
    return types.SimpleNamespace(**{k: cb.take(k) for k in ("xr", "xt", "w", "h", "act", "yr", "ctlc", "ctlw", "scr")})


def worker_cores(mesh, avoid=()) -> list[tuple[int, int]]:
    """Every worker core of a chip's compute grid but ``avoid``."""

    grid = mesh.compute_with_storage_grid_size()
    avoid = set(map(tuple, avoid))
    return [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in avoid]


def l1_bytes(rows: int) -> int:
    """A core's circular buffers, in bytes (the indices' scratch grows with the rows)."""

    return (K_CHUNK * TILE_BF16 + K_TILES * TILE_BF16 + 2 * K_CHUNK * W_TILE + N_TILES * TILE_FP32 + GATE * TILE_BF16 + 4 * TILE_BF16
            + 32 + 4 * 256 + scratch_bytes(rows))


IDX_SLOT = 64  # a row of ten indices in its own 64-byte slot of the scratch (expert_rows.hpp)


def idx_bytes(rows: int) -> int:
    return rows * IDX_SLOT


def scratch_bytes(rows: int) -> int:
    return ((idx_bytes(rows) + 63) // 64) * 64 + rows * TOP_K * 4 + 2 * EXPERTS * 4 + 64


def check(x, indices, banks, out, rows: int):
    if x.layout != ttnn.ROW_MAJOR_LAYOUT or x.dtype != ttnn.bfloat16 or tuple(x.shape)[-1] != HIDDEN:
        raise ValueError(f"x must be ROW_MAJOR bf16 rows of {HIDDEN}, got {x.layout} {x.dtype} {tuple(x.shape)}")
    if x.memory_config().buffer_type != ttnn.BufferType.DRAM or x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("x must be DRAM interleaved (a page a row)")
    shape = tuple(int(v) for v in indices.shape)
    if indices.layout != ttnn.ROW_MAJOR_LAYOUT or indices.dtype != ttnn.uint16 or shape[-1] != TOP_K or math.prod(shape) != rows * TOP_K:
        raise ValueError(f"indices must be ROW_MAJOR uint16, {rows} rows of {TOP_K}, got {indices.layout} {indices.dtype} {shape}")
    mc = indices.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("indices must be DRAM interleaved (a page a row)")
    if out.layout != ttnn.ROW_MAJOR_LAYOUT or out.dtype != ttnn.bfloat16:
        raise ValueError("out must be ROW_MAJOR bf16")
    shape = tuple(int(v) for v in out.shape)
    if shape[-1] != HIDDEN or (shape[-2] * (shape[-3] if len(shape) > 2 else 1)) != TOP_K * rows:
        raise ValueError(f"out must hold {TOP_K} x {rows} rows of {HIDDEN}, got {shape}")
    mc = banks.memory_config()
    if banks.dtype != ttnn.bfloat4_b or mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        raise ValueError("banks must be the layer's bfp4 quarter-expert banks, DRAM width-sharded (layer.bank_config)")


def program(x, indices, banks, out, rows: int, cores) -> ttnn.MeshProgramDescriptor:
    """One launch: the same program on every chip (each chip's banks hold its own quarter).  ``cores``: (x, y) worker cores."""

    check(x, indices, banks, out, rows)
    i = ids()
    cs = builder.core_set(cores)
    coords = [ttnn.CoreCoord(*c) for c in cores]
    n = len(coords)
    cbs = [
        fp.cb_descriptor(i.xr, ttnn.bfloat16, TILE_BF16, K_CHUNK, cs),
        fp.cb_descriptor(i.xt, ttnn.bfloat16, TILE_BF16, K_TILES, cs),
        fp.cb_descriptor(i.w, ttnn.bfloat4_b, W_TILE, 2 * K_CHUNK, cs),
        fp.cb_descriptor(i.h, ttnn.float32, TILE_FP32, N_TILES, cs),
        fp.cb_descriptor(i.act, ttnn.bfloat16, TILE_BF16, GATE, cs),
        fp.cb_descriptor(i.yr, ttnn.bfloat16, TILE_BF16, 4, cs),
        fp.cb_descriptor(i.ctlc, ttnn.uint32, 32, 1, cs),
        fp.cb_descriptor(i.ctlw, ttnn.uint32, 256, 4, cs),
        fp.cb_descriptor(i.scr, ttnn.uint32, scratch_bytes(rows), 1, cs),
    ]
    named = {
        "ncrisc": {"xr_cb": i.xr, "w_cb": i.w, "ctlc_cb": i.ctlc, "ctlw_cb": i.ctlw, "scr_cb": i.scr, "idx_bytes": idx_bytes(rows), "balanced_groups": 1},
        "brisc": {"yr_cb": i.yr, "ctlw_cb": i.ctlw},
        "trisc": {"xr_cb": i.xr, "xt_cb": i.xt, "w_cb": i.w, "h_cb": i.h, "act_cb": i.act, "yr_cb": i.yr, "ctlc_cb": i.ctlc},
    }
    positional = {"ncrisc": fp.accessor_args(x) + fp.accessor_args(indices), "brisc": fp.accessor_args(out)}
    rt = {
        "ncrisc": [(c, [k, n, rows, x.buffer_address(), indices.buffer_address(), banks.buffer_address()]) for k, c in enumerate(coords)],
        "brisc": [(c, [rows, out.buffer_address()]) for c in coords],
        "trisc": [(c, []) for c in coords],
    }
    config = builder.compute_config(FIDELITY, fp32_dest=True, unpack_fp32=[i.h])
    kernels = builder.unified_kernel(KERNEL, cs, rt, named, positional, config)
    desc = ttnn.MeshProgramDescriptor()
    for coordinate, _ in gr_fold.line(x.device()).ranks():
        desc[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=list(cbs))
    return desc


def run(x, indices, banks, out, rows: int, cores):
    """``out`` in place."""

    ttnn.generic_op([x, indices, banks, out], program(x, indices, banks, out, rows, cores))
    return out
