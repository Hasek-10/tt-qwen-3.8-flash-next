# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Build the PLE projection launch (the lm_head op with two outputs, ``persistent/ple_proj.py``) on the mock cluster (nothing
runs) in ple_proj's layouts, and report the kernels' code size and the plan (group, reads a core, busiest bank).

  bin/offchip LANE py models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/ple_build.py

The weights, embedding and outputs are allocated without data, in the layouts ``ple_proj`` gives them: the key and value DRAM
width-sharded (``dram_sharded_weight_memory_config``, one worker a bank), the outputs zeroed persistent rows
sharded on dim 3 (``ple_proj.zero_row``, whose placement is checked against today's contract)."""

from __future__ import annotations

import sys

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent import ple_proj
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import lm_build
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm
from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp


def main():
    if not bench.MOCK:
        sys.exit("ple_build builds on the mock cluster only (TT_METAL_MOCK_CLUSTER_DESC_PATH)")
    for d in lm_build.kernel_dirs():
        import subprocess

        subprocess.run(["rm", "-rf", d], check=True)
    mesh = bench.open_mesh()
    ok = True
    try:
        geo = bench.geometry(mesh, fl.R)
        hidden = fp.allocate([1, 1, 1, pm.EMBEDDING_WIDTH], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
        outputs = [ple_proj.zero_row(mesh, ple_proj.KEY_COLUMNS), ple_proj.zero_row(mesh, ple_proj.VALUE_COLUMNS)]
        for t in outputs:
            print(f"PLEBUILD output {tuple(t.shape)} a chip, topology {t.tensor_topology()}", flush=True)
        act_t = fl.sharded_l1(mesh, geo.streamers, fl.ACT_BYTES)
        for workers in (1,):
            before = lm_build.kernel_dirs()
            weights = [fp.allocate([1, 1, pm.EMBEDDING_WIDTH, ple_proj.KEY_COLUMNS], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                   dm.dram_sharded_weight_memory_config(mesh, pm.EMBEDDING_WIDTH, ple_proj.KEY_COLUMNS)),
                       fp.allocate([1, 1, pm.EMBEDDING_WIDTH, ple_proj.VALUE_COLUMNS], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                   dm.dram_sharded_weight_memory_config(mesh, pm.EMBEDDING_WIDTH, ple_proj.VALUE_COLUMNS))]
            p = op.parts(mesh, geo, weights, hidden, mode="logits", outputs=outputs, act=int(act_t.buffer_address()), go_off=fl.ACT["ACT_GO"],
                         columns=(ple_proj.KEY_COLUMNS, ple_proj.VALUE_COLUMNS))
            cb = op.check(p)
            try:
                ttnn.generic_op(p.tensors + [act_t], op.program(p))
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"PLEBUILD workers {workers}: FAILED {type(e).__name__}: {str(e)[:2000]}", flush=True)
                continue
            plan = p.plan
            reads = [plan.reads(b, r) for b, r, _ in plan.cores()]
            print(f"PLEBUILD workers {workers}: shard widths {[op.shard_tiles(t) for t in weights]} tiles, group {plan.group}, pages {plan.pages}, "
                  f"reads a core {min(reads)}..{max(reads)}, busiest bank {max(plan.bank_bytes(b, p.f_tile) for b in range(plan.banks)) / 1e6:.2f} MB, "
                  f"streamer buffers {cb['streamer']} B, hub {cb['hub']} B", flush=True)
            for kernel, by_risc in lm_build.sizes(lm_build.kernel_dirs() - before).items():
                total = sum(by_risc.values())
                print(f"PLEBUILD workers {workers}: {kernel} code " + ", ".join(f"{r} {v}" for r, v in by_risc.items())
                      + f"; core total {total} bytes", flush=True)
                ok &= total <= op.CODE_BUDGET
            for t in weights:
                ttnn.deallocate(t)
        print(f"PLEBUILD {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 1
    finally:
        bench.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
