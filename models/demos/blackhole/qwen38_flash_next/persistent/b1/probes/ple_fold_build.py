# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Build the PLE's folded-gather programs (``ttnn/fused/ple``: ``stats_gather``, and ``normalize_gather`` where the tree
has it) on the mock cluster (nothing runs) on tensors of the step's shapes, and report each new kernel's code size a RISC
and the circular buffers a core kind holds.

  bin/offchip LANE py models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/ple_fold_build.py

The NoC map is the chips' as read on 2026-12-17 (``bench.mock_noc_map``: the probe program cannot run on the mock)."""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import lm_build
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold as gf
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read as gr
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

CODE_BUDGET = 69 * 1024  # the kernel-config buffer of a core, all RISCs (BUILDER-NOTES.md)


def kernel_dirs() -> set[str]:
    root = os.environ["TT_METAL_CACHE"]
    return {d for d in glob.glob(f"{root}/tt-metal-cache*/kernels/*/*") if os.path.isdir(d)}


def sizes(dirs) -> dict:
    """{kernel/hash: {risc: bytes}} over the hash directories a build wrote."""

    out = {}
    for d in sorted(dirs):
        for risc in lm_build.RISCS:
            elf = Path(d) / risc / f"{risc}.elf"
            if elf.is_file():
                out.setdefault(f"{Path(d).parent.name}/{Path(d).name[:8]}", {})[risc] = lm_build.elf_size(str(elf))
    return out


def main():
    if not bench.MOCK:
        sys.exit("ple_fold_build builds on the mock cluster only (TT_METAL_MOCK_CLUSTER_DESC_PATH)")
    mesh = bench.open_mesh()
    ok = True
    try:
        grid = mesh.compute_with_storage_grid_size()
        gr._NOC_MAPS[id(mesh)] = bench.mock_noc_map((int(grid.x), int(grid.y)))
        ple.fold_prepare(mesh)
        line = gf.line(mesh)
        print(f"PLEFOLD line: {line.links} fabric links between neighbours; semaphores "
              f"{ {p: [hex(a) for a in gf.line_semaphores(mesh).pair(p)] for p in gf.PHASES} }", flush=True)
        block = lambda dtype=ple.BF16, width=ple.LOCAL_HIDDEN: fp.allocate((1, 1, ple.BRANCHES, width), dtype, ttnn.TILE_LAYOUT, mesh)
        key, query, weight_k, weight_q = block(), block(), block(ple.FP32), block(ple.FP32)
        builds = [
            ("stats_gather, one block (the conv norm)", lambda: ple.stats_gather(key)),
            ("stats_gather, key and query paired", lambda: ple.stats_gather(key, query=query)),
            ("stats_gather, paired on one link", lambda: ple.stats_gather(key, query=query, links=1)),
        ]
        if hasattr(ple, "normalize_gather"):
            stats = block(width=2 * ple.STATS_TILES * fp.TILE)
            builds += [
                ("normalize_gather, key and query paired", lambda: ple.normalize_gather(key, stats, weight_k, query=query, query_weight=weight_q)),
                ("normalize_gather, paired on one link", lambda: ple.normalize_gather(key, stats, weight_k, query=query, query_weight=weight_q, links=1)),
            ]
        for label, build in builds:
            before = kernel_dirs()
            try:
                out = build()
                ttnn.synchronize_device(mesh)
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"PLEFOLD {label}: FAILED {type(e).__name__}: {str(e)[:3000]}", flush=True)
                continue
            print(f"PLEFOLD {label}: built, output {tuple(out.shape)} {out.dtype}", flush=True)
            for kernel, by_risc in sizes(kernel_dirs() - before).items():
                total = sum(by_risc.values())
                print(f"PLEFOLD   new kernel {kernel}: " + ", ".join(f"{r} {v}" for r, v in by_risc.items()) + f"; {total} bytes", flush=True)
                ok &= total <= CODE_BUDGET
            ttnn.deallocate(out)
        T16, T32, W = ple.TILE_BF16, ple.TILE_FP32, ple.LOCAL_TILES
        print(f"PLEFOLD buffers a core: stats core {W * T16 + T32 + W * T32 + T16} B + scratch {T16} to {2 * T16} B; its transport "
              f"cores {T16} to {2 * T16} B", flush=True)
        if hasattr(ple, "normalize_gather"):
            norm = W * T16 + ple.STATS_TILES * T16 + T32 + T16 + W * T32 + 2 * T32 + W * T32 + W * T16
            print(f"PLEFOLD buffers a core: normalize core {norm} B + scratch {W * T16} (two links) or {2 * W * T16} B (one); its "
                  f"transport cores the same scratch", flush=True)
        print(f"PLEFOLD {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 1
    finally:
        bench.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
