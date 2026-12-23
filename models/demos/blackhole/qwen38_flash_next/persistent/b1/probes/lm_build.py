# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Build the lm_head op's program on the mock cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH; nothing runs) in each mode, and report
what the build measured: the kernels compiled, each RISC's code size (text + data of the ELF the JIT wrote) and each core
kind's L1 (the op's circular buffers, plus the L1 tensors it is handed).

  bin/offchip LANE py models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/lm_build.py [--modes logits,topk,both]

The weights, hidden state and outputs are allocated without data (their bytes do not matter to a build), with today's memory
configurations: the chunks DRAM width-sharded as ``decode_matmul.dram_sharded_weight_memory_config`` lays them out."""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as ref
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KERNELS = ("lm_head_streamer_kernel", "lm_head_hub_kernel")
RISCS = ("ncrisc", "brisc", "trisc0", "trisc1", "trisc2")


def kernel_dirs() -> set[str]:
    root = os.environ["TT_METAL_CACHE"]
    return {d for k in KERNELS for d in glob.glob(f"{root}/tt-metal-cache*/kernels/{k}/*") if os.path.isdir(d)}


def elf_size(path: str) -> int:
    tool = Path(os.environ["TT_METAL_HOME"]) / "runtime" / "sfpi" / "compiler" / "bin" / "riscv-tt-elf-size"
    out = subprocess.run([str(tool), path], check=True, capture_output=True, text=True).stdout.splitlines()
    text, data, *_ = out[1].split()
    return int(text) + int(data)


def sizes(dirs) -> dict:
    """{kernel: {risc: bytes}} over the hash directories a build wrote (one a RISC of a unified kernel)."""

    out = {}
    for d in sorted(dirs):
        kernel = Path(d).parent.name
        for risc in RISCS:
            elf = Path(d) / risc / f"{risc}.elf"
            if elf.is_file():
                out.setdefault(kernel, {})[risc] = elf_size(str(elf))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="logits,topk,both")
    ap.add_argument("--workers", type=int, default=2, help="readers a bank in today's weight layout (the serving default: 2)")
    ap.add_argument("--f-ring", type=int, default=op.F_RING, help="the ring's tiles (300: the route's bf8 ring, as a shared ring)")
    ap.add_argument("--lead", type=int, default=0, help="empty pages first (a shared ring left off a chunk boundary)")
    ap.add_argument("--block-w", type=int, default=0, help="today's K block (2 for the LM head): replay today's partials reload")
    ap.add_argument("--l1-hidden", action="store_true", help="build the direct L1 face-row reader")
    args = ap.parse_args(argv)
    if not bench.MOCK:
        sys.exit("lm_build builds on the mock cluster only (TT_METAL_MOCK_CLUSTER_DESC_PATH)")
    for d in kernel_dirs():  # this lane's own JIT cache: rebuild, so every mode's binaries are its own
        subprocess.run(["rm", "-rf", d], check=True)
    mesh = bench.open_mesh()
    try:
        geo = bench.geometry(mesh, fl.R)
        def weight_config(n):
            try:
                return dm.dram_sharded_weight_memory_config(mesh, ref.HIDDEN, n, num_workers_per_dram_bank=args.workers)
            except ValueError as e:  # a projection not qualified for two readers keeps the one-reader layout (as today)
                print(f"LMBUILD chunk {n}: {e}; one reader a bank", flush=True)
                return dm.dram_sharded_weight_memory_config(mesh, ref.HIDDEN, n)

        chunks = [fp.allocate([1, 1, ref.HIDDEN, n], ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, weight_config(n)) for n in ref.CHUNK_COLUMNS]
        hidden = fp.allocate([1, 1, 1, ref.HIDDEN], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                             ttnn.L1_MEMORY_CONFIG if args.l1_hidden else ttnn.DRAM_MEMORY_CONFIG)
        logits = fp.allocate([1, 1, 1, ref.LOCAL_VOCAB], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
        token = fp.allocate([1, 1, 1, ref.TILE], ttnn.float32, ttnn.TILE_LAYOUT, mesh)
        cand = fp.allocate([1, 1, 1, 2 * ref.RING * ref.TOPK], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)
        act_t = fl.sharded_l1(mesh, geo.streamers, fl.ACT_BYTES)  # OneShot's activation region, as the route has it
        hub_bytes = len(geo.streamers) * 8 * ref.TOPK + 64  # the lists, then the stamps
        hub_t = fl.sharded_l1(mesh, [geo.ctrl], hub_bytes)
        xchg_t = fl.sharded_l1(mesh, [geo.ctrl], ref.RING * 8 * ref.TOPK)
        xsem = ttnn.create_global_semaphore(mesh, bench.crs([geo.ctrl]), 0)
        act, hub = act_t.buffer_address(), hub_t.buffer_address()
        print(f"LMBUILD geometry: hub {geo.ctrl}, {len(geo.streamers)} streamers, {len(geo.rects)} GO rectangles; shard widths "
              f"{[op.shard_tiles(t) for t in chunks]} tiles", flush=True)
        ok = True
        for mode in args.modes.split(","):
            before = kernel_dirs()
            p = op.parts(mesh, geo, chunks, hidden, mode=mode, act=act, go_off=fl.ACT["ACT_GO"], lists=hub, xchg=xchg_t.buffer_address(),
                         xsem=int(ttnn.get_global_semaphore_address(xsem)), logits=logits, token=token, candidates=cand,
                         stamps=hub + len(geo.streamers) * 8 * ref.TOPK, f_ring=args.f_ring, lead=args.lead, block_w=args.block_w)
            cb = op.check(p)
            try:
                ttnn.generic_op(p.tensors + [act_t, hub_t, xchg_t], op.program(p))
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"LMBUILD {mode}: FAILED {type(e).__name__}: {str(e)[:2000]}", flush=True)
                continue
            built = sizes(kernel_dirs() - before)
            print(f"compiled {mode}" + (f" ring {args.f_ring} lead {args.lead}" if (args.f_ring, args.lead) != (op.F_RING, 0) else ""), flush=True)
            plan = p.plan
            print(f"LMBUILD {mode}: group {plan.group}, groups a core {min(len(g) for *_, g in plan.cores())}..{max(len(g) for *_, g in plan.cores())}, "
                  f"busiest bank {max(plan.bank_bytes(b, p.f_tile) for b in range(plan.banks)) / 1e6:.2f} MB, ring {p.f_ring} tiles, depth {p.f_depth}", flush=True)
            for kernel, by_risc in built.items():
                total = sum(by_risc.values())
                print(f"LMBUILD {mode}: {kernel} code " + ", ".join(f"{r} {v}" for r, v in by_risc.items())
                      + f"; core total {total} bytes ({total / 1024:.1f} KB of {op.CODE_BUDGET // 1024} KB)", flush=True)
                ok &= total <= op.CODE_BUDGET
            tensors_stream = fl.ACT_BYTES
            tensors_hub = hub_bytes + ref.RING * 8 * ref.TOPK
            print(f"LMBUILD {mode}: L1 streamer: buffers {cb['streamer']} B (ring {p.f_ring * p.f_tile}, act 256, out {2 * plan.group * 64}, "
                  f"stage {p.stage_bytes}) + the activation region {tensors_stream} B (OneShot's, lockstep) = {cb['streamer'] + tensors_stream} B; "
                  f"hub: buffers {cb['hub']} B (hidden grains {128 * ref.K_TILES}, image {64 * ref.K_TILES}, stage {p.hub_stage}) + lists and stamps "
                  f"{hub_bytes} B + exchange slots {ref.RING * 8 * ref.TOPK} B = {cb['hub'] + tensors_hub} B", flush=True)
        print(f"LMBUILD {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 1
    finally:
        bench.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
