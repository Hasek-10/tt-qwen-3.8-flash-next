# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A small fused-kernel builder for blocks in tt-metal's DeepSeek B1 unified-kernel format (``unified_kernels/*.hpp``).

Nothing here knows about Flash-Next: a fused op (``fused_ops/<name>/op.py``) hands it the blocks' arguments, and the model's
schedule decides when the op runs.  Kept apart so that it can be lifted out as it is.

  * ``fuse_runtime_args``: several blocks' per-core runtime args as one kernel's.  A core's arguments are a header (the first
    index of blocks 1..n-1), then each block's own arguments in turn; a block reads its own through ``pd_blocks::Args{first}``,
    so its indices are the ones it has when it runs alone.
  * ``unified_kernel``: one B1 unified kernel (NCRISC, BRISC and TRISC from one source) on a core set.
  * ``Ids``: buffer indices and semaphore ids handed out by name, so two blocks never get the same one by accident.
  * ``compute_config``: a TRISC configuration, with exact fp32 unpacking to DST for chosen buffers.
  * ``rectangle``: n free cores as one rectangle, so the dispatcher sends a block's binaries once instead of once a core.
"""

from __future__ import annotations

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

RISCS = ("ncrisc", "brisc", "trisc")


def fuse_runtime_args(parts) -> dict:
    """``parts``: one dict a block, RISC -> [(CoreCoord, args)], in the order the kernel runs the blocks.
    -> RISC -> [(CoreCoord, args)] for the fused kernel."""

    out = {}
    for risc in RISCS:
        by_core, order = {}, []
        for k, part in enumerate(parts):
            for core, args in part.get(risc, ()):
                key = (core.x, core.y)
                if key not in by_core:
                    by_core[key] = [[] for _ in parts]
                    order.append(core)
                if by_core[key][k]:
                    raise ValueError(f"block {k} gives core {key} two argument lists on {risc}")
                by_core[key][k] = [int(v) for v in args]
        rows = []
        for core in order:
            chunks = by_core[(core.x, core.y)]
            at, heads = len(parts) - 1, []
            for chunk in chunks[:-1]:
                at += len(chunk)
                heads.append(at)
            rows.append((core, heads + [v for chunk in chunks for v in chunk]))
        out[risc] = rows
    return out


def unified_kernel(source, cores: ttnn.CoreRangeSet, runtime_args: dict, named: dict, positional: dict | None = None,
                   compute_config: ttnn.ComputeConfigDescriptor | None = None, defines=()) -> list:
    """The three kernel descriptors of one B1 unified kernel.  ``named``: RISC -> {name: value} (the blocks' CT args);
    ``positional``: RISC -> [values] (e.g. a tensor accessor's args); ``runtime_args``: as ``fuse_runtime_args`` gives them."""

    positional = positional or {}
    descriptor = UnifiedKernelDescriptor(
        kernel_source=str(source),
        core_ranges=cores,
        ncrisc_compile_time_args=[int(v) for v in positional.get("ncrisc", ())],
        brisc_compile_time_args=[int(v) for v in positional.get("brisc", ())],
        trisc_compile_time_args=[int(v) for v in positional.get("trisc", ())],
        ncrisc_named_compile_time_args=[(str(k), int(v)) for k, v in named.get("ncrisc", {}).items()],
        brisc_named_compile_time_args=[(str(k), int(v)) for k, v in named.get("brisc", {}).items()],
        trisc_named_compile_time_args=[(str(k), int(v)) for k, v in named.get("trisc", {}).items()],
        trisc_compute_config=compute_config,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=runtime_args.get("ncrisc", []), brisc_args=runtime_args.get("brisc", []), trisc_args=runtime_args.get("trisc", [])),
        defines=list(defines),
    )
    return descriptor.get_kernel_descriptors().kernels


class Ids:
    """Hands out ids by name: ``take("qsa.k")`` gives the next free one, ``share("f", ...)`` one id for several names."""

    def __init__(self, limit: int, first: int = 0):
        self.limit, self.next, self.by_name = limit, first, {}

    def take(self, name: str) -> int:
        if name in self.by_name:
            raise ValueError(f"{name} already has id {self.by_name[name]}")
        if self.next >= self.limit:
            raise RuntimeError(f"no id left for {name} (limit {self.limit})")
        self.by_name[name] = self.next
        self.next += 1
        return self.by_name[name]

    def range(self, name: str, n: int) -> int:
        first = self.take(name)
        for k in range(1, n):
            self.take(f"{name}+{k}")
        return first

    def __getitem__(self, name: str) -> int:
        return self.by_name[name]


CB_COUNT = 64  # NUM_CIRCULAR_BUFFERS, the largest over architectures: the JIT wants unpack_to_dest_mode at least this long


def compute_config(fidelity=ttnn.MathFidelity.HiFi4, *, fp32_dest: bool = False, approx: bool = False, full_sync: bool = False,
                   unpack_fp32=()) -> ttnn.ComputeConfigDescriptor:
    """``unpack_fp32``: buffer indices that the unpacker moves to DST as exact fp32 (the others keep the default)."""

    config = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, math_approx_mode=approx, fp32_dest_acc_en=fp32_dest, dst_full_sync_en=full_sync)
    if unpack_fp32:
        modes = [ttnn.UnpackToDestMode.Default] * CB_COUNT
        for cb in unpack_fp32:
            modes[int(cb)] = ttnn.UnpackToDestMode.UnpackToDestFp32
        vector = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None)
        config.unpack_to_dest_mode = vector(modes) if vector else modes
    return config


def rectangle(free, n: int) -> list[tuple[int, int]]:
    """``n`` cores of ``free`` ((x, y) logical) that fill one rectangle, the squarest first, in row order; raises if none does."""

    free = set(map(tuple, free))
    shapes = sorted(((w, n // w) for w in range(1, n + 1) if n % w == 0), key=lambda s: abs(s[0] - s[1]))
    for w, h in shapes:
        for y0 in range(min(y for _, y in free), max(y for _, y in free) - h + 2):
            for x0 in range(min(x for x, _ in free), max(x for x, _ in free) - w + 2):
                cells = [(x, y) for y in range(y0, y0 + h) for x in range(x0, x0 + w)]
                if all(c in free for c in cells):
                    return cells
    raise RuntimeError(f"no rectangle of {n} free cores")


def core_set(cores) -> ttnn.CoreRangeSet:
    """Cores ((x, y) logical) as one range when they fill a rectangle, else one range a core."""

    cores = sorted(set(map(tuple, cores)))
    xs, ys = sorted({x for x, _ in cores}), sorted({y for _, y in cores})
    if len(cores) == len(xs) * len(ys):
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(xs[0], ys[0]), ttnn.CoreCoord(xs[-1], ys[-1]))])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
