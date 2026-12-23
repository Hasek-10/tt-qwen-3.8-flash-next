"""The kernel-config ring a program takes on the Tensix cores, as tt-metal lays it out and checks it.

tt-metal places a program's runtime arguments, semaphores, buffer configuration and kernel binaries in each worker's
kernel-config ring (``ProgramImpl::finalize_program_offsets``, tt_metal/impl/program/program.cpp, with the parts in
tt_metal/impl/program/dispatch.cpp) and refuses a program that outgrows it: "Program size (N) too large for kernel config buffer
(70656) on TENSIX".  The mock cluster builds every binary but skips that check (its ``finalize_kernel_bins`` counts no code), so
the probes run it here, from the program's descriptors and the binaries the mock built.

A kernel group is the cores that run one set of kernels.  The parts sit at offsets every kernel group shares, so each part is
the largest any kernel group needs, even when two groups need the largest of two parts:

- the runtime arguments: each kernel the most words any of its group's cores has, summed over the group's kernels, aligned to 16;
- the common runtime arguments: each kernel's words aligned to 16, summed over the group's kernels;
- the semaphores: 16 bytes an id, from 0 to the highest id any Tensix semaphore of the program has;
- the buffers' configuration: 16 bytes a local buffer index, from 0 to the highest index any buffer has, and 8 bytes a remote
  index (the programs here have no remote buffers);
- the code: each binary's loadable bytes (its ELF's PT_LOAD contents) aligned to 16, summed over the group's kernels.

Nothing here imports ttnn: the probes turn their descriptors into plain data (``Kernel``), so the arithmetic is tested on the CPU.
"""

from __future__ import annotations

import dataclasses
import struct

RING_BYTES = 69 * 1024  # the TENSIX kernel-config buffer (tt_metal/llrt/hal/tt-1xx/blackhole/bh_hal_tensix.cpp)
ALIGN = 16  # the L1 alignment of every part
LOCAL_CB_BYTES = 16  # UINT32_WORDS_PER_LOCAL_CIRCULAR_BUFFER_CONFIG words a local buffer index
SEM_BYTES = 16  # one L1 alignment a semaphore id


def align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


@dataclasses.dataclass(frozen=True)
class Kernel:
    """One kernel descriptor as plain data: a name for the report, its cores ``{(x, y)}``, its runtime-argument words a core
    (``{(x, y): n}``; a core it runs on without an entry has none), its common runtime-argument words, and its binaries'
    loadable bytes (one for a data-movement kernel, three for a compute kernel's TRISCs)."""

    name: str
    cores: frozenset
    rta: dict
    crta: int
    code: tuple


def packed_bytes(elf: str) -> int:
    """The bytes tt-metal loads for a 32-bit ELF binary (``ll_api::memory``: every PT_LOAD segment's file contents, in words)."""

    with open(elf, "rb") as f:
        b = f.read()
    if b[:4] != b"\x7fELF" or b[4] != 1 or b[5] != 1:
        raise ValueError(f"{elf}: not a 32-bit little-endian ELF")
    (phoff,) = struct.unpack_from("<I", b, 28)
    phentsize, phnum = struct.unpack_from("<HH", b, 42)
    n = 0
    for i in range(phnum):
        p_type, _, _, _, p_filesz = struct.unpack_from("<IIIII", b, phoff + i * phentsize)
        if p_type == 1:  # PT_LOAD
            n += (p_filesz + 3) // 4 * 4
    return n


def groups(kernels: list) -> dict:
    """{kernel indices: cores}: the program's kernel groups (each core's set of kernels; the cores that share one set)."""

    on = {}
    for k, kern in enumerate(kernels):
        for c in kern.cores:
            on.setdefault(c, []).append(k)
    out = {}
    for c, ks in on.items():
        out.setdefault(tuple(ks), set()).add(c)
    return out


def ring(kernels: list, sem_ids, cb_indices) -> dict:
    """The ring a program takes: {"total", "args", "common", "sems", "cbs", "code", and for the arguments and the code the kernel
    group that sets them ("args_by", "code_by": its kernels' names)}.  ``sem_ids``: the program's Tensix semaphore ids;
    ``cb_indices``: its buffers' indices (local buffers)."""

    args = common = code = 0
    args_by = code_by = ()
    for ks, cores in groups(kernels).items():
        a = align(sum(4 * max(kernels[k].rta.get(c, 0) for c in cores) for k in ks))
        m = sum(align(4 * kernels[k].crta) for k in ks)
        b = sum(align(n) for k in ks for n in kernels[k].code)
        names = tuple(kernels[k].name for k in ks)
        if a > args:
            args, args_by = a, names
        common = max(common, m)
        if b > code:
            code, code_by = b, names
    sem_ids = list(sem_ids)
    cb_indices = list(cb_indices)
    sems = SEM_BYTES * (max(sem_ids) + 1) if sem_ids else 0
    cbs = align(LOCAL_CB_BYTES * (max(cb_indices) + 1)) if cb_indices else 0
    total = args + common + sems + cbs + code
    return {"total": total, "args": args, "common": common, "sems": sems, "cbs": cbs, "code": code, "args_by": args_by,
            "code_by": code_by, "top_sem": max(sem_ids, default=None), "top_cb": max(cb_indices, default=None)}


def line(r: dict) -> str:
    """A report line's text for ``ring``'s result."""

    left = RING_BYTES - r["total"]
    return (f"{r['total']} B of the {RING_BYTES} B kernel-config buffer ({'fits, ' + str(left) + ' B left' if left >= 0 else 'DOES NOT FIT, ' + str(-left) + ' B over'}): "
            f"runtime args {r['args']} ({'+'.join(r['args_by'])}), common args {r['common']}, semaphores {r['sems']} (ids to {r['top_sem']}), "
            f"buffers {r['cbs']} (indices to {r['top_cb']}), code {r['code']} ({'+'.join(r['code_by'])})")
