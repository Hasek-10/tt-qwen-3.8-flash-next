"""Stage 3's layer table: a program that stays loaded across the 48 layers takes each layer's runtime arguments from a DRAM table
instead of the runtime-argument area, which is filled once a launch and holds at most 341 words a kernel and core
(tt_metal/api/tt-metalium/kernel_types.hpp ``max_runtime_args``; the route hub alone needs 17 words a layer, 799 for 47 layers).

Layout.  One table a chip (the values differ by rank), in DRAM, one page a layer: page l holds layer l's arguments of every
(core, RISC) that has any, each in a *section* at the same word offset in every page.  A section is a count word and the
arguments, padded to 16 words (64 bytes: a DRAM read lands only at its source's low six address bits, and a NoC read of a
64-byte-aligned piece is one burst).  A section's size is the largest the (core, RISC) needs over the layers.

Who reads it, and when (STAGE3.md has the protocol): each core's NCRISC reads its sections of page l + 1 into the other of two
L1 slots while layer l runs, after its first wait of layer l, and raises an L1 flag word once the read barrier has passed; its
BRISC and TRISCs wait for the flag before their first argument of layer l + 1.  A block then reads its arguments through
``pd_blocks::Args{base, slot}`` (b1/proposals/args_l1_page.patch): word base + i of the slot after the count word.

``pack`` and ``unpack`` are pure numpy (no device): the CPU round trip is test_stage3.py's.  ``launch_args`` turns a launch's kernel
descriptors (ttnn objects, built on the mock mesh or a device) into the ``{risc: [(core, args)]}`` form ``pack`` takes.
"""

from __future__ import annotations

import dataclasses

import numpy as np

ALIGN_WORDS = 16  # 64 bytes
RISCS = ("ncrisc", "brisc", "trisc")


@dataclasses.dataclass(frozen=True)
class Layout:
    sections: dict  # (core (x, y), risc) -> (offset in words from the page's start, capacity in words, the count word included)
    page_words: int
    layers: int

    @property
    def page_bytes(self) -> int:
        return 4 * self.page_words

    def section(self, core, risc) -> tuple[int, int]:
        return self.sections[(tuple(core), risc)]

    def address(self, table_base: int, layer: int, core, risc) -> int:
        """The byte address of a section in a table laid out page after page from ``table_base`` (a contiguous buffer; with an
        interleaved DRAM tensor of one page a layer, the page's NoC address plus ``4 * offset``)."""

        off, _ = self.section(core, risc)
        return table_base + layer * self.page_bytes + 4 * off


def _key(core) -> tuple:
    return (int(core[0]), int(core[1])) if isinstance(core, (tuple, list)) else (int(core.x), int(core.y))


def _round(n: int) -> int:
    return -(-n // ALIGN_WORDS) * ALIGN_WORDS


def layout(launches) -> Layout:
    """``launches``: one entry a layer, each ``{risc: [(core, [args])]}`` (``builder.fuse_runtime_args``'s form).  A (core, RISC)
    gets a section if any layer gives it arguments; sections in first-seen order (RISC order, then core order)."""

    need, order = {}, []
    for launch in launches:
        for risc in RISCS:
            for core, args in launch.get(risc, ()):
                k = (_key(core), risc)
                if k not in need:
                    need[k] = 0
                    order.append(k)
                need[k] = max(need[k], 1 + len(args))
    sections, at = {}, 0
    for k in order:
        cap = _round(need[k])
        sections[k] = (at, cap)
        at += cap
    return Layout(sections, max(at, ALIGN_WORDS), len(launches))


def pack(launches, lay: Layout | None = None) -> tuple[np.ndarray, Layout]:
    """-> (uint32 [layers, page_words], layout).  Values must fit 32 bits."""

    lay = lay or layout(launches)
    if lay.layers != len(launches):
        raise ValueError(f"the layout is for {lay.layers} layers, not {len(launches)}")
    out = np.zeros((len(launches), lay.page_words), np.uint32)
    for l, launch in enumerate(launches):
        seen = set()
        for risc in RISCS:
            for core, args in launch.get(risc, ()):
                k = (_key(core), risc)
                if k in seen:
                    raise ValueError(f"layer {l}: two argument lists for {k}")
                seen.add(k)
                off, cap = lay.sections[k]
                if 1 + len(args) > cap:
                    raise ValueError(f"layer {l}: {k} has {len(args)} args, its section {cap - 1}")
                vals = [int(v) for v in args]
                if any(v < 0 or v >= 1 << 32 for v in vals):
                    raise ValueError(f"layer {l}: {k} has an argument outside 32 bits")
                out[l, off] = len(vals)
                out[l, off + 1: off + 1 + len(vals)] = vals
    return out, lay


def unpack(table: np.ndarray, lay: Layout) -> list[dict]:
    """The inverse of ``pack``: a (core, RISC) whose count word is 0 in a layer had no arguments there (it is left out)."""

    out = []
    for l in range(table.shape[0]):
        launch = {}
        for (core, risc), (off, cap) in lay.sections.items():
            n = int(table[l, off])
            if n == 0:
                continue
            if n > cap - 1:
                raise ValueError(f"layer {l}: {core} {risc} count {n} past its section")
            launch.setdefault(risc, []).append((core, [int(v) for v in table[l, off + 1: off + 1 + n]]))
        out.append(launch)
    return out


def same(a: list[dict], b: list[dict]) -> bool:
    """Two launch lists equal up to the order of cores (and with empty argument lists dropped)."""

    def norm(launch):
        return {risc: sorted((_key(c), list(map(int, args))) for c, args in launch.get(risc, ()) if len(args)) for risc in RISCS}

    return len(a) == len(b) and all(norm(x) == norm(y) for x, y in zip(a, b))


def launch_args(kernels, risc_of) -> dict:
    """A launch's kernel descriptors -> ``{risc: [(core, args)]}``.  ``risc_of(kernel)``: "ncrisc", "brisc" or "trisc" (the
    caller knows its kernels).  Reads every core of each kernel's core ranges through ``runtime_args[x][y]``."""

    out = {}
    for kd in kernels:
        risc = risc_of(kd)
        for r in kd.core_ranges.ranges():
            for x in range(r.start.x, r.end.x + 1):
                for y in range(r.start.y, r.end.y + 1):
                    args = [int(v) for v in kd.runtime_args[x][y]]
                    if args:
                        out.setdefault(risc, []).append(((x, y), args))
    return out
