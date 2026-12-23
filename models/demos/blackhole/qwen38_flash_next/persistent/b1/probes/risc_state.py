# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A Tensix core's RISCs read over the NoC while they run, for the report on a launch that does not come back.

Nothing here changes a kernel: every value is read from the host with the cores left running, so a build that hangs is read as
it is.  The Blackhole addresses (tt-exalens's functional worker map, ttexalens/hardware/blackhole):
  * 0xFFB13138, five words: the RISCs' program counters (``PC_BLOCK``).  The debug bus names each RISC's program counter as
    well (``<risc>_pc``), and the report gives both, so the block's order is checked on the chips;
  * the debug bus, control 0xFFB12054 and data 0xFFB1205C: a signal is a part of a 32-bit word (rd_sel, daisy_sel, sig_sel)
    under a mask, and tt-exalens's map names them.  The report reads each compute thread's Tensix front end
    (``tensix_frontend_t<n>_``: the instruction at the head of its queue, what stalls it) and each TRISC's PC buffer and
    mailboxes (``trisc<n>_``);
  * stream n's registers at 0xFFB40000 + 0x1000 n: word 10 counts the pages CB n has received (pushed) and word 8 the pages
    it has acknowledged (popped) in this launch (the firmware zeroes both before each launch);
  * each RISC's local memory (``LOCAL``: its stack and its globals, among them each thread's CB interfaces).
``Placer`` finds a program counter in a kernel by its code: the L1 bytes around it are found in the text of one of the
kernel's ELFs (the .xip.elf, which is what is loaded), and addr2line names the function and the line from the ELF.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

PC_BLOCK = 0xFFB13138
PC_RISCS = ("brisc", "trisc0", "trisc1", "trisc2", "ncrisc")  # the debug bus's program counters, by name
DBG_CTRL, DBG_DATA = 0xFFB12054, 0xFFB1205C
STREAM, RECEIVED, ACKED = 0xFFB40000, 10, 8
LOCAL = {"brisc": (0xFFB14000, 8192), "ncrisc": (0xFFB16000, 8192), "trisc0": (0xFFB18000, 4096), "trisc1": (0xFFB1A000, 4096),
         "trisc2": (0xFFB1C000, 4096)}
THREADS = ("unpack", "math", "pack")  # TRISC n runs thread n of the Tensix front end
# without tt-exalens: the program counters alone (its map's entries)
PC_SIGNALS = {f"{r}_pc": (1, 7, 2 * i + 1, 0x3FFFFFFF) for r, i in (("brisc", 5), ("trisc0", 6), ("trisc1", 7), ("trisc2", 8), ("ncrisc", 12))}


def signal_map() -> dict:
    """tt-exalens's Blackhole debug-bus signals, name: (rd_sel, daisy_sel, sig_sel, mask); without tt-exalens, PC_SIGNALS."""

    try:
        from ttexalens.hardware.blackhole.functional_worker_debug_bus_signals import debug_bus_signal_map
    except Exception:  # noqa: BLE001 - the program counters still name the RISCs
        return dict(PC_SIGNALS)
    return {k: (v.rd_sel, v.daisy_sel, v.sig_sel, v.mask) for k, v in debug_bus_signal_map.items()}


def thread_signals(signals: dict, n: int) -> dict:
    """The signals of compute thread n: its Tensix front end and its TRISC's (the PC buffer, the mailboxes, the MOP decoder)."""

    return {k: v for k, v in signals.items() if k.startswith((f"tensix_frontend_t{n}_", f"trisc{n}_"))}


def opcodes(home: str | Path) -> dict:
    """The Tensix opcodes by number (ckernel_ops.h's TT_OP_<name>)."""

    text = (Path(home) / "tt_metal/tt-llk/tt_llk_blackhole/common/inc/ckernel_ops.h").read_text()
    return {int(v, 16): k for k, v in re.findall(r"#define TT_OP_(\w+)(?:\([^)]*\))?[\s\\]*TT_OP\([\s\\]*0x([0-9a-fA-F]+)", text)}


def decode(signals: dict, words: dict) -> dict:
    """Each signal's value from the words read ((rd_sel, daisy_sel, sig_sel): word), shifted down to its mask's first bit."""

    out = {}
    for name, (r, d, s, mask) in signals.items():
        if (r, d, s) in words and mask:
            out[name] = (words[(r, d, s)] & mask) >> ((mask & -mask).bit_length() - 1)
    return out


def head_instruction(values: dict, n: int) -> int:
    """The instruction at the head of thread n's queue: thread_inst/0 holds its low 24 bits, thread_inst/1 its opcode."""

    lo, hi = values.get(f"tensix_frontend_t{n}_thread_inst/0"), values.get(f"tensix_frontend_t{n}_thread_inst/1")
    return -1 if lo is None or hi is None else (hi << 24) | lo


class Core:
    """One core over the NoC: rd(addr) a word, wr(addr, word) a word (the debug bus's control), read(addr, n) bytes of L1."""

    def __init__(self, rd, wr, read):
        self.rd, self.wr, self.read = rd, wr, read

    def signal(self, r: int, d: int, s: int) -> int:
        """One debug-bus word (tt-exalens's read: the selection and the enable bit to the control register, then the data)."""

        self.wr(DBG_CTRL, (1 << 29) | (r << 25) | (d << 16) | s)
        return self.rd(DBG_DATA)

    def pcs(self, samples: int = 8) -> list[list[int]]:
        """The program counters, sampled: each sample the five RISCs' on the debug bus (PC_RISCS' order) and then PC_BLOCK's five
        words.  A RISC that waits in a loop shows the loop's addresses, a stalled one a single address."""

        out = []
        for _ in range(samples):
            row = []
            for r in PC_RISCS:
                rd, d, s, mask = PC_SIGNALS[f"{r}_pc"]
                pc = self.signal(rd, d, s) & mask
                row.append(pc | 0x80000000 if r == "ncrisc" and pc & 0xF0000000 == 0x70000000 else pc)  # tt-exalens's get_pc
            out.append(row + [self.rd(PC_BLOCK + 4 * i) for i in range(5)])
        return out

    def words(self, signals: dict) -> dict:
        """The debug-bus words that hold these signals, each read once."""

        out = {}
        for r, d, s, _ in signals.values():
            if (r, d, s) not in out:
                out[(r, d, s)] = self.signal(r, d, s)
        return out

    def cbs(self, n: int = 32) -> list[tuple[int, int]]:
        """(received, acknowledged) of CBs 0 .. n - 1."""

        return [(self.rd(STREAM + 0x1000 * cb + 4 * RECEIVED), self.rd(STREAM + 0x1000 * cb + 4 * ACKED)) for cb in range(n)]

    def local(self) -> dict:
        """Each RISC's local memory, a word at a time (a RISC whose memory cannot be read is left out)."""

        out = {}
        for r, (a, size) in LOCAL.items():
            try:
                out[r] = b"".join(self.rd(a + i).to_bytes(4, "little") for i in range(0, size, 4))
            except Exception:  # noqa: BLE001 - the rest of the report stands
                pass
        return out


class Placer:
    """Program counters to code: the L1 bytes around a PC are found once in the text of a kernel's ELF for that RISC (``dirs``:
    the kernel's build directories, newest first), and addr2line names the function and line of the ELF address."""

    WINDOWS = ((-32, 32), (0, 16), (-16, 0), (4, 20), (-24, -8))  # around the PC: a relocated word in one, another may match

    DIRS = 64  # the newest builds tried (each costs an objcopy and a readelf the first time)

    def __init__(self, dirs, tools: str | Path, firmware=()):
        self.dirs = sorted((d for d in dirs if os.path.isdir(d)), key=os.path.getmtime, reverse=True)[: self.DIRS]
        self.tools = Path(tools)
        self.firmware = [d for d in firmware if os.path.isdir(d)]  # firmware/<risc>/<risc>.elf, linked where it runs
        self.texts: dict[str, tuple[bytes, int]] = {}

    def text(self, xip: str) -> tuple[bytes, int]:
        """An ELF's .text bytes and address."""

        if xip not in self.texts:
            with tempfile.NamedTemporaryFile() as f:
                subprocess.run([str(self.tools / "riscv-tt-elf-objcopy"), "-O", "binary", "-j", ".text", xip, f.name], check=True,
                               capture_output=True)
                data = Path(f.name).read_bytes()
            sections = subprocess.run([str(self.tools / "riscv-tt-elf-readelf"), "-SW", xip], check=True, capture_output=True,
                                      text=True).stdout
            self.texts[xip] = (data, int(re.search(r"\]\s+\.text\s+PROGBITS\s+([0-9a-f]+)", sections).group(1), 16))
        return self.texts[xip]

    def lines(self, elf: str, addr: int) -> str:
        """addr2line's function and file:line at addr, the inlined chain innermost first."""

        out = subprocess.run([str(self.tools / "riscv-tt-elf-addr2line"), "-f", "-C", "-i", "-e", elf, hex(addr)], capture_output=True,
                             text=True).stdout.split("\n")
        pairs = [(out[i], out[i + 1]) for i in range(0, len(out) - 1, 2) if out[i]]
        return " < ".join(f"{fn.split('(')[0]} ({Path(at.split(' ')[0]).name})" for fn, at in pairs)

    def place(self, risc: str, pc: int, read) -> tuple[int, str, str] | None:
        """(the ELF address, the code there, the build directory) of pc on this RISC; None when no ELF holds the bytes."""

        for d in self.firmware:
            elf = Path(d) / risc / f"{risc}.elf"
            if elf.is_file():
                data, vaddr = self.text(str(elf))
                if vaddr <= pc < vaddr + len(data):
                    return pc, self.lines(str(elf), pc), str(d)
        base = pc & ~3
        for lo, hi in self.WINDOWS:
            try:
                window = bytes(read(base + lo, hi - lo))
            except Exception:  # noqa: BLE001 - outside L1
                return None
            for d in self.dirs:
                xip = Path(d) / risc / f"{risc}.elf.xip.elf"
                if not xip.is_file():
                    continue
                data, vaddr = self.text(str(xip))
                at = data.find(window)
                if at >= 0 and data.find(window, at + 1) < 0:
                    addr = vaddr + at - lo + (pc - base)
                    return addr, self.lines(str(Path(d) / risc / f"{risc}.elf"), addr), str(d)
        return None


def report(core: Core, placer: Placer | None, names: dict, signals: dict, ops: dict, tag: str) -> tuple[list[str], dict]:
    """The lines a core's state takes in a hang's report, and its raw values (for an npz).  ``names``: CB index to name."""

    raw, lines = {}, []
    pcs = core.pcs()
    raw["pcs"] = pcs
    words = core.words(signals)
    raw["words"] = {f"{r}:{d}:{s}": w for (r, d, s), w in words.items()}
    seen = [sorted({p[i] for p in pcs}) for i in range(10)]
    lines.append(f"{tag} program counters ({len(pcs)} samples) on the debug bus: " + ", ".join(
        f"{r} " + "/".join(f"{p:#x}" for p in seen[i]) for i, r in enumerate(PC_RISCS)) + "; 0xFFB13138's words " + ", ".join(
        "/".join(f"{p:#x}" for p in seen[5 + i]) for i in range(5)))
    if placer is not None:
        for i, r in enumerate(PC_RISCS):
            where = []
            for p in seen[i][:4]:
                hit = placer.place(r, p, core.read)
                where.append(f"{p:#x} " + (f"= {hit[0]:#x} {hit[1]}" if hit else "(no kernel or firmware ELF holds it)"))
            lines.append(f"{tag} {r}: " + "; ".join(where))
    cbs = core.cbs(max(names) + 1)
    raw["cbs"] = cbs
    lines.append(f"{tag} CBs (pages received/acknowledged this launch): " + ", ".join(
        f"{names[i]} {a}/{b}" for i, (a, b) in enumerate(cbs) if i in names))
    for n, thread in enumerate(THREADS):
        mine = decode(thread_signals(signals, n), words)
        inst = head_instruction(mine, n)
        busy = [k.removeprefix(f"tensix_frontend_t{n}_").removeprefix(f"trisc{n}_") + ("" if v == 1 else f"={v:#x}")
                for k, v in mine.items() if v and not k.endswith(("thread_inst/0", "thread_inst/1", "_pc", "gen_no", "gen_no/0", "gen_no/1"))]
        busy.sort(key=lambda k: (0 if "stall" in k else 1 if re.search("sync|sem|mailbox", k) else 2, k))
        lines.append(f"{tag} thread {n} ({thread}): head instruction {instruction(inst, ops)}; set: " + (", ".join(busy) or "none"))
    return lines, raw


def instruction(inst: int, ops: dict) -> str:
    """A Tensix instruction word as text: its opcode's name, and for the waits (SEMWAIT, STALLWAIT) their fields."""

    if inst < 0:
        return "-"
    name = ops.get(inst >> 24, "?")
    if name == "SEMWAIT":  # TT_OP_SEMWAIT(stall_res, sem_sel, wait_sem_cond)
        return f"SEMWAIT {inst:#010x} (stall_res {(inst >> 15) & 0x1FF:#x}, semaphores {(inst >> 2) & 0x1FFF:#x}, condition {inst & 3})"
    if name == "STALLWAIT":  # TT_OP_STALLWAIT(stall_res, wait_res)
        return f"STALLWAIT {inst:#010x} (stall_res {(inst >> 15) & 0x1FF:#x}, wait_res {inst & 0x7FFF:#x})"
    return f"{name} {inst:#010x}"
