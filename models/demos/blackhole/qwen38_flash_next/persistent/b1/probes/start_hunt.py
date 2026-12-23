"""The words a launch reads before it writes them, found on the chips (b1/ROWS_PROGRAM.md 3.4).

A leader launch leaves a state A.  A reset (the host's writes, recorded here instead of sent) defines a state B from which the
follower launch is known to be right.  The bytes where A and B differ are the candidates.  ``reduce`` finds a smallest set of them
that the follower needs: each trial regenerates A with the leader, writes B's bytes on the trial's sections over it, runs the
follower and checks it.  A section the follower is still right without is left out for good; one it needs is split and its parts
are tried in turn, first by core kind, then by layout field, then by halves down to ``grain`` bytes.  What is left is what the
leader's end (or the follower's start) has to write.

This module is numpy only: the probe passes the device's read and write, the reset and the launches."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable, Iterable

import numpy as np

Key = tuple  # (chip, NOC coordinate)


class Image:
    """A sparse picture of L1: for each key (chip, NOC coordinate), disjoint extents of known bytes (address, bytearray).
    Writes that overlap or touch one extent merge into it; bytes no write covered are not part of the picture."""

    def __init__(self):
        self.keys: dict[Key, list[tuple[int, bytearray]]] = {}

    def write(self, key: Key, addr: int, data: bytes):
        end = addr + len(data)
        exts = self.keys.setdefault(key, [])
        touch = [e for e in exts if e[0] <= end and addr <= e[0] + len(e[1])]
        lo = min([addr] + [e[0] for e in touch])
        hi = max([end] + [e[0] + len(e[1]) for e in touch])
        buf = bytearray(hi - lo)
        for e_lo, e_buf in touch:
            buf[e_lo - lo : e_lo - lo + len(e_buf)] = e_buf
        buf[addr - lo : end - lo] = data
        self.keys[key] = sorted([e for e in exts if not any(e is t for t in touch)] + [(lo, buf)], key=lambda e: e[0])

    def extents(self, key: Key) -> list[tuple[int, int]]:
        return [(lo, lo + len(buf)) for lo, buf in self.keys.get(key, [])]

    def get(self, key: Key, lo: int, hi: int) -> bytes:
        for e_lo, buf in self.keys.get(key, []):
            if e_lo <= lo and hi <= e_lo + len(buf):
                return bytes(buf[lo - e_lo : hi - e_lo])
        raise KeyError(f"{key}: [{lo:#x}, {hi:#x}) is not in the picture")

    def nbytes(self) -> int:
        return sum(len(buf) for exts in self.keys.values() for _, buf in exts)


@contextlib.contextmanager
def recording(module, image: Image):
    """While inside: ``module.write(dev, noc, addr, data)`` records into ``image`` and writes nothing (a reset's writes, as B)."""

    real = module.write
    module.write = lambda dev, noc, addr, data: image.write((dev, tuple(noc)), int(addr), bytes(data))
    try:
        yield image
    finally:
        module.write = real


def dump(b: Image, read: Callable[[int, tuple, int, int], bytes]) -> Image:
    """State A: the device's bytes on every extent of ``b`` (``read(dev, noc, addr, n)``)."""

    a = Image()
    for key in b.keys:
        for lo, hi in b.extents(key):
            a.write(key, lo, read(key[0], key[1], lo, hi - lo))
    return a


@dataclasses.dataclass(frozen=True)
class Section:
    """Bytes of one core kind, at the same offsets on every core of it and every chip: ``runs`` [(lo, hi)] (offsets from the hub
    range's base), named ``label``; ``level`` 0 a kind, 1 a field, 2 and on halves.  A section of an array field (``period``)
    is halved at the same place in every slot, so that a word every slot needs is found in a few trials, not one slot at a time."""

    kind: str
    runs: tuple
    label: str
    level: int
    period: tuple | None = None  # (start, stride, count): an array field's slots, split at the same place in every slot

    @property
    def nbytes(self) -> int:
        return sum(hi - lo for lo, hi in self.runs)


def _runs(mask: np.ndarray, start: int, grain: int) -> list[tuple[int, int]]:
    """Runs of granules (``grain`` bytes, aligned to offset 0) where ``mask`` (bytes from offset ``start``) has a True."""

    g0 = start // grain
    pad_lo = start - g0 * grain
    n = -(-(pad_lo + len(mask)) // grain)
    full = np.zeros(n * grain, bool)
    full[pad_lo : pad_lo + len(mask)] = mask
    hit = full.reshape(n, grain).any(1)
    out, i = [], 0
    while i < n:
        if hit[i]:
            j = i
            while j < n and hit[j]:
                j += 1
            out.append(((g0 + i) * grain, (g0 + j) * grain))
            i = j
        else:
            i += 1
    return out


def _union(runs: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for lo, hi in sorted(runs):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(lo, hi) for lo, hi in out]


def differences(a: Image, b: Image, kinds: dict, base: int, grain: int) -> dict[str, list[tuple[int, int]]]:
    """For each core kind (``kinds``: key -> kind): the runs of ``grain``-byte granules (offsets from ``base``) where A and B differ
    on any of its cores or chips."""

    per: dict[str, list] = {}
    for key, exts in b.keys.items():
        kind = kinds.get(key, f"core {key[1]}")
        for lo, buf in exts:
            got = np.frombuffer(a.get(key, lo, lo + len(buf)), np.uint8)
            want = np.frombuffer(bytes(buf), np.uint8)
            per.setdefault(kind, []).extend(_runs(got != want, lo - base, grain))
    return {k: _union(v) for k, v in per.items() if v}


def _intersect(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out, i, j = [], 0, 0
    a, b = _union(a), _union(b)
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _field(fields: list[tuple], off: int) -> tuple:
    """(name, period or None) of the layout field ``off`` falls in.  ``fields``: sorted (offset, name, stride, count); a field
    with a stride spans ``count`` slots of ``stride`` bytes, one without it reaches the next field."""

    hit = None
    for f in fields:
        if f[0] <= off:
            hit = f
        else:
            break
    if hit is None:
        return f"{off:+#x}", None
    f_off, name, stride, count = hit
    if stride:
        if off < f_off + stride * count:
            return f"{name}[*]", (f_off, stride, count)
        return f"after {name}", None
    return name, None


def field_of(fields: list[tuple], off: int) -> str:
    """The name of the layout field ``off`` falls in (``_field``)."""

    return _field(fields, off)[0]


def _split(runs: list[tuple[int, int]], grain: int) -> tuple[list, list]:
    """``runs`` as two lists of about half its bytes each, cut at a granule boundary."""

    total = sum(hi - lo for lo, hi in runs)
    half, acc, first, second = total // 2, 0, [], []
    for lo, hi in runs:
        if acc >= half:
            second.append((lo, hi))
        elif acc + (hi - lo) <= half:
            first.append((lo, hi))
        else:
            cut = lo + max(grain, (half - acc) // grain * grain)
            if cut >= hi:
                first.append((lo, hi))
            else:
                first.append((lo, cut))
                second.append((cut, hi))
        acc += hi - lo
    return first, second


def _in_slot(s: Section) -> list[tuple[int, int]]:
    """A periodic section's bytes as offsets within a slot (the union over its slots)."""

    start, stride, _ = s.period
    out = []
    for lo, hi in s.runs:
        for j in range((lo - start) // stride, (hi - 1 - start) // stride + 1):
            x, y = max(lo, start + j * stride), min(hi, start + (j + 1) * stride)
            if x < y:
                out.append((x - start - j * stride, y - start - j * stride))
    return _union(out)


def _every_slot(s: Section, in_slot: list[tuple[int, int]]) -> tuple:
    start, stride, count = s.period
    return tuple(_intersect([(start + j * stride + x, start + j * stride + y) for j in range(count) for x, y in in_slot], list(s.runs)))


def halves(s: Section, grain: int) -> list[Section]:
    """Level 2 and on: ``s`` as two sections of about half its bytes each (cut at a granule boundary; a periodic section at the
    same place in every slot); none once it is one granule (a slot's granule)."""

    lv = max(s.level, 1) + 1
    if s.period:
        ins = _in_slot(s)
        if sum(hi - lo for lo, hi in ins) <= grain:
            return []
        first, second = _split(ins, grain)
        if not first or not second:
            return []
        return [Section(s.kind, _every_slot(s, part), s.label, lv, s.period) for part in (first, second)]
    if s.nbytes <= grain:
        return []
    first, second = _split(list(s.runs), grain)
    if not first or not second:
        return []
    return [Section(s.kind, tuple(first), s.label, lv), Section(s.kind, tuple(second), s.label, lv)]


def by_field(s: Section, fields: list[tuple], grain: int = 64) -> list[Section]:
    """Level 1: ``s`` cut at its kind's field boundaries (``fields``: sorted (offset, name, stride, count)), a section a field;
    an array field's section is periodic.  A section in one field is halved at once."""

    cuts = sorted({f[0] for f in fields} | {f[0] + f[2] * f[3] for f in fields if f[2]})
    groups: dict[tuple, list] = {}
    for lo, hi in s.runs:
        edges = [lo] + [c for c in cuts if lo < c < hi] + [hi]
        for x, y in zip(edges, edges[1:]):
            groups.setdefault(_field(fields, x), []).append((x, y))
    parts = [Section(s.kind, tuple(r), f"{s.kind} {name}", 1, period) for (name, period), r in groups.items()]
    return halves(parts[0], grain) if len(parts) == 1 else parts


@dataclasses.dataclass
class Result:
    keep: list[Section]
    trials: int
    complete: bool
    note: str = ""


def reduce(top: list[Section], trial: Callable[[list[Section]], bool], split: Callable[[Section], list[Section]],
           log: Callable[[str], None] = lambda s: None, budget: int = 400) -> Result:
    """A smallest set of ``top``'s bytes the follower needs.  ``trial(sections)`` regenerates A, writes B on ``sections`` and
    reports whether the follower is right.  First the two ends: everything (must pass: B itself) and nothing (must fail: the
    hazard reproduced); then each section in turn is left out, kept out if the follower is still right, else replaced by
    ``split``'s parts, which are tried in their turn."""

    n = 0

    def run(sections) -> bool:
        nonlocal n
        n += 1
        return trial(sections)

    if not run(top):
        return Result(list(top), n, False, "the follower is wrong even with every section written (B is not a right start, "
                                           "or a word outside the reset's writes matters)")
    if run([]):
        return Result([], n, True, "the follower is right with no section written: the hazard did not reproduce")
    keep, todo = list(top), list(top)
    while todo:
        if n >= budget:
            return Result(keep, n, False, f"stopped at the budget of {budget} trials")
        s = todo.pop(0)
        rest = [x for x in keep if x is not s]
        if run(rest):
            keep = rest
            log(f"not needed: {describe(s)}")
        else:
            parts = split(s)
            log(f"needed: {describe(s)}" + (f"; split into {len(parts)}" if parts else "; at the grain"))
            if parts:
                keep = rest + parts
                todo = parts + todo
    return Result(keep, n, True)


def describe(s: Section) -> str:
    if s.period:
        ins = ", ".join(f"[{lo:#x}, {hi:#x})" for lo, hi in _in_slot(s)[:4])
        start, stride, count = s.period
        slots = sorted({(lo - start) // stride for lo, _ in s.runs})
        return (f"{s.label}: {s.nbytes} bytes, in a slot {ins} ({len(slots)} of {count} slots of {stride} bytes from "
                f"{start:#x})")
    runs = ", ".join(f"[{lo:#x}, {hi:#x})" for lo, hi in s.runs[:4]) + (f" and {len(s.runs) - 4} more" if len(s.runs) > 4 else "")
    return f"{s.label}: {s.nbytes} bytes at offsets {runs}"


def apply(b: Image, sections: list[Section], kinds: dict, base: int, write: Callable[[int, tuple, int, bytes], None]):
    """B's bytes on ``sections`` over the device (``write(dev, noc, addr, data)``), on every core of each section's kind."""

    for key in b.keys:
        kind = kinds.get(key, f"core {key[1]}")
        for s in sections:
            if s.kind != kind:
                continue
            for lo, hi in s.runs:
                for e_lo, e_hi in b.extents(key):
                    x, y = max(base + lo, e_lo), min(base + hi, e_hi)
                    if x < y:
                        write(key[0], key[1], x, b.get(key, x, y))


def words(a: Image, b: Image, s: Section, kinds: dict, base: int, n: int = 6) -> list[str]:
    """Up to ``n`` differing words in ``s``: chip, core, offset, A's value (what the leader left) and B's."""

    out = []
    for key in b.keys:
        if kinds.get(key, f"core {key[1]}") != s.kind:
            continue
        for lo, hi in s.runs:
            for e_lo, e_hi in b.extents(key):
                x, y = max(base + lo, e_lo), min(base + hi, e_hi)
                x, y = x & ~3, y & ~3
                if x >= y:
                    continue
                ga = np.frombuffer(a.get(key, x, y), np.uint32)
                gb = np.frombuffer(b.get(key, x, y), np.uint32)
                for i in np.flatnonzero(ga != gb)[: n - len(out)]:
                    off = x - base + 4 * int(i)
                    at = f"{off:#x}"
                    if s.period:
                        start, stride, _ = s.period
                        at += f" (slot {(off - start) // stride} +{(off - start) % stride:#x})"
                    out.append(f"chip {key[0]} {tuple(key[1])} {at}: {int(ga[i]):#010x} (B {int(gb[i]):#010x})")
                if len(out) >= n:
                    return out
    return out


def save(path, a: Image, b: Image, base: int):
    """A and B as one npz: arrays a/<chip>/<x>_<y>/<offset> and b/... (offsets from ``base``)."""

    arrays = {}
    for tag, im in (("a", a), ("b", b)):
        for key, exts in im.keys.items():
            for lo, buf in exts:
                arrays[f"{tag}/{key[0]}/{'_'.join(map(str, key[1]))}/{lo - base}"] = np.frombuffer(bytes(buf), np.uint8)
    np.savez_compressed(path, **arrays)
