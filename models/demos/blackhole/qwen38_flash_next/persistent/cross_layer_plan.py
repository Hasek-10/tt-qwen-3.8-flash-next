"""Stage 3's cross-layer weight plan: each streamer's fixed weights as one strip across the 48 layers, so its reader streams
layer l + 1's first tiles while layer l's compute finishes, with no boundary between launches.

Today a launch's fixed-weight tensor holds one layer's units (``oneshot.launch_plan`` for the launch's kind: the layer's MLP pair,
RTR, shared gate|up and down; with ``tail`` the next layer's attention pair; with ``proj`` the next GDN layer's fused projection;
with ``out`` the layer's own GDN output projection), placed by ``layer.fixed_banks``: per DRAM bank, the bank's five streamers'
strips one after another, a streamer's units in the order its compute takes them.  Here the per-layer plans are chained: a
streamer's strip is its units of layer 0, then of layer 1, and so on, and a bank holds its five streamers' whole strips one after
another.  Every unit is a whole number of the reader's ten-tile chunks (the wrapping ring's rule), so a chunk never straddles two
layers and the ring simply runs on.

``plan(kinds)`` -> per streamer the strip: [(launch layer, phase, Unit, first tile in the strip)], and per bank the tiles.
``owner(launch, phase)``: whose weights a unit is (the tail's attention pair and the projection are the next layer's).
``coverage(strips)``: every (owner layer, matrix, expert, output column, k tile) a plan streams, to check each is streamed once.
Pure Python on ``layer.fixed_plan`` and its relatives (no device).
"""

from __future__ import annotations

import dataclasses
from collections import Counter

LAYERS = 48


def is_gdn(layer: int) -> bool:
    return layer % 4 != 3  # config.LAYER_PATTERN: every fourth layer is a QSA layer


def best_kinds(layers: int = LAYERS) -> list[tuple[bool, bool, bool]]:
    """The launches of the best build (full.py hybrid with --fuse --fuse-gdn): (tail, proj, out) a layer.  Tail reads on layers 1
    to 46 (layer 0's launch has none: today's code reads layer 1's attention pair after the PLE; layer 47 has no next layer); the
    projection when the next layer is a GDN layer; the output projection on every GDN layer."""

    tail = set(range(1, layers - 1))
    return [(l in tail, l in tail and is_gdn(l + 1), is_gdn(l)) for l in range(layers)]


def owner(launch: int, phase: int, tail: bool) -> int:
    """The layer whose weights a unit of ``launch``'s phase ``phase`` are.  Phases: -1 the output projection (this layer's), 0..4
    the MLP pair, RTR, SHG and the shared down (this layer's), with a tail 5 and 6 the next layer's attention pair, 7 the next
    layer's fused projection."""

    if phase in (5, 6, 7):
        if not tail:
            raise ValueError(f"launch {launch}: phase {phase} without a tail read")
        return launch + 1
    return launch


@dataclasses.dataclass(frozen=True)
class Strip:
    units: tuple  # (launch, phase, Unit, first tile of the unit in the strip)
    tiles: int


def plan(kinds=None, launch_plan=None):
    """-> (strips: one ``Strip`` a streamer, flat order bank then slot; per bank its tiles; per (launch, streamer) the first tile of
    the launch's units in the strip).  ``launch_plan(tail, proj, out)``: per streamer the launch's units (default oneshot's)."""

    if launch_plan is None:
        from models.demos.blackhole.qwen38_flash_next.persistent import oneshot

        launch_plan = oneshot.launch_plan
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    kinds = kinds or best_kinds()
    cache, strips, starts = {}, [[] for _ in range(fl.S)], {}
    at = [0] * fl.S
    for l, kind in enumerate(kinds):
        if kind not in cache:
            cache[kind] = launch_plan(*kind)
        for j, units in enumerate(cache[kind]):
            starts[(l, j)] = at[j]
            for q, u, _offs, _par in units:
                if u.tiles % 10:
                    raise ValueError(f"launch {l} streamer {j}: unit {u} is not whole ten-tile chunks")
                strips[j].append((l, q, u, at[j]))
                at[j] += u.tiles
    out = [Strip(tuple(s), t) for s, t in zip(strips, at)]
    banks = [sum(at[b * fl.R:(b + 1) * fl.R]) for b in range(fl.BANKS)]
    return out, banks, starts


def coverage(strips, kinds=None) -> Counter:
    """How often each weight tile is streamed: key (owner layer, matrix, expert, output column, k tile)."""

    kinds = kinds or best_kinds()
    seen = Counter()
    for s in strips:
        for l, q, u, _ in s.units:
            who = owner(l, q, kinds[l][0])
            for o in range(u.n_out):
                for k in range(u.kt):
                    seen[(who, u.mat, u.expert, u.n + o, u.k0 + k)] += 1
    return seen


def bank_offsets(strips, f_tile: int):
    """Per streamer (bank, byte offset of its strip in the bank's region, bytes): the strips of a bank one after another."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    out = []
    for j, s in enumerate(strips):
        b = j // fl.R
        start = sum(strips[i].tiles for i in range(b * fl.R, j))
        out.append((b, start * f_tile, s.tiles * f_tile))
    return out
