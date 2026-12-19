# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The roofline of one Flash-Next decode step on the QuietBox (4 Blackhole chips, a 1x4 mesh), per chip.

Three parts, every figure marked:

  * the DRAM floor: every byte one decode step reads from and writes to DRAM on the busiest chip, by component, in the
    best build's formats and splits as the code lays them out, divided by 512, 509 and 460 GB/s;
  * the serial chain: what each layer type must do one phase after another however fast DRAM is (exchanges, the router
    before the experts, the GDN heads, QSA's selection, the matvecs' compute on the streamers);
  * the gap: a run's measured time (hub stamps of the layers timed alone, the traced step) against both floors.

Marks: ``counted`` is exact, read from the code and the checkpoint's shapes (file:line in the source); ``measured`` comes
from a run or a measurement recorded in NOTES.md; ``estimated`` is a model, its basis in the source.

Pure Python (json, math, statistics): nothing here imports ttnn or opens a device.

    python roofline.py floors [--position 51 --position 8232]
    python roofline.py serial [--position 51]
    python roofline.py gap RUN_DIR [--boundary-us 11.8] [--json OUT]
    python roofline.py all [RUN_DIR ...]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

COUNTED, MEASURED, ESTIMATED = "counted", "measured", "estimated"
MARK_LETTER = {COUNTED: "C", MEASURED: "M", ESTIMATED: "E"}

P = "models/demos/blackhole/qwen38_flash_next/persistent"
T = "models/demos/blackhole/qwen38_flash_next/ttnn"
CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/Qwen3.8-Flash-Next"))


@dataclass(frozen=True)
class Fig:
    """A figure with its mark and where it comes from."""

    value: float
    mark: str
    source: str

    def __float__(self):
        return float(self.value)


# ------------------------------------------------------------------------------------------------ hardware and formats

TILE = {"bf16": 2048, "bf8": 1088, "bfp4": 576, "fp32": 4096}  # bytes a 32x32 tile (ttnn/decode_matmul.py:103)
CHIPS, BANKS, R = 4, 8, 5  # persistent/layer.py:35
S = BANKS * R  # 40 streamers a chip, five a DRAM bank (layer.py:36)
EXPERTS, SHARE, N_SEL = 512, 30, 10  # layer.py:37: a streamer's tiles of one quarter-expert; the experts a chip reads
F_RING = {"bf8": 300, "bf16": 150}  # oneshot.py:42: the streamers' fixed-weight ring, tiles

BANDWIDTHS = {
    "peak": Fig(512e9, COUNTED, "NOTES.md 2: 8 banks a chip, 512 GB/s peak"),
    "reader-only": Fig(509e9, MEASURED, "NOTES.md 2: reader-only bench, 509 GB/s a chip (63.65 a bank)"),
    "with compute": Fig(460e9, MEASURED, "NOTES.md 8b, W2: DRAM only at R=2, 460 GB/s; LoFi E=8 R=4 bandwidth-bound at about 455"),
}

# ------------------------------------------------------------------------------------------------ the model (config)

DEFAULT_CONFIG = {  # /data/Qwen3.8-Flash-Next/config.json, text_config (read 2026-12-19)
    "hidden_size": 2560, "num_hidden_layers": 48, "full_attention_interval": 4, "num_experts": 512, "num_experts_per_tok": 10,
    "moe_intermediate_size": 640, "shared_expert_intermediate_size": 640, "vocab_size": 248320, "linear_num_key_heads": 16,
    "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
    "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256, "hc_count": 4, "hc_lowrank": 320, "indexer_n_heads": 4,
    "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4, "ple_layer_ids": [2],
}


def load_config(checkpoint: Path | None = None) -> dict:
    """text_config of the checkpoint's config.json when it is there, else the values above (the same file, read once)."""

    path = (checkpoint or CHECKPOINT) / "config.json"
    cfg = dict(DEFAULT_CONFIG)
    if path.is_file():
        c = json.loads(path.read_text())
        cfg.update(c.get("text_config", c))
    if "layer_types" not in cfg:
        k = cfg["full_attention_interval"]
        cfg["layer_types"] = ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(cfg["num_hidden_layers"])]
    return cfg


# ------------------------------------------------------------------------------------------------ launches of the best build

BEST_FLAGS = ("--path hybrid --tail --proj --outproj --fixed bf8 --qsa --fuse --fuse-gdn --fuse-gdn-hold reads --fuse-gdn-split 2 "
              "--fuse-gdn-row-sfpu 2 --allocated-context 262144")


@dataclass(frozen=True)
class Launch:
    layer: int
    kind: str  # "gdn" or "qsa"
    tail: bool  # also runs the next layer's attention GR read
    proj: bool  # also runs the next layer's fused GDN projection
    out: bool  # starts with its own GDN output projection

    @property
    def cls(self) -> str:
        return f"{self.kind}{'+tail' if self.tail else ''}{'+proj' if self.proj else ''}{'+out' if self.out else ''}"


def launches(cfg: dict | None = None) -> list[Launch]:
    """The 48 route launches of a step and what each carries (full.py:446-449: tail = layers 1..n-2; proj = tail layers whose
    next layer is GDN; out = every GDN layer)."""

    types = (cfg or load_config())["layer_types"]
    n = len(types)
    qsa = [t == "full_attention" for t in types]
    tail = set(range(1, n - 1))
    proj = {l for l in tail if not qsa[l + 1]}
    return [Launch(i, "qsa" if qsa[i] else "gdn", i in tail, i in proj, not qsa[i]) for i in range(n)]


# ------------------------------------------------------------------------------------------------ the streamers' strips


@dataclass(frozen=True)
class Unit:
    phase: str
    tiles: int  # tiles streamed
    real: float  # tile-equivalents of real weights (elements / 1024)


def fixed_units(pairs: int) -> list[list[Unit]]:
    """layer.fixed_plan(pairs) (layer.py:137-165) as tile counts a streamer: GRD 44 units of 20 (4 branches x 11 N-tiles: the
    320 low-rank columns and the 4 injection columns), GRU one 10 x 2 unit a streamer, RTR 17 units of 20 (512 router columns and
    the shared gate, 513 of 544 real), SHG 20 and SHD 5 x 2 a streamer.  Extra units go round the cores, banks interleaved."""

    inter = [b * R + i for i in range(R) for b in range(BANKS)]
    plan = [[] for _ in range(S)]
    extra = 0
    for p in range(pairs):
        for u in range(44):
            b, n = divmod(u, 11)
            j = inter[u] if u < S else inter[extra % S]
            extra += u >= S
            plan[j].append(Unit(f"GRD{p}", 20, 20 * (4 / 32 if n == 10 else 1.0)))
        for j in range(S):
            plan[j].append(Unit(f"GRU{p}", 20, 20.0))
    for u in range(17):
        plan[inter[extra % S]].append(Unit("RTR", 20, 20 * (1 / 32 if u == 16 else 1.0)))
        extra += 1
    for j in range(S):
        plan[j].append(Unit("SHG", 20, 20.0))
        plan[j].append(Unit("SHD", 10, 10.0))
    return plan


PROJ_TILES, PROJ_REAL_COLUMNS = 130, 4120  # oneshot.py:104: q 512 | k 512 | v 1536 | z 1536 | a 12 | b 12, a and b a tile each


def route_plan(tail: bool, proj: bool, out: bool) -> list[list[Unit]]:
    """oneshot.launch_plan (oneshot.py:154-200): the pair plan, or fixed_plan(2) with the tail's pair, or that plus the 130
    projection tiles of 80 K-tiles dealt round the streamers with the banks interleaved (oneshot.proj_plan deals them as fixed_plan
    deals its extra units); with ``out`` two output-projection units of 50 (48 real) first."""

    plan = fixed_units(2 if tail else 1)
    inter = [b * R + i for i in range(R) for b in range(BANKS)]
    if proj:
        for n in range(PROJ_TILES):
            real = 80.0 * (12 / 32 if n >= PROJ_TILES - 2 else 1.0)
            plan[inter[n % S]].append(Unit("PRJ", 80, real))
    if out:
        for j in range(S):
            plan[j] = [Unit("OUT", 50, 48.0), Unit("OUT", 50, 48.0)] + plan[j]
    return plan


def qsa_plan() -> list[list[Unit]]:
    """qlayer.layer_plan (qlayer.py:85-92): three of the 120 projection output tiles (80 K-tiles each: index query 128, raw index
    key 128, key 256, value 256, six queries and six gates 1,536 each), then two output-projection units of 50 (qcore.py:66)."""

    return [[Unit("QPRJ", 80, 80.0)] * 3 + [Unit("QOUT", 50, 48.0)] * 2 for _ in range(S)]


def bank_tiles(plan: list[list[Unit]]) -> list[int]:
    """A bank holds its five streamers' strips (layer.fixed_banks, layer.py:172-189)."""

    return [sum(u.tiles for j in range(b * R, (b + 1) * R) for u in plan[j]) for b in range(BANKS)]


# ------------------------------------------------------------------------------------------------ bytes a step


@dataclass
class Item:
    """One component's DRAM traffic a step on one chip."""

    group: str  # where it runs: "gdn launches", "qsa launches", "today's ops"
    name: str
    read: int
    write: int
    mark: str
    source: str
    required: int | None = None  # the same component without padding or repeated reads, in the same format
    per_bank_max: int | None = None  # the busiest bank's bytes (None: spread evenly by interleaving)
    key: str = ""  # today's ops: which serial floor applies (outside_floor)

    @property
    def bytes(self) -> int:
        return self.read + self.write


GAMMA_PAIR = 16384  # fp32 slabs, 4 tiles a gated-residual pair (layer.py:314-317)
EXPERT_BYTES = N_SEL * SHARE * S * TILE["bfp4"]  # 6,912,000: ten quarter-experts a chip a layer (layer.py:316)
EXPERT_BANK = N_SEL * SHARE * R * TILE["bfp4"]  # 864,000 a bank: every quarter-expert spread evenly (layer.expert_banks)


def gdn_head_bytes(cfg: dict) -> dict:
    """One GDN layer's heads on one chip, as gdn_step's reader and writer do it at X = 2 (ttnn/fused/gdn_step/kernels/reader.cpp
    and writer.cpp; the projection P/z/a/b and the gated output are in L1, oneshot.py:496 and gdn_route.py:225):
    a head's sender reads its 36 ring-slot tiles (3 slots x 12: q and k tiles of its key head, so each key head's q and k are
    read by its 3 value heads), row 0 of 48 tap tiles (128 B each), 2 fp32 dt/A tiles, 4 norm-weight tiles, and the head's 16
    fp32 state tiles (both cores' halves); it writes the state back and 12 tiles of the newest ring slot."""

    heads = cfg["linear_num_value_heads"] // CHIPS  # 12
    kheads = cfg["linear_num_key_heads"] // CHIPS  # 4
    d = cfg["linear_key_head_dim"]  # 128
    ht = d // 32  # 4
    conv = cfg["linear_conv_kernel_dim"]  # 4
    qkv_tiles = 3 * ht  # 12 a head
    state = heads * ht * ht * TILE["fp32"]
    reads = {
        "ring slots (3 x 12 bf16 tiles a head)": heads * (conv - 1) * qkv_tiles * TILE["bf16"],
        "conv taps (row 0 of 4 x 12 tiles)": heads * conv * qkv_tiles * 128,
        "dt_bias and A constants (2 fp32 tiles a head)": heads * 2 * TILE["fp32"],
        "norm weight (4 bf16 tiles a head)": heads * ht * TILE["bf16"],
        "recurrent state, fp32": state,
    }
    writes = {"recurrent state, fp32": state, "newest ring slot (12 bf16 tiles a head)": heads * qkv_tiles * TILE["bf16"]}
    channels = (2 * kheads + heads) * d  # 2,560 conv channels a chip
    required = {  # the state, and the conv history and taps as one-row values
        "read": state + (conv - 1) * channels * 2 + conv * channels * 2 + heads * 2 * 4 + d * 2,
        "write": state + channels * 2,
    }
    return {"reads": reads, "writes": writes, "required": required, "state": state}


def qsa_bytes(cfg: dict, position: int, chip: int) -> dict:
    """One QSA layer's attention launch on ``chip`` at ``position`` (persistent/qstep.py, kernels/qc_stream_r.cpp,
    kernels/qc_hub_dm.cpp): the kept blocks' K|V rows (1,024 B a row, ROW_MAJOR, row p in bank p mod 8) and the zero runs that
    pad each core's last group of 8 blocks and a partial block (qc_stream_r.cpp:19, 143-160); the block keys' tile rows this
    chip scores (tile row r is chip r mod 4's, 8,192 B; qstep.py:120-126, qc_stream_r.cpp:69-72); the hub's rotation-weight tile,
    four RoPE rows and the input rows (qc_hub_dm.cpp:150-182); writes: the token's cache row, the block key on a completing token
    (8 x 32 B), the output's rows (qc_hub_dm.cpp:212-219, 375-381)."""

    complete = (position + 1) // 4
    tail_rows = position + 1 - 4 * complete
    budget = cfg["indexer_budget"] // cfg["indexer_compress_ratio"]  # 512 blocks kept
    kept = min(complete, budget)
    entries = kept + (1 if tail_rows else 0)
    group = 8  # qc_stream_r.cpp:19
    per_core = [entries // S + (1 if j < entries % S else 0) for j in range(S)]
    slots = sum(-(-n // group) * group for n in per_core)
    kv_real = kept * 4 * 1024 + tail_rows * 1024
    zero = (slots - entries) * 4 * 1024 + ((4 - tail_rows) * 1024 if tail_rows else 0)
    tile_rows = -(-complete // 32)
    mine = sum(1 for r in range(tile_rows) if r % CHIPS == chip)
    keys = mine * 4 * TILE["bf16"]
    hub_reads = TILE["fp32"] + 4 * 128 + 20 * 64
    completing = int(position % 4 == 3)
    writes = 1024 + completing * 8 * 32 + 20 * 64
    return {"kv": kv_real, "zero_fill": zero, "keys": keys, "hub_reads": hub_reads, "writes": writes, "complete": complete,
            "kept": kept, "tail_rows": tail_rows, "tile_rows": tile_rows, "mine": mine, "all_keys": complete * 128 * 2}


HUB_ROWS = {  # the route hub's row reads and writes a launch (fl_hub_dm.cpp:239-283, 520-575): row 0 of each tile, 64 B
    "read": 32 + 80 * 64,  # the injection word, the residual's 80 tiles
    "qsa_attention_read": 20 * 64,  # the attention output's 20 tiles (a GDN layer's gated tensor is in L1)
    "write": 80 * 64,  # the new residual
    "tail_write": 20 * 64,  # the next layer's block input
}


def step_items(cfg: dict, position: int, chip: int) -> list[Item]:
    """Every component of a step's DRAM traffic on ``chip`` at ``position``."""

    items: list[Item] = []
    ls = launches(cfg)
    n_gdn = sum(l.kind == "gdn" for l in ls)
    n_qsa = len(ls) - n_gdn
    src_plan = f"{P}/oneshot.py:154-200, {P}/layer.py:137-165"

    for group, kind in (("gdn launches", "gdn"), ("qsa launches", "qsa")):
        mine = [l for l in ls if l.kind == kind]
        for phase_names, label, src in (
            (("GRD0", "GRU0"), "gated-residual pair (MLP side), BF8", src_plan),
            (("RTR",), "router + shared-expert gate, BF8", src_plan),
            (("SHG", "SHD"), "shared expert gate|up and down, BF8", src_plan),
            (("GRD1", "GRU1"), "tail: next layer's attention GR pair, BF8", src_plan),
            (("PRJ",), "tail: next layer's fused GDN projection qkvzab, BF8", f"{P}/oneshot.py:104, 183-191"),
            (("OUT",), "GDN output projection, BF8", f"{P}/oneshot.py:154-166"),
        ):
            tiles = real = 0.0
            per_bank = [0] * BANKS
            for l in mine:
                plan = route_plan(l.tail, l.proj, l.out)
                for j, units in enumerate(plan):
                    for u in units:
                        if u.phase in phase_names:
                            tiles += u.tiles
                            real += u.real
                            per_bank[j // R] += u.tiles
            if tiles:
                items.append(Item(group, label, int(tiles) * TILE["bf8"], 0, COUNTED, src, int(round(real * TILE["bf8"])),
                                  max(per_bank) * TILE["bf8"]))
        pairs = sum(2 if l.tail else 1 for l in mine)
        items.append(Item(group, "gated-residual norm weights (gamma), fp32", pairs * GAMMA_PAIR, 0, COUNTED, f"{P}/layer.py:314-317"))
        items.append(Item(group, "routed experts: 10 quarter-experts a layer, BFP4", len(mine) * EXPERT_BYTES, 0, COUNTED,
                          f"{P}/layer.py:37, 192-208, 316", len(mine) * EXPERT_BYTES, len(mine) * EXPERT_BANK))
        rows_r = len(mine) * (HUB_ROWS["read"] + (HUB_ROWS["qsa_attention_read"] if kind == "qsa" else 0))
        rows_w = len(mine) * HUB_ROWS["write"] + sum(l.tail for l in mine) * HUB_ROWS["tail_write"]
        items.append(Item(group, "route hub's residual, block and attention rows", rows_r, rows_w, COUNTED,
                          f"{P}/kernels/fl_hub_dm.cpp:239-283, 520-575"))

    g = gdn_head_bytes(cfg)
    src_g = f"{T}/fused/gdn_step/kernels/reader.cpp:135-280, writer.cpp:83-92"
    heads = cfg["linear_num_value_heads"] // CHIPS
    channels = (2 * cfg["linear_num_key_heads"] // CHIPS + heads) * cfg["linear_key_head_dim"]  # 2,560 conv channels a chip
    conv = cfg["linear_conv_kernel_dim"]
    required = {  # one-row values, each channel once
        "ring slots (3 x 12 bf16 tiles a head)": (conv - 1) * channels * 2,
        "conv taps (row 0 of 4 x 12 tiles)": conv * channels * 2,
        "dt_bias and A constants (2 fp32 tiles a head)": heads * 2 * 4,
        "norm weight (4 bf16 tiles a head)": cfg["linear_key_head_dim"] * 2,
    }
    for name, v in g["reads"].items():
        if name.startswith("recurrent state"):
            continue
        items.append(Item("gdn launches", f"GDN heads: {name}", n_gdn * v, 0, COUNTED, src_g, n_gdn * required[name]))
    items.append(Item("gdn launches", "GDN heads: recurrent state, fp32, read and written", n_gdn * g["state"], n_gdn * g["state"], COUNTED, src_g,
                      2 * n_gdn * g["state"]))
    items.append(Item("gdn launches", "GDN heads: newest ring slot written (12 bf16 tiles a head)", 0, n_gdn * g["writes"]["newest ring slot (12 bf16 tiles a head)"],
                      COUNTED, src_g, n_gdn * channels * 2))

    plan_q = qsa_plan()
    q_tiles = sum(u.tiles for p in plan_q for u in p)
    q_real = sum(u.real for p in plan_q for u in p)
    items.append(Item("qsa launches", "QSA projections (q, gate, k, v, index q, raw index k) and output projection, BF8",
                      n_qsa * q_tiles * TILE["bf8"], 0, COUNTED, f"{P}/qlayer.py:65-92, {P}/qcore.py:57-80",
                      int(round(n_qsa * q_real * TILE["bf8"])), n_qsa * max(bank_tiles(plan_q)) * TILE["bf8"]))
    q = qsa_bytes(cfg, position, chip)
    src_q = f"{P}/kernels/qc_stream_r.cpp:19, 69-72, 83-160; {P}/kernels/qc_hub_dm.cpp:150-235; {P}/qstep.py:120-126"
    items.append(Item("qsa launches", f"QSA K|V rows of the kept blocks ({q['kept']} of {q['complete']} blocks + {q['tail_rows']} rows)",
                      n_qsa * q["kv"], 0, COUNTED, src_q, n_qsa * q["kv"]))
    items.append(Item("qsa launches", "QSA zero runs padding each core's last group", n_qsa * q["zero_fill"], 0, COUNTED, src_q, 0))
    items.append(Item("qsa launches", f"QSA block keys scored on this chip ({q['mine']} of {q['tile_rows']} tile rows)", n_qsa * q["keys"], 0,
                      COUNTED, src_q, n_qsa * q["all_keys"] // CHIPS))
    items.append(Item("qsa launches", "QSA hub: rotation weights, RoPE rows, input rows; cache row, block key, output rows", n_qsa * q["hub_reads"],
                      n_qsa * q["writes"], COUNTED, src_q))

    # today's ops between the launches (the build keeps them): embedding, layers 0 and 1's attention GR reads and GDN
    # projections, PLE (layer 1), the final mixer (which is the final norm), the LM head
    h = cfg["hidden_size"]
    local = h // CHIPS
    flat = cfg["hc_count"] * local  # 2,560: the four branches' local hidden values
    norm4 = cfg["hc_count"] * -(-local // 32) * TILE["fp32"]  # an fp32 [1,4,1,640] TILE tensor: 80 tiles
    partial = cfg["hc_lowrank"] + 64  # 384 (ttnn/gr.py:89)
    gr_today = 2 * flat * partial * 2
    items.append(Item("today's ops", "embedding row, bf16", local * 2, 0, ESTIMATED, f"{T}/embedding.py:1576-1630 (one row; split assumed)",
                      key="embedding"))
    gr_real = 2 * (flat * (cfg["hc_lowrank"] + cfg["hc_count"]) + cfg["hc_lowrank"] * flat) * 2  # down + injection, up; BF16
    items.append(Item("today's ops", "layers 0 and 1: attention GR read, BF16 down_inject [2560,384] and up [384,2560] + norm", 2 * (gr_today + norm4), 0,
                      COUNTED, f"{T}/gr.py:89, 122-127, 400-417", gr_real, key="gr01"))
    items.append(Item("today's ops", "layers 0 and 1: fused GDN projection qkvzab, BF8 (the dense plan's default)", 2 * PROJ_TILES * 80 * TILE["bf8"], 0,
                      COUNTED, f"{T}/gdn.py:82, 405-450; {T}/builder.py:1247; {T}/decode_matmul.py:97-99",
                      int(2 * PROJ_REAL_COLUMNS * h / 1024 * TILE["bf8"]), key="proj01"))
    ple_key = h * (cfg["hc_count"] * h // CHIPS) * 2
    ple_val = h * local * 2
    items.append(Item("today's ops", "PLE (layer 1): key [2560,2560] and value [2560,640] BF16 + three fp32 norms", ple_key + ple_val + 3 * norm4, 0,
                      COUNTED, f"{T}/ple.py:236-240 (the n-gram rows are read on the host)", ple_key + ple_val, key="ple"))
    mix = 2 * flat * cfg["hc_lowrank"] // 1024 * TILE["bf8"]
    items.append(Item("today's ops", "final mixer (the final norm): down [2560,320] and up [320,2560] BF8 + norm", mix + norm4, 0, COUNTED,
                      f"{T}/final_mixer.py:49-53; {T}/builder.py:1367", mix, key="mixer"))
    vocab_local = cfg["vocab_size"] // CHIPS
    lm = (vocab_local // 32) * (h // 32) * TILE["bf8"]
    items.append(Item("today's ops", f"LM head: {vocab_local} rows a chip, BF8; logits written", lm, vocab_local * 4, COUNTED,
                      f"{P}/b1/LM_HEAD.md:58-61, 107, 118-120", lm, 61 * 4 * 80 * TILE["bf8"], key="lmhead"))
    return items


def totals(items: list[Item]) -> dict:
    out: dict[str, int] = {}
    for it in items:
        out[it.group] = out.get(it.group, 0) + it.bytes
    out["step"] = sum(it.bytes for it in items)
    return out


def required_total(items: list[Item]) -> int:
    return sum(it.bytes if it.required is None else it.required for it in items)


def bank_floor_bytes(cfg: dict, position: int, chip: int) -> int:
    """The step's bytes counted as eight times the busiest bank of each launch (its strips and experts; the rest spread evenly),
    and of the LM head: what a chip with perfectly balanced banks would move in the same time."""

    total = sum(launch_bytes(cfg, l, position, chip)[1] for l in launches(cfg))
    for it in step_items(cfg, position, chip):
        if it.group == "today's ops":
            total += BANKS * it.per_bank_max + it.write if it.per_bank_max else it.bytes
    return total


def busiest_chip(cfg: dict, position: int) -> tuple[int, list[int]]:
    per = [totals(step_items(cfg, position, c))["step"] for c in range(CHIPS)]
    return max(range(CHIPS), key=lambda c: (per[c], -c)), per


def us(nbytes: float, bw: float) -> float:
    return nbytes / bw * 1e6


# ------------------------------------------------------------------------------------------------ the serial chain

TILE_NS = Fig(50.1, MEASURED, "NOTES.md 8b W1: HiFi4, R=2, compute-bound: (125.45 - 20.21) us / 7 experts / 300 tiles a core")
FLOORS = {  # the irreducible pieces of a phase
    "exchange": Fig(2.2, MEASURED, "NOTES.md 8b: an exchange of 64 to 2,560 B on the critical path, 2.2-2.3 us"),
    "exchange_large": Fig(3.0, MEASURED, "NOTES.md 8b: X12, 6,208 B, 3.0 us (used for X12 and X4)"),
    "norm_go": Fig(1.5, ESTIMATED, "NOTES.md 6.5: GO + NORM on the hub"),
    "lowrank": Fig(0.8, ESTIMATED, "NOTES.md 6.5: LOWRANK"),
    "gate": Fig(0.8, ESTIMATED, "NOTES.md 6.5: GATE"),
    "topk": Fig(2.0, ESTIMATED, "NOTES.md 6.5: TOPK over 512 logits on one core"),
    "combine_write_done": Fig(1.0, MEASURED, "hub stamps, X4 to residual written: 0.96 us (layer 4, full-rowsilu2r51, chip 0)"),
    "small": Fig(0.5, ESTIMATED, "one multicast or a sum on the hub (NOTES.md 8b: GO as two rectangles, 0.5 us or less)"),
    "hprime": Fig(1.0, ESTIMATED, "silu(gate) x up of 10 x 160 values on the hub"),
    "gdn_heads": Fig(15.0, ESTIMATED, "recurrence 5.9 us at 4 cores a head (NOTES.md 25b, measured standalone) + conv, q/k norms, gates and "
                     "gated norm on row 0 only, about 2 us each (today 21.2 / 7.7 / 6.2 / 11.4 us on 32 rows) + the handoff"),
    "handoff": Fig(0.5, ESTIMATED, "a semaphore and the hub's read of the output rows"),
    "qsa_norms": Fig(2.0, ESTIMATED, "the hub's sums of squares, rsqrt and rotations of eight vectors (NOTES.md 22: 12.8 us as built, with an exchange and the appends)"),
    "qsa_scores": Fig(3.4, MEASURED, "NOTES.md 23: scores in 3.4 us at 8K, one key tile row a core (stage 2, standalone)"),
    "qsa_select": Fig(6.4, ESTIMATED, "top-512 over the four chips' scores: two exchanges and a local pass (today four rounds of 9-10 us and lists 9.6)"),
    "qsa_attend": Fig(2.0, ESTIMATED, "QK, exp and PV on the gathered rows, spread over the 40 cores, beyond the rows' DRAM time"),
    "qsa_gather_latency": Fig(1.0, ESTIMATED, "one DRAM round trip when the rows are few"),
    "qsa_out_write": Fig(0.9, MEASURED, "NOTES.md 23: output out 0.9 us (stage 1)"),
    "boundary": Fig(0.0, ESTIMATED, "one loaded program (stage 3) has no launch boundary"),
}


def matvec_us(tiles_per_core: float, tile_ns: float) -> float:
    return tiles_per_core * tile_ns / 1000.0


def max_phase_tiles(plan: list[list[Unit]], phases: tuple[str, ...]) -> int:
    return max(sum(u.tiles for u in units if u.phase in phases) for units in plan)


def serial_phases(cfg: dict, launch: Launch, position: int, bw: float, tile_ns: float = TILE_NS.value) -> list[tuple[str, float, str]]:
    """The serial chain of one launch, phase by phase in the order the hub stamps them: (phase, us, how).  Exchanges at their
    measured minimum, the matvecs' compute on the busiest streamer at ``tile_ns`` a tile (weights already in L1: they do not
    depend on the token and can stream ahead), the experts' bytes at ``bw`` (they depend on the router), the rest estimated."""

    plan = route_plan(launch.tail, launch.proj, launch.out)
    f = {k: v.value for k, v in FLOORS.items()}
    mv = lambda phases: matvec_us(max_phase_tiles(plan, phases), tile_ns)
    out = []
    if launch.kind == "gdn":
        out.append(("pre-step: GDN heads", f["gdn_heads"], "estimated (FLOORS gdn_heads)"))
    else:
        q = qsa_bytes(cfg, position, 0)
        qp = qsa_plan()
        proj = matvec_us(max_phase_tiles(qp, ("QPRJ",)), tile_ns)
        qout = matvec_us(max_phase_tiles(qp, ("QOUT",)), tile_ns)
        selecting = q["complete"] > q["kept"]
        scores = f["qsa_scores"]  # one key tile row a core at most, at 51 tokens as at 8K
        gather = max(f["qsa_gather_latency"], us(q["kv"], bw))
        t = (f["exchange"] + proj + f["qsa_norms"] + f["exchange"] + scores + (f["qsa_select"] if selecting else 0.0) + gather + f["qsa_attend"]
             + f["small"] * 2 + f["exchange"] + qout + f["qsa_out_write"])
        out.append(("pre-step: QSA attention", t, f"input exchange, projection {proj:.1f} (compute), norms, index-query exchange, scores {scores:.1f}, "
                                                    f"selection {'%.1f' % f['qsa_select'] if selecting else '0 (all blocks kept)'}, gather {gather:.1f}, attend, sums, "
                                                    f"gated exchange, output projection {qout:.1f}, write"))
    out.append(("handoff", f["handoff"], "estimated"))
    if launch.out:
        t = f["exchange"] + mv(("OUT",)) + f["small"] * 2 + f["norm_go"]
        out.append(("output projection, u", t, f"gated all-gather, output projection {mv(('OUT',)):.1f} (compute), sum, residual, norm"))
    else:
        out.append(("u", f["norm_go"], "the attention output into the residual, norm"))
    t = mv(("GRD0",)) + f["exchange_large"] + f["lowrank"] + mv(("GRU0",)) + f["gate"] + f["small"]
    out.append(("MLP GR read", t, f"GRD {mv(('GRD0',)):.1f}, X12, low rank, GRU {mv(('GRU0',)):.1f}, gate, block multicast"))
    t = mv(("RTR",)) + f["exchange"] + f["small"] + f["topk"] + f["small"]
    out.append(("router, top-10", t, f"router partials {mv(('RTR',)):.1f}, X3, sum, top-10, ids out"))
    w01 = matvec_us(N_SEL * 20, tile_ns)
    w2 = matvec_us(N_SEL * 10, tile_ns)
    dram = us(EXPERT_BYTES, bw)
    t01 = max(us(EXPERT_BYTES * 2 / 3, bw), w01)  # W01 is 20 of a quarter-expert's 30 tiles; W2's stream behind it
    t2 = max(w2, dram - t01 - f["hprime"])
    t = t01 + f["hprime"] + t2 + f["exchange_large"] + f["combine_write_done"]
    out.append(("experts, X4, residual", t, f"W01 max(bytes {us(EXPERT_BYTES * 2 / 3, bw):.1f}, compute {w01:.1f}), h', W2 max(compute {w2:.1f}, "
                                            f"the rest of {dram:.1f} us of expert bytes), X4, residual"))
    if launch.tail:
        t = f["small"] + f["norm_go"] + mv(("GRD1",)) + f["exchange_large"]
        out.append(("next layer's GR read to X12", t, f"residual row write, norm, GRD {mv(('GRD1',)):.1f}, X12"))
        t = f["lowrank"] + mv(("GRU1",)) + f["gate"] + f["small"]
        how = f"low rank, GRU {mv(('GRU1',)):.1f}, gate, block rows"
        if launch.proj:
            t += f["exchange"] + mv(("PRJ",))
            how += f", block all-gather, projection {mv(('PRJ',)):.1f} (compute, 4 of 130 units on the busiest streamer)"
        out.append(("rest of that read" + (", next layer's projection" if launch.proj else ""), t, how))
    return out


def serial_us(cfg: dict, launch: Launch, position: int, bw: float, tile_ns: float = TILE_NS.value) -> float:
    return sum(t for _, t, _ in serial_phases(cfg, launch, position, bw, tile_ns))


def launch_bytes(cfg: dict, launch: Launch, position: int, chip: int = 0) -> tuple[int, int]:
    """(bytes, busiest bank's bytes x 8) of one launch on ``chip``."""

    plan = route_plan(launch.tail, launch.proj, launch.out)
    fixed = sum(u.tiles for p in plan for u in p) * TILE["bf8"]
    fixed_bank = max(bank_tiles(plan)) * TILE["bf8"]
    pairs = 2 if launch.tail else 1
    small = pairs * GAMMA_PAIR + HUB_ROWS["read"] + HUB_ROWS["write"] + (HUB_ROWS["tail_write"] if launch.tail else 0)
    total = fixed + EXPERT_BYTES + small
    bank = (fixed_bank + EXPERT_BANK) * BANKS + small
    if launch.kind == "gdn":
        g = gdn_head_bytes(cfg)
        heads = sum(g["reads"].values()) + sum(g["writes"].values())
        total += heads
        bank += heads
    else:
        qp = qsa_plan()
        q = qsa_bytes(cfg, position, chip)
        strip = sum(u.tiles for p in qp for u in p) * TILE["bf8"]
        other = q["kv"] + q["zero_fill"] + q["keys"] + q["hub_reads"] + q["writes"] + HUB_ROWS["qsa_attention_read"]
        total += strip + other
        bank = (fixed_bank + EXPERT_BANK + max(bank_tiles(qp)) * TILE["bf8"]) * BANKS + small + other
    return total, bank


def outside_floor(items: list[Item], bw: float) -> list[tuple[str, float, float, str]]:
    """Today's ops: (name, DRAM us, serial us, how).  Their practical optimum is the larger of the two."""

    f = {k: v.value for k, v in FLOORS.items()}
    gr = f["norm_go"] + matvec_us(40, TILE_NS.value) + f["exchange_large"] + f["lowrank"] + matvec_us(20, TILE_NS.value) + f["gate"] + f["small"]
    proj = f["exchange"] + matvec_us(4 * 80, TILE_NS.value)
    serial = {
        "embedding": (1.0, "one DRAM round trip (estimated)"),
        "gr01": (2 * gr, "two GR reads at a launch's floor (estimated)"),
        "proj01": (2 * proj, "block all-gather and the projection's compute on 40 streamers, twice (estimated)"),
        "ple": (3 * f["norm_go"] + f["exchange"], "three norms and an exchange (estimated)"),
        "mixer": (f["norm_go"] + matvec_us(20, TILE_NS.value) + f["exchange"] + matvec_us(20, TILE_NS.value), "norm, down, exchange, up (estimated)"),
        "lmhead": (f["exchange"] + f["topk"], "the chips' top-1 merge after the last tile (estimated)"),
    }
    out = []
    for it in items:
        if it.group != "today's ops":
            continue
        dram = us(BANKS * it.per_bank_max + it.write if it.per_bank_max else it.bytes, bw)
        s, how = serial[it.key]
        out.append((it.name, dram, s, how))
    return out


# ------------------------------------------------------------------------------------------------ a run's measured time

SPAN = (-2000.0, 2000.0)  # hub words left from an older launch lie seconds away (full.py:317-333)


def _ok(v) -> bool:
    return v is not None and SPAN[0] < v < SPAN[1]


def stamp_end(launch: Launch) -> int:
    """The step's last stamp word: 15 (residual written) without a tail read; with one, 16 is the tail's X12, then 17 the
    projection (GDN_PROJ) and the tail's block out last (fl_hub_dm.cpp:376-611)."""

    return 15 if not launch.tail else (18 if launch.proj else 17)


def stamp_phases(launch: Launch) -> list[tuple[str, int, int]]:
    """(phase, from word, to word) of a launch's hub stamps: word 31 the hub's start, 29 the GDN heads' reads done (the
    ``reads`` hold), 30 the last handoff (fl_hub_dm.cpp:251-268), 0 the step's start, then layer.stamp_names(1) (layer.py:72-75)."""

    pre = [("pre-step: GDN heads", 31, 30)] if launch.kind == "gdn" else [("pre-step: QSA attention", 31, 30)]
    out = pre + [("handoff", 30, 0), ("output projection, u" if launch.out else "u", 0, 1), ("MLP GR read", 1, 6),
                 ("router, top-10", 6, 10), ("experts, X4, residual", 10, 15)]
    if launch.tail:
        out += [("next layer's GR read to X12", 15, 16),
                ("rest of that read" + (", next layer's projection" if launch.proj else ""), 16, stamp_end(launch))]
    return out


@dataclass
class Timed:
    layer: int
    kind: str
    alone_us: float
    window_us: float  # the hub's start to its last stamp, on the chip where it is longest
    chip: int
    phases: dict[str, float]
    words: list  # that chip's words, us from word 0
    heads_reads_us: float | None = None  # GDN: the hub's start to the heads' reads done (word 29)


def timed_layer(entry: dict, launch: Launch) -> Timed | None:
    words = entry.get("hub", {}).get("words_us")
    alone = statistics.median(entry["us_per_launch"])
    if not words:
        return None
    end = stamp_end(launch)
    best = None
    for c, w in enumerate(words):
        if not (_ok(w[31]) and _ok(w[end]) and w[31] < 0):
            continue
        win = w[end] - w[31]
        if best is None or win > best[0]:
            best = (win, c, w)
    if best is None:
        return None
    win, c, w = best
    ph = {name: w[b] - w[a] for name, a, b in stamp_phases(launch)}
    reads = w[29] - w[31] if launch.kind == "gdn" and _ok(w[29]) else None
    return Timed(launch.layer, launch.kind, alone, win, c, ph, list(w), reads)


BENCH_STEP = re.compile(r"== (\w+): ([\d.]+) ms a step \(([^)]*)\) over (\d+) traced launches at (?:position (\d+)|a context of (\d+))")
BENCH_LAYER = re.compile(r"== (\w+): layer (\d+) \((\w+)\) alone: ([\d.]+) us a launch at position (\d+)"
                         r"(?:; hub chip 0: step ([\d.]+) us to word (\d+)(?:, handoffs ([\d.]+) us after its start, then ([\d.]+) us)?)?")


def read_run(run: Path) -> dict:
    """A run directory (or its hybrid.json): the step's time, the position, and each layer timed alone with its hub words.
    Falls back to bench.log's summary lines (chip 0 only) when the json has no layers."""

    run = Path(run)
    js = run if run.suffix == ".json" else next((run / n for n in ("hybrid.json", "today.json") if (run / n).is_file()), None)
    rec = json.loads(js.read_text()) if js else {}
    out = {"run": str(run), "path": rec.get("path"), "position": rec.get("timed_at_position"), "layers": rec.get("layers_timed") or [],
           "us_per_step": statistics.median(rec["us_per_step"]) if rec.get("us_per_step") else None, "source": str(js) if js else None}
    log = (run if run.is_dir() else run.parent) / "bench.log"
    if log.is_file():
        lines = log.read_text(errors="replace").splitlines()
        out["log_layers"] = []
        for line in lines:
            m = BENCH_STEP.search(line)
            if m and out["us_per_step"] is None:
                out["us_per_step"] = float(m.group(2)) * 1000
                out["position"] = int(m.group(5) or m.group(6))
            m = BENCH_LAYER.search(line)
            if m:
                out["log_layers"].append({"layer": int(m.group(2)), "type": m.group(3), "alone_us": float(m.group(4)),
                                          "step_us": float(m.group(6)) if m.group(6) else None,
                                          "handoffs_us": float(m.group(8)) if m.group(8) else None,
                                          "then_us": float(m.group(9)) if m.group(9) else None})
    return out


TAIL_PHASES = ("next layer's GR read to X12", "rest of that read", "rest of that read, next layer's projection")


def windows(cfg: dict, run: dict) -> tuple[list[tuple[Launch, float, dict, str]], list[Timed]]:
    """Every launch's hub window and phases: measured where the run timed that layer; else the median of the timed layers of
    its class (measured); else put together (estimated) from the timed layers of the same kind for the phases up to the
    residual, and from timed layers with the same tail for the tail's phases.  A tail without the projection, when only
    projection tails were timed, is their GR read to X12 and then the rest of a GR read as the MLP read does it (words 3 to 6:
    low rank to block out).  A layer of a kind no timed layer has is left out (reported as missing)."""

    ls = launches(cfg)
    timed = [t for t in (timed_layer(e, ls[int(e["layer"])]) for e in run["layers"]) if t is not None]
    by_class: dict[tuple, list[Timed]] = {}
    for t in timed:
        by_class.setdefault(class_key(ls[t.layer]), []).append(t)
    med = lambda ts, name: statistics.median(t.phases[name] for t in ts)
    out = []
    for l in ls:
        mine = [t for t in timed if t.layer == l.layer]
        if mine:
            out.append((l, mine[0].window_us, dict(mine[0].phases), MEASURED))
            continue
        same = by_class.get(class_key(l))
        if same:
            ph = {n: med(same, n) for n in same[0].phases}
            out.append((l, sum(ph.values()), ph, f"{MEASURED}, class median"))
            continue
        kind = [t for t in timed if t.kind == l.kind]
        if not kind:
            out.append((l, float("nan"), {}, f"missing: no {l.kind} layer timed"))
            continue
        ph = {n: med(kind, n) for n in kind[0].phases if n not in TAIL_PHASES}
        if l.tail:
            tails = [t for t in timed if ls[t.layer].tail and ls[t.layer].proj == l.proj]
            if tails:
                ph.update({n: med(tails, n) for n in tails[0].phases if n in TAIL_PHASES})
            elif not l.proj and (proj := [t for t in timed if ls[t.layer].proj]):
                ph[TAIL_PHASES[0]] = med(proj, TAIL_PHASES[0])
                ph[TAIL_PHASES[1]] = statistics.median(t.words[6] - t.words[3] for t in proj)
            else:
                out.append((l, float("nan"), {}, "missing: no timed layer with this tail"))
                continue
        out.append((l, sum(ph.values()), ph, f"{ESTIMATED}, put together from timed layers"))
    return out, timed


def class_key(l: Launch) -> tuple:
    return (l.kind, l.tail, l.proj, l.out)


def gap_report(run_dir: Path, cfg: dict | None = None, boundary_us: float = 11.8, bw_name: str = "peak") -> dict:
    """Today's time against both floors, by launch class, by phase and outside the launches; gaps ranked by us a step."""

    cfg = cfg or load_config()
    run = read_run(run_dir)
    if run["us_per_step"] is None:
        where = "" if Path(run_dir).is_dir() else (" (no such directory; bin/offchip runs from the checkout root, so give an absolute path)")
        raise SystemExit(f"{run_dir}: no step time (hybrid.json or bench.log){where}")
    position = int(run["position"] or 51)
    bw = BANDWIDTHS[bw_name].value
    wins, timed = windows(cfg, run)
    chip, _ = busiest_chip(cfg, position)
    items = step_items(cfg, position, chip)
    step = run["us_per_step"]

    # per launch: measured window, DRAM floor (bytes and bank), serial floor, practical = max(bank DRAM, serial)
    rows = []
    for l, win, ph, how in wins:
        b, bank = launch_bytes(cfg, l, position, chip)
        ser = serial_us(cfg, l, position, bw)
        rows.append({"layer": l.layer, "class": l.cls, "window_us": win, "how": how, "dram_us": us(b, bw), "dram_bank_us": us(bank, bw),
                     "serial_us": ser, "practical_us": max(us(bank, bw), ser), "phases": ph})
    sum_win = sum(r["window_us"] for r in rows if not math.isnan(r["window_us"]))
    missing = [r["layer"] for r in rows if math.isnan(r["window_us"])]
    n = len(rows)
    boundaries = n * boundary_us
    outside = step - sum_win - boundaries
    out_rows = outside_floor(items, bw)
    out_dram = sum(d for _, d, _, _ in out_rows)
    out_practical = sum(max(d, s) for _, d, s, _ in out_rows)

    # the phase gaps: measured phase (summed over the launches) against its serial floor
    phase_gap: dict[str, list[float]] = {}
    for (l, win, ph, how), r in zip(wins, rows):
        floors = {name: t for name, t, _ in serial_phases(cfg, l, position, bw)}
        for name, v in ph.items():
            fl = floors.get(name, 0.0)
            key = f"{l.kind.upper()}: {name}"
            acc = phase_gap.setdefault(key, [0.0, 0.0, 0])
            acc[0] += v
            acc[1] += fl
            acc[2] += 1
    gaps = [(k, v[0], v[1], v[0] - v[1], v[2]) for k, v in phase_gap.items()]
    gaps.append(("launch boundaries (in-trace, outside the hub windows)", boundaries, 0.0, boundaries, n))
    gaps.append(("outside the launches: today's embedding, layers 0/1 reads and projections, PLE, mixer, LM head", outside, out_practical,
                 outside - out_practical, 1))
    gaps.sort(key=lambda g: -g[3])
    floor_dram = us(totals(items)["step"], bw)
    floor_bank = us(bank_floor_bytes(cfg, position, chip), bw)
    practical = sum(r["practical_us"] for r in rows) + out_practical
    return {"run": run["run"], "position": position, "chip": chip, "step_us": step, "bandwidth": bw_name, "sum_windows_us": sum_win,
            "boundary_us": boundary_us, "outside_us": outside, "outside_dram_us": out_dram, "outside_practical_us": out_practical,
            "missing_layers": missing, "rows": rows, "gaps": gaps, "timed": [t.__dict__ for t in timed], "dram_floor_us": floor_dram,
            "dram_bank_floor_us": floor_bank, "practical_us": practical, "outside_rows": out_rows,
            "log_layers": run.get("log_layers", [])}


# ------------------------------------------------------------------------------------------------ printing


def fmt_mb(b: float) -> str:
    return f"{b / 1e6:9.3f}"


def summary_group(it: Item) -> str:
    """The component an item is reported under in the summary table."""

    n = it.name
    if it.group == "today's ops":
        return "LM head and logits" if it.key == "lmhead" else "embedding, layers 0/1 GR and projections, PLE, final mixer"
    if "experts" in n:
        return "routed experts, BFP4 (10 quarter-experts a layer)"
    if n.startswith("GDN heads: recurrent"):
        return "GDN recurrent state, fp32, read and written"
    if n.startswith("GDN heads"):
        return "GDN conv ring slots, taps, constants, norm weight"
    if n.startswith("QSA projections"):
        return "QSA attention weights, BF8"
    if n.startswith("QSA"):
        return "QSA K|V rows, zero runs, block keys, hub reads, writes"
    if "gamma" in n or "hub" in n:
        return "GR gamma and route-hub rows"
    if "projection qkvzab" in n:
        return "next layer's GDN projection (tails), BF8"
    if "output projection" in n:
        return "GDN output projection, BF8"
    return "GR pairs, router, shared expert (fixed plan), BF8"


def print_floors(cfg: dict, positions: list[int]) -> None:
    for position in positions:
        chip, per = busiest_chip(cfg, position)
        items = step_items(cfg, position, chip)
        tot = totals(items)
        print(f"\n== DRAM bytes a step, position {position} (context {position} tokens), busiest chip {chip}: "
              + ", ".join(f"chip {c} {per[c] / 1e6:.3f} MB" for c in range(CHIPS)) + f" (chip {chip} by {per[chip] - min(per):,} B)")
        print(f"{'component':<92} {'MB':>9} {'required':>9} mark  source")
        for it in items:
            req = fmt_mb(it.required) if it.required is not None else "        -"
            print(f"  [{it.group[:3]}] {it.name:<84} {fmt_mb(it.bytes)} {req}  {MARK_LETTER[it.mark]}    {it.source}")
        for g in ("gdn launches", "qsa launches", "today's ops", "step"):
            print(f"  {g:<90} {fmt_mb(tot[g])}")
        print(f"  {'without padding and repeated reads (same formats)':<90} {fmt_mb(required_total(items))}")
        bank = bank_floor_bytes(cfg, position, chip)
        print(f"  {'as eight times each launch busiest bank (strips, experts; LM head)':<90} {fmt_mb(bank)}")
        print(f"  floors (us a step):   " + "   ".join(
            f"{k} {v.value / 1e9:.0f} GB/s [{MARK_LETTER[v.mark]}]: {us(tot['step'], v.value):.1f} (banks {us(bank, v.value):.1f}, "
            f"required {us(required_total(items), v.value):.1f})" for k, v in BANDWIDTHS.items()))
        groups: dict[str, list[int]] = {}
        for it in items:
            g = groups.setdefault(summary_group(it), [0, 0])
            g[0] += it.bytes
            g[1] += it.bytes if it.required is None else it.required
        print(f"  summary by component (chip {chip}): MB, share, required MB, then us at " + ", ".join(f"{v.value / 1e9:.0f}" for v in BANDWIDTHS.values()) + " GB/s")
        for name, (b, r) in sorted(groups.items(), key=lambda kv: -kv[1][0]):
            print(f"    {name:<62} {fmt_mb(b)} {100 * b / tot['step']:5.1f} % {fmt_mb(r)}  "
                  + "  ".join(f"{us(b, v.value):7.1f}" for v in BANDWIDTHS.values()))
        n_gdn = cfg["layer_types"].count("linear_attention")
        state = 2 * n_gdn * gdn_head_bytes(cfg)["state"]
        rest = tot["step"] - state
        print(f"  with the GDN recurrent state resident in L1 (not built: {n_gdn * gdn_head_bytes(cfg)['state'] / 1e6:.1f} MB a chip): {fmt_mb(rest)} MB, "
              + ", ".join(f"{us(rest, v.value):.1f} us" for v in BANDWIDTHS.values()))


def print_serial(cfg: dict, positions: list[int], bw_name: str = "peak") -> None:
    bw = BANDWIDTHS[bw_name].value
    seen = {}
    for l in launches(cfg):
        seen.setdefault(l.cls, l)
    for position in positions:
        print(f"\n== serial chain floor a launch, position {position}, experts at {bw / 1e9:.0f} GB/s, matvecs on 40 streamers at {TILE_NS.value} ns a tile "
              f"[{MARK_LETTER[TILE_NS.mark]}: {TILE_NS.source}]")
        for cls, l in seen.items():
            ph = serial_phases(cfg, l, position, bw)
            b, bank = launch_bytes(cfg, l, position)
            print(f"  {cls:<22} serial {sum(t for _, t, _ in ph):6.1f} us   DRAM {us(b, bw):6.1f} us (banks {us(bank, bw):6.1f})   "
                  f"layers {[x.layer for x in launches(cfg) if x.cls == cls][:4]}...")
            for name, t, how in ph:
                print(f"      {name:<52} {t:6.1f}  {how}")
        wide_ns = TILE_NS.value / 2 / (110 / 40)
        wide = {cls: serial_us(cfg, l, position, bw, tile_ns=wide_ns) for cls, l in seen.items()}
        print("  sensitivity: matvecs at HiFi2 (half the HiFi4 time) spread over 110 cores: "
              + ", ".join(f"{k} {v:.1f}" for k, v in wide.items()) + " us (estimated)")
        out_rows = outside_floor(step_items(cfg, position, 0), bw)
        outside = sum(max(d, s) for _, d, s, _ in out_rows)
        dram_step = us(sum(it.bytes for it in step_items(cfg, position, 0)), bw)
        for label, ns in (("as built", TILE_NS.value), ("HiFi2 on 110 cores", wide_ns)):
            chain = sum(serial_us(cfg, l, position, bw, tile_ns=ns) for l in launches(cfg)) + sum(s for _, _, s, _ in out_rows)
            print(f"  one program streaming the next launches' weights during the chain (no boundaries), matvecs {label}: "
                  f"max(DRAM {dram_step:.1f}, token-dependent chain {chain:.1f}) = {max(dram_step, chain):.1f} us")
        for label, ns in (("as built (40 streamers, HiFi4)", TILE_NS.value), ("HiFi2 on 110 cores", wide_ns)):
            for name, pick in (("balanced banks", 0), ("busiest bank", 1)):
                launch_sum = sum(max(us(launch_bytes(cfg, l, position)[pick], bw), serial_us(cfg, l, position, bw, tile_ns=ns))
                                 for l in launches(cfg))
                print(f"  practical optimum a step, matvecs {label}, DRAM with {name}: {launch_sum:.1f} us in the launches "
                      f"+ {outside:.1f} us outside = {launch_sum + outside:.1f} us")


def print_gap(rep: dict) -> None:
    print(f"\n== gap: {rep['run']} (position {rep['position']}, busiest chip {rep['chip']}, bandwidth {rep['bandwidth']})")
    print(f"  step {rep['step_us']:.1f} us [M]; hub windows of the 48 launches {rep['sum_windows_us']:.1f} us "
          f"[M where timed, class medians or estimates elsewhere]; launch boundaries 48 x {rep['boundary_us']:.1f} = "
          f"{48 * rep['boundary_us']:.1f} us [M: NOTES.md 24, the step's gain a removed boundary]; outside the launches "
          f"{rep['outside_us']:.1f} us [derived: the rest]")
    if rep["missing_layers"]:
        print(f"  layers with no estimate (time them): {rep['missing_layers']}")
    print(f"  {'class':<22} {'n':>3} {'window':>8} {'DRAM':>7} {'banks':>7} {'serial':>7} {'practical':>9}  how")
    agg: dict[str, list] = {}
    for r in rep["rows"]:
        a = agg.setdefault(r["class"], [0, [], [], [], [], [], set()])
        a[0] += 1
        a[1].append(r["window_us"])
        a[2].append(r["dram_us"])
        a[3].append(r["dram_bank_us"])
        a[4].append(r["serial_us"])
        a[5].append(r["practical_us"])
        a[6].add(r["how"])
    for cls, a in agg.items():
        m = lambda v: statistics.median(v)
        print(f"  {cls:<22} {a[0]:>3} {m(a[1]):8.1f} {m(a[2]):7.1f} {m(a[3]):7.1f} {m(a[4]):7.1f} {m(a[5]):9.1f}  {'; '.join(sorted(a[6]))}")
    print(f"  outside the launches: measured (derived) {rep['outside_us']:.1f} us; DRAM {rep['outside_dram_us']:.1f}; practical {rep['outside_practical_us']:.1f}")
    for name, d, s, how in rep["outside_rows"]:
        print(f"      {name:<92} DRAM {d:6.1f}  serial {s:5.1f}  ({how})")
    print(f"  step floors: DRAM {rep['dram_floor_us']:.1f} us (banks {rep['dram_bank_floor_us']:.1f}); practical optimum {rep['practical_us']:.1f} us; "
          f"today at {100 * rep['dram_floor_us'] / rep['step_us']:.1f} % of the DRAM floor and {100 * rep['practical_us'] / rep['step_us']:.1f} % of the practical optimum")
    print(f"  gaps ranked by us a step (measured minus floor):")
    for name, meas, fl, gap, count in rep["gaps"]:
        print(f"      {gap:8.1f}  {name:<66} today {meas:8.1f}  floor {fl:7.1f}  ({count} launches)")
    for t in rep["timed"]:
        print(f"  timed alone: layer {t['layer']:>2} {t['kind']}: {t['alone_us']:.1f} us a launch, hub window {t['window_us']:.1f} (chip {t['chip']}), "
              f"so {t['alone_us'] - t['window_us']:.1f} us outside it when alone"
              + (f"; heads' reads done {t['heads_reads_us']:.1f} us after the hub's start" if t["heads_reads_us"] is not None else ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("floors", "serial", "gap", "all"))
    ap.add_argument("runs", nargs="*", type=Path, help="run directories (gap, all)")
    ap.add_argument("--position", type=int, action="append", help="the step's position (default 51 and 8232)")
    ap.add_argument("--bandwidth", default="peak", choices=tuple(BANDWIDTHS), help="for the serial chain's expert reads and the gap")
    ap.add_argument("--boundary-us", type=float, default=11.8, help="in-trace cost of a launch boundary (NOTES.md 24: 11.8 us measured)")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None, help="gap: write the report here too")
    a = ap.parse_args(argv)
    cfg = load_config(a.checkpoint)
    positions = a.position or [51, 8232]
    if a.cmd in ("floors", "all"):
        print_floors(cfg, positions)
    if a.cmd in ("serial", "all"):
        print_serial(cfg, positions, a.bandwidth)
    if a.cmd in ("gap", "all"):
        reps = []
        for run in a.runs:
            rep = gap_report(run, cfg, a.boundary_us, a.bandwidth)
            print_gap(rep)
            reps.append(rep)
        if a.json and reps:
            a.json.write_text(json.dumps(reps if len(reps) > 1 else reps[0], indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
