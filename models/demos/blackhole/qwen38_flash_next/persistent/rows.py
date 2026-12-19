# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The persistent layer for several rows a step (NOTES.md 8k): fixed weights read once for all rows, each expert of the
rows' union read once and applied to the rows that chose it, one hub core a row, one fabric core a chip.

    python -m models.demos.blackhole.qwen38_flash_next.persistent.rows --rows 5 --layer 2 --windows 10/30 --steps 200 --out DIR

A window is ``rows`` consecutive captured rows (the positions an MTP verify pass decodes together); two windows take turns
between steps, and the time is reported for each.  ``--windows auto`` picks them by how much their rows share experts.  Every
row is checked against layer.py's float64 reference, as if it had run alone.

Fallbacks for a first run that goes wrong: ``--row-calls`` applies the rows to a weight tile with one matmul call each instead
of one call for all.  The hubs multicast strictly one after another (measured 50 us a step faster at five rows than letting
them contend); ``--concurrent-mc`` is the contended form."""

from __future__ import annotations

import argparse
import json
import os
import struct
import threading
import time
from pathlib import Path

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench, bfp
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

MAX_ROWS, PICKS, MAX_STEPS, STAMP_WORDS = 5, 10, 200, 24
F_CB, W_CB, V_CB, ACT_CB, OUT_CB = 0, 1, 2, 3, 4  # streamers
SZ = fl.SIZES
HUB, HUB_BYTES = fl._regions([  # one row's hub; names as in layer.HUB, whose compute kernel it runs
    ("MAILBOX", 64), ("SS_OFF", 64), ("ARRIVE_OFF", 128), ("STAMP_OFF", 4 * STAMP_WORDS * MAX_STEPS), ("XIN_OFF", 8 * 2048), ("GAMMA_OFF", 8 * 4096),
    ("ONES_OFF", 2048), ("X12_OFF", 16 * SZ["X12_STRIDE"]), ("X3_OFF", 8 * SZ["X3_STRIDE"]), ("X4_OFF", 8 * SZ["X4_STRIDE"]), ("Z_OFF", 10240),
    ("GU_OFF", 4 * SZ["GU_STRIDE"]), ("SCIN_OFF", 4096), ("SVEC_OFF", 8192), ("IDS_OFF", 64), ("TOP_OFF", 5 * 128), ("UIN_OFF", MAX_ROWS * 64),
    ("UOUT_OFF", 256), ("XOUT_OFF", 2 * 8192), ("KEPT_OFF", 128), ("ATTN_OFF", 2 * 2048), ("BLKA_OFF", 2 * 2048), ("XMID_OFF", 2 * 8192),
    ("SUMS_OFF", 4 * MAX_STEPS), ("TAIL", 4096)])
FAB, FAB_BYTES = fl._regions([  # the fabric core: mailbox and counters at the hubs' offsets, then the send buffers
    ("MAILBOX", 256), ("FX12_OFF", 2 * MAX_ROWS * SZ["X12_STRIDE"]), ("FX3_OFF", MAX_ROWS * SZ["X3_STRIDE"]), ("FX4_OFF", MAX_ROWS * SZ["X4_STRIDE"]), ("FSTAMP_OFF", 8 * 4 * MAX_STEPS)])
REGION_BYTES = max(HUB_BYTES, FAB_BYTES)
# The activations on a streamer: one part a phase, the rows side by side in it, so that one multicast holds every row's share
# (bytes a row).  h is block_in whole: chip c's 20 tiles start H_STRIDE tiles after chip c - 1's.  h' is two slabs, 32 tiles each.
ACT_PARTS = {"ACT_U": 8192, "ACT_LR": 640, "ACT_BLK": 1280, "ACT_H": 4 * 1280, "ACT_HP0": 2048, "ACT_HP1": 2048}
ROW_BYTES = {"U_ROW": 8192, "LR_ROW": 640, "BLK_ROW": 1280, "H_ROW": 4 * 1280, "HP_ROW": 2048}
H_STRIDE = 20
SEMS = {"GRD": 0, "RTR": 1, "Y": 2, "GRU": 3, "GU": 4, "IDS": 5, "TURN": 6}  # 0-2 on the fabric core, 3-6 on the hubs; 0 and 1 on the caster


def act_layout(rows: int) -> dict:
    """Byte offsets of row 0's share of each part, then the rows' GO words (16 bytes apart) and the union's words."""

    out, at = {}, 0
    for name, row_bytes in ACT_PARTS.items():
        out[name] = at
        at += rows * row_bytes
    return {**out, "MR_GO": at, "MR_UNION": at + 128, "BYTES": at + 128 + 256}


def plan_act(layout: dict) -> dict:
    """``layer.fixed_plan``'s act offsets (row 0's); the shared down unit's is not used by mr_compute.cpp."""

    return {**{k: layout[k] for k in ("ACT_U", "ACT_LR", "ACT_BLK", "ACT_H")}, "ACT_HP": layout["ACT_HP0"]}


def stamp_names(pairs: int) -> list[str]:
    read = ["u out", "sumsq out", "X12", "low rank out", "z in"]
    attn = [f"a: {n}" for n in read] + ["a: block out"] if pairs == 2 else []
    return ["start"] + attn + read + ["block out", "block delivered", "X3", "logits", "ids out", "gate|up in", "h' out", "X4", "residual"]


# ------------------------------------------------------------------------------------------------ the protocol, on the host


def union_words(ids) -> list[int]:
    """mr_union.h's words for rows x 10 expert ids: id | place of the expert in row r's ten << (9 + 4 r), 15 = not chosen."""

    words: dict[int, int] = {}
    for r, row in enumerate(ids):
        for place, e in enumerate(row):
            e = int(e)
            words.setdefault(e, e | (0xFFFFF << 9))
            words[e] = words[e] & ~(0xF << (9 + 4 * r)) | (place << (9 + 4 * r))
    return list(words.values())


def place(word: int, row: int) -> int | None:
    v = (word >> (9 + 4 * row)) & 0xF
    return None if v == 0xF else v


def batches(rows: int) -> list[list[tuple[int, int]]]:
    """mr_compute.cpp's dest batches: the (output column, row) of each accumulator, at most 8 at a time."""

    cells = [(o, r) for o in range(2) for r in range(rows)]
    return [cells[i : i + 8] for i in range(0, len(cells), 8)]


def emulate_experts(h: np.ndarray, ids, scores: np.ndarray, w01: dict, w2: dict):
    """The streamers' and hubs' work for one chip's slices, as the kernels split it: every expert of the union is fetched
    once; its gate|up goes to the rows that chose it, at their place; h' = score silu(g) u; W2 accumulates into each row's
    output.  h: rows x K.  -> (y rows x N, number of fetches)."""

    words, silu = union_words(ids), lambda v: v / (1 + np.exp(-v))
    rows, half = len(ids), w01[next(iter(w01))].shape[1] // 2
    gu = np.full((rows, PICKS, 2 * half), np.nan)
    for word in words:
        weight = w01[word & 0x1FF]
        for r in range(rows):
            if (p := place(word, r)) is not None:
                gu[r, p] = h[r] @ weight
    hp = np.asarray(scores)[..., None] * silu(gu[..., :half]) * gu[..., half:]
    y = np.zeros((rows, w2[words[0] & 0x1FF].shape[1]))
    for word in words:
        weight = w2[word & 0x1FF]
        for r in range(rows):
            if (p := place(word, r)) is not None:
                y[r] += hp[r, p] @ weight
    return y, 2 * len(words)


def pick_windows(ids, rows: int) -> list[tuple[int, int]]:
    """Start rows of two pairs of windows, from each captured row's experts (rows x 10): the window whose rows share the most
    experts with the one that shares the least, and two typical ones (around the median union) that do not overlap."""

    ids = np.asarray(ids).reshape(-1, PICKS)
    by_union = sorted((len(np.unique(ids[i : i + rows])), i) for i in range(len(ids) - rows + 1))
    middle = sorted(by_union, key=lambda v: (abs(v[0] - by_union[len(by_union) // 2][0]), v[1]))
    first = middle[0][1]
    second = next(i for _, i in middle if abs(i - first) >= rows)
    return [(by_union[0][1], by_union[-1][1]), (first, second)]


def routed_ids(cap, refs: dict) -> np.ndarray:
    """Each captured row's ten experts: the float64 reference's when it was precomputed for every row (the chips follow it more
    closely than the bf16 CPU oracle's own ids, which differ on about one row in six), else the oracle's."""

    n = len(cap["indices"].reshape(-1, PICKS))
    if all(k in refs for k in range(n)):
        return np.stack([np.asarray(refs[k]["ids"]) for k in range(n)])
    return cap["indices"].reshape(-1, PICKS)


def per_window(stamps, mhz: float) -> list[dict]:
    """The time from a step's start to the next step's, by the window the step decoded (even steps, odd steps): the slowest hub's
    median and p99 over the warm steps."""

    out = []
    for turn in (0, 1):
        worst = {"median": 0.0, "p99": 0.0}
        for st in stamps:
            st = np.array(st, dtype=np.int64)
            d = (np.diff(st[:, 0]) % (1 << 32) / mhz)[min(10, len(st) // 4 * 2) :]
            d = d[turn::2]  # the first warm step is even
            if len(d) and np.median(d) > worst["median"]:
                worst = {"median": float(np.median(d)), "p99": float(np.percentile(d, 99))}
        out.append(worst)
    return out


def exchange_split(r: dict, names: list[str], hubs: int, pairs: int) -> dict:
    """Each exchange's segment on chip 0, split at the first fabric core's two stamps (median over the warm steps, us): from the
    slowest hub's own share going out until every share is in the send buffers ("shares": the streamers' matvecs and tile writes),
    the forward sends and local copies ("send"), and from there until the slowest hub has every chip's copy ("arrive")."""

    mhz, warm = r["mhz"], 10
    hub = np.array(r["stamps"][:hubs], dtype=np.int64)  # chip 0's hubs: [hub, step, stamp]
    fab = np.array(r["fab"][0][0], dtype=np.int64)  # chip 0, fabric core 0: [step, exchange, 2]
    d = lambda a, b: float(np.median(((a - b) % (1 << 32))[warm:])) / mhz
    marks = {"a: X12": ("a: sumsq out", "a: X12"), "X12": ("sumsq out", "X12"), "X3": ("block delivered", "X3"), "X4": ("h' out", "X4")}
    order = (["a: X12"] if pairs == 2 else []) + ["X12", "X3", "X4"]
    out = {}
    for x, name in enumerate(order):
        before, after = (names.index(m) for m in marks[name])
        out[name] = {"shares": round(d(fab[:, x, 0], hub[:, :, before].max(axis=0)), 1), "send": round(d(fab[:, x, 1], fab[:, x, 0]), 1),
                     "arrive": round(d(hub[:, :, after].max(axis=0), fab[:, x, 1]), 1)}
    return out


def hub_stagger(r: dict, names: list[str], hubs: int) -> dict:
    """How long after chip 0's first hub its last hub reaches each mark (median over the warm steps, us): the hubs of a chip take
    turns to multicast, and the streamers start a phase when the last row's input is there."""

    st = np.array(r["stamps"][:hubs], dtype=np.int64)  # [hub, step, stamp]; names[j] is stamp j
    rel = ((st - st[:1] + (1 << 31)) % (1 << 32)) - (1 << 31)
    spread = np.median((rel.max(axis=0) - rel.min(axis=0))[10:], axis=0) / r["mhz"]
    return {n: round(float(spread[j]), 1) for j, n in enumerate(names) if n.endswith("out") or n.endswith("delivered")}


def cast_split(r: dict, names: list[str], hubs: int, pairs: int) -> dict:
    """Chip 0's caster, an event (median over the warm steps, us): "hand" from the first hub's stamp after handing its share in
    until every row's share is there (events whose hubs stamp them), "cast" from then until the data and the GO words have left."""

    mhz, warm = r["mhz"], 10
    hub = np.array(r["stamps"][:hubs], dtype=np.int64)  # [hub, step, stamp]
    cast = np.array(r["cast"][0], dtype=np.int64)  # [step, event, 2]
    d = lambda a, b: round(float(np.median(((a - b + (1 << 31)) % (1 << 32) - (1 << 31))[warm:])) / mhz, 1)
    first = lambda mark: hub[0, :, names.index(mark)] + (((hub[:, :, names.index(mark)] - hub[:1, :, names.index(mark)] + (1 << 31)) % (1 << 32)) - (1 << 31)).min(axis=0)
    read = ["u", "low rank"]
    events = ([f"a: {n}" for n in read] if pairs == 2 else []) + read + ["block", "h", "union", "h' 0", "h' 1"]
    marks = {"a: u": "a: u out", "a: low rank": "a: low rank out", "u": "u out", "low rank": "low rank out", "block": "block out"}
    out = {}
    for e, name in enumerate(events):
        out[name] = {**({"hand": d(cast[:, e, 0], first(marks[name]))} if name in marks else {}), "cast": d(cast[:, e, 1], cast[:, e, 0])}
    return out


def streamer_outputs(plan_j, j: int, rows: int, pairs: int):
    """Where a streamer's outputs go: ([(offset, word)] for the fixed units, the offset of its W01 output for place 0, the
    offset of its first y column).  word: bit 0 the fabric core, bits 1-3 DONE + 1, the rest the bytes between rows."""

    out = []
    for p in range(2 * pairs + 2):
        outs = [o for q, _, offs, _ in plan_j if q == p for o in offs]
        for i, (name, off) in enumerate(outs):
            last = i == len(outs) - 1
            if name.startswith("X12"):
                out.append((FAB["FX12_OFF"] + int(name[3:]) * rows * SZ["X12_STRIDE"] + off, 1 | (SEMS["GRD"] + 1 if last else 0) << 1 | SZ["X12_STRIDE"]))
            elif name == "X3":
                out.append((FAB["FX3_OFF"] + off, 1 | (SEMS["RTR"] + 1 if last else 0) << 1 | SZ["X3_STRIDE"]))
            elif name == "Z":
                out.append((HUB["Z_OFF"] + off, (SEMS["GRU"] + 1 if last else 0) << 1))
            else:
                out.append((HUB["GU_OFF"] + off, 0))  # the shared expert's; DONE is raised after the routed ones
    n, c = divmod(j, 4)
    return out, HUB["GU_OFF"] + fl.gu_offset(c, n, 0), FAB["FX4_OFF"] + 2 * j * 128


# ------------------------------------------------------------------------------------------------ device


class RowsLayer:
    def __init__(self, mesh, layer: int, rows: int, opts: dict, weights: dict | None = None):
        """``weights``: another instance's weight tensors for the same layer and pairs (the strips do not depend on the rows)."""

        self.mesh, self.rows, self.opts, self.pairs = mesh, rows, opts, opts["pairs"]
        if not 2 <= rows <= MAX_ROWS:
            raise ValueError(f"2 to {MAX_ROWS} rows; one row runs layer.py")
        self.w = fl.Weights(layer, self.pairs)
        self.geo = bench.geometry(mesh, fl.R)
        cx, cy = self.geo.ctrl
        near = sorted(self.geo.idle, key=lambda c: (abs(c[0] - cx) + abs(c[1] - cy), c))
        # one fabric core a channel (row r uses core r % fabs), then one hub a row
        # the hubs sit nearest; a second fabric core comes after them (placed before them it cost 8 us a step, 2026-12-17)
        self.fabs, self.hubs = [self.geo.ctrl, *near[rows : rows + opts["fabs"] - 1]], near[:rows]
        self.fab = self.fabs[0]
        # one core multicasts every row's share of a phase (mr_caster.cpp); without it the hubs multicast their own in turn
        self.caster = near[rows + opts["fabs"] - 1] if opts.get("caster", True) else None
        self.act_l = act_layout(rows)
        self.plan = fl.fixed_plan(self.pairs, rows, plan_act(self.act_l), H_STRIDE)
        fixed, self.info, T = fl.fixed_banks(self.w, self.plan)
        self.experts = 1 if bench.MOCK else fl.EXPERTS
        t0 = time.time()
        if weights is None:
            gam = np.stack([np.concatenate([fl.slab(g) for g in self.w.gamma(c)], 1) for c in range(fl.RING)])[:, None]
            experts = torch.zeros((fl.RING, 1, 32, fl.S * fl.SHARE * 32), dtype=torch.bfloat16) if bench.MOCK else fl.expert_banks(self.w)
            weights = {"f": fl.per_chip(mesh, torch.from_numpy(fixed), ttnn.bfloat16, fl.bank_config(T)),
                       "gamma": fl.per_chip(mesh, torch.from_numpy(gam.copy()), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG),
                       "w": fl.per_chip(mesh, experts, ttnn.bfloat4_b, fl.bank_config(fl.R * fl.SHARE * self.experts))}
        self.weights = weights
        self.t = dict(weights)
        self.load_s = time.time() - t0
        self.t["region"] = fl.sharded_l1(mesh, [*self.fabs, *self.hubs, *([self.caster] if self.caster else [])], REGION_BYTES)
        self.t["act"] = fl.sharded_l1(mesh, self.geo.streamers, self.act_l["BYTES"])
        self.base, self.act = self.t["region"].buffer_address(), self.t["act"].buffer_address()

    def program(self, steps: int, check: bool):
        geo, t, o, P, M = self.geo, self.t, self.opts, self.pairs, self.rows
        noc = geo.noc
        st, hubs, F = bench.crs(geo.streamers), bench.crs(self.hubs), len(self.fabs)
        full = bench.crs([(x, y) for y in range(geo.grid[1]) for x in range(geo.grid[0])])
        sems = [fp.semaphore_descriptor(i, full) for i in SEMS.values()]
        maxu, wslots = PICKS * M, min(PICKS * M, 20)
        fmt = {"f": (ttnn.float32, 4096), "b": (ttnn.bfloat16, 2048)}
        cbs = [fp.cb_descriptor(i, *fmt[f], n, hubs) for i, f, n in fl.HUB_CBS.values()]
        for total in sorted({n for _, n in self.info}):
            group = bench.crs([c for c, (_, n) in zip(geo.streamers, self.info) if n == total])
            cbs.append(fp.cb_descriptor(F_CB, ttnn.bfloat16, 2048, total, group))
        cbs += [fp.cb_descriptor(W_CB, ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, 20 * wslots, st),
                fp.cb_descriptor(V_CB, ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, 10 * maxu, st),
                fl.tiny_cb(ACT_CB, ttnn.bfloat16, 64, 4, st), fl.tiny_cb(OUT_CB, ttnn.float32, 128, 16, st)]
        payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
        names = {**HUB, **{k: v for k, v in FAB.items() if k != "MAILBOX"}, **{k: v for k, v in self.act_l.items() if k != "BYTES"}, **ROW_BYTES, **SZ,
                 "MASK_OFF": 0, "MAX_PAYLOAD": payload, "PAIRS": P, "LAYERS": 1, "ROWS": M, "STAMP_WORDS": STAMP_WORDS, "FABS": F,
                 "GAMMA_ADDRS": t["gamma"].buffer_address(), **{k: v[0] for k, v in fl.HUB_CBS.items()}}
        defines = [(k, str(v)) for k, v in names.items()] + ([("CHECK_STEPS", "1")] if check else [])
        if o.get("x12_probe"):
            defines.append(("X12_PROBE", str(3 * 1408)))
        raising = lambda phase: len({j for j in range(fl.S) for (q, *_r) in self.plan[j] if q == phase})
        if any((raising(2 * p), raising(2 * p + 1)) != (raising(0), raising(1)) for p in range(P)):
            raise RuntimeError("the pairs share their DONE counters, so the same number of cores must raise them")
        a = {k: v // 64 for k, v in self.act_l.items()}
        union, go = self.act + self.act_l["MR_UNION"], self.act + self.act_l["MR_GO"]
        hub_xy = [v for h in self.hubs for v in noc[h]]
        reader_rt, compute_rt, writer_rt = [], [], []
        for j, core in enumerate(geo.streamers):
            c = ttnn.CoreCoord(*core)
            off, total = self.info[j]
            reader_rt.append((c, [steps, j // fl.R, total, union, go, t["f"].buffer_address() + off * 2048,
                                  t["w"].buffer_address() + (j % fl.R) * self.experts * fl.SHARE * bfp.BFP4_TILE_BYTES]))
            units = [[u for q, u, _, _ in self.plan[j] if q == p] for p in range(2 * P + 2)]
            compute_rt.append((c, [steps, self.act, union, go, a["ACT_H"] + H_STRIDE * (j % 4), *[len(u) for u in units], *[u.word for us in units for u in us]]))
            fixed, gu, y = streamer_outputs(self.plan[j], j, M, P)
            writer_rt.append((c, [steps, self.base, 0, 0, union, go, gu, y, len(fixed), *hub_xy, *[v for f in self.fabs for v in noc[f]], *[v for e in fixed for v in e]]))
        fidelity = getattr(ttnn.MathFidelity, o["fidelity"])
        lines_links = gr_fold.line(self.mesh).links
        rows_define = [("ROWS", str(M)), ("FABS", str(F))] + ([("GATE_SIGMOID_FAST", "1")] if o.get("gate_sigmoid") == "fast" else [])
        if lines_links < F:
            raise RuntimeError(f"{F} fabric cores need {F} links between neighbours; the line offers {lines_links}")
        if self.caster:
            defines.append(("CASTER", "1"))
        elif o["serial_mc"]:
            defines.append(("SERIAL_MC", "1"))
        strides = [("STR_U", "U_ROW"), ("STR_LR", "LR_ROW"), ("STR_BLK", "BLK_ROW"), ("STR_H", "H_ROW")]
        compute_defines = rows_define + [(k, str(ROW_BYTES[v] // 64)) for k, v in strides] + ([("ROW_CALLS", "1")] if o["row_calls"] else [])
        rects_of = lambda core: [v for x0, y0, x1, y1, dests, _ in geo.rects
                                 for v in (*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, int(x0 <= noc[core][0] <= x1))]
        lines = gr_fold.line(self.mesh)
        self.links = lines.links
        out = ttnn.MeshProgramDescriptor()
        for rank, (coordinate, node) in enumerate(lines.ranks()):
            hub_rt = []
            for r, h in enumerate(self.hubs):
                after = noc[self.caster] if self.caster else noc[self.hubs[(r + 1) % M]]
                hub_rt.append((ttnn.CoreCoord(*h), [steps, rank, self.base, self.act, r, *noc[self.fabs[r % F]], *noc[self.hubs[0]], raising(1), fl.S, *after, len(geo.rects), *rects_of(h)]))
            ct = fp.accessor_args(t["gamma"])
            kernels = [
                fp.reader_kernel(f"{fl.KDIR}/mr_reader.cpp", st, [F_CB, W_CB, V_CB, 10, o["f_depth"], o["w_depth"], o["f_depth_w"], wslots, maxu, 2 * P + 5, 2 * P + 3], reader_rt, defines=rows_define),
                fp.compute_kernel(f"{fl.KDIR}/mr_compute.cpp", st, [F_CB, W_CB, V_CB, ACT_CB, OUT_CB, a["ACT_HP0"], a["ACT_HP1"], P, maxu], compute_rt, compute_defines,
                                  fidelity=fidelity, fp32_dest=True, dst_full_sync=True),
                fp.writer_kernel(f"{fl.KDIR}/mr_writer.cpp", st, [OUT_CB, 2 * P + 5, 2 * P + 3], writer_rt, defines=rows_define + [("X4_STRIDE", str(SZ["X4_STRIDE"]))]),
                fp.compute_kernel(f"{fl.KDIR}/fl_hub_compute.cpp", hubs, [], [(ttnn.CoreCoord(*h), [steps, self.base, rank]) for h in self.hubs], defines,
                                  fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True, unpack_to_dest_fp32=[fl.HUB_CBS[k][0] for k in fl.UNPACK_TO_DEST]),
                fp.reader_kernel(f"{fl.KDIR}/mr_hub_dm.cpp", hubs, ct, hub_rt, defines=defines),
                fp.writer_kernel(f"{fl.KDIR}/mr_hub_dm.cpp", hubs, ct, hub_rt, defines=defines),
            ]
            if self.caster:
                kernels.append(fp.writer_kernel(f"{fl.KDIR}/mr_caster.cpp", bench.crs([self.caster]), [],
                                                [(ttnn.CoreCoord(*self.caster), [steps, self.act, self.base, len(geo.rects), *rects_of(self.caster)])], defines=defines))
            # GRD and RTR are raised by the streamers and by the hubs of a fabric core's own rows (sumsq, block_in), Y by the streamers
            fab_rt = []
            for k in range(F):
                mine = [r for r in range(M) if r % F == k]
                rows_xy = [v for r in mine for v in (r, *noc[self.hubs[r]])] + [0] * (3 * (5 - len(mine)))
                fab_rt.append([steps, rank, self.base, raising(0) + len(mine), raising(2 * P) + len(mine), fl.S, len(mine), *rows_xy])

            def fabric(connections):
                ks = []
                for k, (fwd, bwd) in enumerate(connections):
                    core, cores = ttnn.CoreCoord(*self.fabs[k]), bench.crs([self.fabs[k]])
                    ks += [fp.reader_kernel(f"{fl.KDIR}/mr_fabric.cpp", cores, [], [(core, fab_rt[k] + list(bwd))], defines=defines),
                           fp.writer_kernel(f"{fl.KDIR}/mr_fabric.cpp", cores, [], [(core, fab_rt[k] + list(fwd))], defines=defines)]
                return ks

            seed = fp.program_descriptor(kernels + fabric([([], [])] * F), cbs=cbs, semaphores=sems)
            connections = []
            for k in range(F):  # fabric core k sends on link k of each neighbour pair
                core = ttnn.CoreCoord(*self.fabs[k])
                bwd = ttnn.setup_fabric_connection(node, lines.nodes[rank - 1], k, seed, core) if rank > 0 else []
                fwd = ttnn.setup_fabric_connection(node, lines.nodes[rank + 1], k, seed, core) if rank + 1 < fl.RING else []
                connections.append((fwd, bwd))
            out[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
                kernels=kernels + fabric(connections), semaphores=list(seed.semaphores), cbs=list(cbs))
        return out

    # ---- L1 access
    def poke(self, dev, core, off, data: bytes):
        for i in range(0, len(data), 4096):
            ttnn.cluster.write_to_core(dev, *self.geo.noc[core], self.base + off + i, data[i : i + 4096])

    def peek(self, dev, core, off, n, dtype=np.float32):
        raw = b"".join(ttnn.cluster.read_from_core(dev, *self.geo.noc[core], self.base + off + i, min(4096, n - i)) for i in range(0, n, 4096))
        if dtype == "bf16":
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float().numpy()
        return np.frombuffer(raw, dtype=dtype)

    def run(self, windows, attn, steps: int, timeout: float, check: bool) -> dict:
        """windows: two lists of ``rows`` residuals; attn: the attention outputs of the same rows."""

        devs = self.geo.device_ids
        bf = lambda v: torch.from_numpy(np.ascontiguousarray(v)).bfloat16().view(torch.int16).numpy().tobytes()
        prog = self.program(steps, check)
        if not bench.MOCK:
            ones = np.zeros((4, 16, 16), np.float32)
            ones[:, 0] = 1.0
            for c, d in enumerate(devs):
                part = lambda v: v[..., 640 * c : 640 * (c + 1)]
                for f in self.fabs:
                    for off in (0, HUB["ARRIVE_OFF"], HUB["ARRIVE_OFF"] + 64):
                        self.poke(d, f, off, bytes(64))
                for r, h in enumerate(self.hubs):
                    xin, stand_in = np.zeros((2, 4, 1024), np.float32), np.zeros((2, 1024), np.float32)
                    for i in (0, 1):
                        xin[i, :, :640] = part(windows[i][r].reshape(4, 2560))
                        stand_in[i, :640] = part(attn[i][r])
                    self.poke(d, h, HUB["XIN_OFF"], bf(xin))
                    self.poke(d, h, HUB["ATTN_OFF"], bf(stand_in))
                    self.poke(d, h, HUB["ONES_OFF"], bf(ones))
                    for off, n in (("MAILBOX", 64), ("ARRIVE_OFF", 128), ("TOP_OFF", 640), ("SCIN_OFF", 4096), ("SVEC_OFF", 8192)):
                        self.poke(d, h, HUB[off], bytes(n))
                for core in self.geo.streamers:
                    ttnn.cluster.write_to_core(d, *self.geo.noc[core], self.act + self.act_l["MR_GO"], bytes(128 + 256))
        ttnn.generic_op(list(self.t.values()), prog)
        if bench.MOCK:
            ttnn.synchronize_device(self.mesh)
            return {"compiled_only": True}
        ack = lambda d, h: struct.unpack("<I", ttnn.cluster.read_from_core(d, *self.geo.noc[h], self.base + 4, 4))[0]
        t0 = time.perf_counter()
        for d in devs:
            for h in self.hubs:
                ttnn.cluster.write_to_core_immediate(d, *self.geo.noc[h], self.base, struct.pack("<I", steps))
        deadline = time.monotonic() + timeout
        while not all(ack(d, h) >= steps for d in devs for h in self.hubs):
            if time.monotonic() > deadline:
                self.post_mortem(devs, ack)
                os._exit(3)
            time.sleep(0.0005)
        host_s = time.perf_counter() - t0
        th = threading.Thread(target=ttnn.synchronize_device, args=(self.mesh,), daemon=True)
        th.start()
        th.join(timeout)
        if th.is_alive():
            print("WATCHDOG: acked but the program did not finish; exiting 3 for a board reset", flush=True)
            os._exit(3)
        n = len(stamp_names(self.pairs))
        res = {"host_s": host_s, "mhz": bench.wall_clock_mhz(devs[0], *self.geo.noc[self.hubs[0]]), "stamps": [], "sums": [], "rows": {}}
        for d in devs:
            for h in self.hubs:
                res["stamps"].append(self.peek(d, h, HUB["STAMP_OFF"], 4 * STAMP_WORDS * steps, np.uint32).reshape(steps, STAMP_WORDS)[:, :n].astype(np.int64).tolist())
                res["sums"].append(self.peek(d, h, HUB["SUMS_OFF"], 4 * steps, np.uint32).tolist())
        # the fabric cores' two stamps an exchange, with the hubs' stamps of the same chip (one wall clock a chip)
        nx = self.pairs + 2
        res["fab"] = [[self.peek(d, f, FAB["FSTAMP_OFF"], 8 * nx * steps, np.uint32).reshape(steps, nx, 2).astype(np.int64).tolist() for f in self.fabs] for d in devs]
        ph = 2 * self.pairs + 5  # the caster's two stamps an event: every row's share in, data and GO sent
        res["cast"] = [self.peek(d, self.caster, HUB["STAMP_OFF"], 8 * ph * steps, np.uint32).reshape(steps, ph, 2).astype(np.int64).tolist() for d in devs] if self.caster else []
        for turn in {(steps - 1) & 1, max(steps - 2, 0) & 1}:
            for r, h in enumerate(self.hubs):
                res["rows"][(turn, r)] = {
                    "residual": np.concatenate([self.peek(d, h, HUB["XOUT_OFF"] + 8192 * turn, 8192, "bf16").reshape(4, 1024)[:, :640] for d in devs], axis=1).reshape(-1),
                    "block": np.concatenate([self.peek(d, h, HUB["X3_OFF"] + (turn * 4 + c) * SZ["X3_STRIDE"], 1280, "bf16") for c, d in enumerate(devs)]),
                    "ids": [self.peek(d, h, HUB["KEPT_OFF"] + 64 * turn, 40, np.uint32) for d in devs]}
        return res

    def release_l1(self):
        for name in ("region", "act"):
            ttnn.deallocate(self.t.pop(name))

    def post_mortem(self, devs, ack):
        print("WATCHDOG: steps not acked; exiting 3 for a board reset", flush=True)
        names = stamp_names(self.pairs)
        for d in devs:
            for r, h in enumerate(self.hubs):
                st = self.peek(d, h, HUB["STAMP_OFF"], 8 * STAMP_WORDS, np.uint32).reshape(2, STAMP_WORDS)
                k = int(np.count_nonzero(st[0][: len(names)]))
                print(f"chip {d} row {r}: ack {ack(d, h)}, step 0 reached '{names[k - 1] if k else None}', step 1 {int(np.count_nonzero(st[1]))} stamps, "
                      f"arrivals {self.peek(d, h, HUB['ARRIVE_OFF'], 128, np.uint32)[[0, 16]].tolist()}, union {self.peek(d, h, HUB['UOUT_OFF'], 8, np.uint32).tolist()}", flush=True)
            gos = {tuple(np.frombuffer(ttnn.cluster.read_from_core(d, *self.geo.noc[c], self.act + self.act_l["MR_GO"], 16 * self.rows), np.uint32)[::4].tolist()) for c in self.geo.streamers}
            print(f"  GO on the streamers, a word a row: {sorted(gos)}; the fabric core's exchange {self.peek(d, self.fab, 8, 4, np.uint32).tolist()}", flush=True)


def precompute(a) -> None:
    """The float64 reference of every captured row, saved beside the captures (no device: run it before a chip window)."""

    for layer in (int(v) for v in a.layers.split(",")):
        cap = np.load(f"{a.captures}/layer{layer}.npz")
        xs, w, out = cap["residual" if a.pairs == 1 else "attn_residual"], fl.Weights(layer, a.pairs), {}
        for k in range(len(xs)):
            out.update({f"{k}|{name}": v for name, v in fl.reference(w, xs[k], cap["attn_out"][k]).items()})
        np.savez(f"{a.captures}/refs-p{a.pairs}-layer{layer}.npz", **out)
        print(f"references: pairs {a.pairs} layer {layer}, {len(xs)} rows", flush=True)


def measure(lay, cap, refs, layer: int, pair, steps: int, check: bool, a, out: Path) -> bool:
    """One launch: ``steps`` steps alternating the pair's two windows.  -> whether it passed (see ``passed`` below)."""

    xs, names = cap["residual" if a.pairs == 1 else "attn_residual"], stamp_names(a.pairs)
    windows = [list(range(s, s + lay.rows)) for s in pair]
    r = lay.run([[xs[k] for k in win] for win in windows], [[cap["attn_out"][k] for k in win] for win in windows], steps, a.timeout, check)
    if r.get("compiled_only"):
        print(f"compiled {lay.rows} rows", flush=True)
        return True
    timing = fl.stamp_stats(r["stamps"], r["mhz"], names)
    rec = {"layer": layer, "pairs": a.pairs, "rows": lay.rows, "windows": windows, "steps": steps, "check": check, "opts": lay.opts, "mhz": r["mhz"],
           "host_us_per_step": r["host_s"] * 1e6 / steps, "timing": timing, "per_window": per_window(r["stamps"], r["mhz"]), "results": {}}
    bad = []
    if check:
        sums = np.array(r["sums"])
        bad = [int(v) for v in np.nonzero(np.any(sums != sums[:, [(steps - 1) - ((steps - 1 - i) & 1) for i in range(steps)]], axis=0))[0]]
        rec["steps_with_a_different_checksum"] = bad
    unions, save = {}, {"stamps": np.array(r["stamps"])}
    for (turn, i), g in sorted(r["rows"].items()):
        k = windows[turn][i]
        if k not in refs:
            refs[k] = fl.reference(lay.w, xs[k], cap["attn_out"][k])
        ref = refs[k]
        unions.setdefault(turn, set()).update(g["ids"][0].tolist())
        rec["results"][f"{turn}:{k}"] = {
            "block_in": bench.compare(g["block"], ref["block"]), "residual_out": bench.compare(g["residual"], ref["residual"]),
            "residual_update": bench.compare(g["residual"] - ref["mid"], ref["update"]), "ids": g["ids"][0].tolist(), "ids_ref": ref["ids"].tolist(),
            "chips_agree": all(np.array_equal(v, g["ids"][0]) for v in g["ids"])}
        save[f"w{turn}_r{k}"] = g["residual"]
    rec["union"] = {str(t): len(u) for t, u in unions.items()}
    res = list(rec["results"].values())
    worst_block, sets = max(q["block_in"]["rms_rel"] for q in res), sum(sorted(q["ids"]) == sorted(q["ids_ref"]) for q in res)
    # a near-tie may swap one row's tenth expert, which moves that row's output but not its block input
    right = [q["residual_out"]["rms_rel"] for q in res if sorted(q["ids"]) == sorted(q["ids_ref"])]
    passed = not bad and all(q["chips_agree"] for q in res) and worst_block < 1e-2 and sets >= len(res) - 2 and max(right, default=1.0) < 1e-2
    rec["passed"] = passed
    name = f"rows{lay.rows}-p{a.pairs}-layer{layer}-w{pair[0]}-{pair[1]}-s{steps}{'-check' if check else ''}"
    np.savez(out / f"{name}.npz", **save)
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(f"== {'PASS' if passed else 'WRONG'} {name}: {len(res)} rows, top-10 set equals float64 on {sets}, chips agree {all(q['chips_agree'] for q in res)}, block rms max {worst_block:.2e}, "
          f"residual rms median {np.median([q['residual_out']['rms_rel'] for q in res]):.2e} max {max(q['residual_out']['rms_rel'] for q in res):.2e}"
          + (f", steps with a different checksum {bad[:8]}" if check else ""), flush=True)
    if steps >= 20:
        print("==   " + ("(checksums on: not a timing) " if check else "") + "; ".join(
            f"rows {w[0]}-{w[-1]}, {rec['union'].get(str(i))} experts: {t['median']:.2f} us a step (p99 {t['p99']:.2f}), {t['median'] / lay.rows:.2f} a row"
            for i, (w, t) in enumerate(zip(windows, rec["per_window"]))) + f"; host clock {rec['host_us_per_step']:.2f} over both", flush=True)
        if not check:
            print("   segments, chip 0 row 0", timing[0]["segments"], flush=True)
            print(f"   segments, chip 0 row {lay.rows - 1}", timing[lay.rows - 1]["segments"], flush=True)
            print("   exchanges", exchange_split(r, names, len(lay.hubs), a.pairs), flush=True)
            print("   last hub after first", hub_stagger(r, names, len(lay.hubs)), flush=True)
            if r["cast"]:
                print("   caster", cast_split(r, names, len(lay.hubs), a.pairs), flush=True)
    return passed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="2")
    ap.add_argument("--pairs", type=int, default=2, choices=(1, 2))
    ap.add_argument("--rows", default="5", help="comma list of rows a step, 2 to 5")
    ap.add_argument("--windows", default="auto", help="auto, or a comma list of A/B: even steps decode rows A, A+1, ..., odd steps B, B+1, ...")
    ap.add_argument("--steps", default="200")
    ap.add_argument("--modes", default="time", help="check (a checksum of every step: slower, not a timing), time, or check,time")
    ap.add_argument("--precompute", action="store_true", help="no device: save the references of every captured row and exit")
    ap.add_argument("--fabs", type=int, default=2, choices=(1, 2), help="fabric cores a chip, one a channel of the links (2: 3 to 5 us a step faster at five rows)")
    ap.add_argument("--fab-after-hubs", action="store_true", help="the only placement since 2026-12-18; kept so older command lines still run")
    ap.add_argument("--gate-sigmoid", default="accurate", choices=("accurate", "fast"), help="fast: the bf16-accurate exp and one Newton step")
    ap.add_argument("--x12-probe", action="store_true", help="TIMING PROBE, wrong results: the gated-residual exchange carries a quarter of its payload")
    ap.add_argument("--no-caster", action="store_true", help="the hubs multicast their own rows' shares (in strict turn unless --concurrent-mc)")
    ap.add_argument("--row-calls", action="store_true")
    ap.add_argument("--serial-mc", action="store_true", help="the default since 2026-12-18; kept so older command lines still run")
    ap.add_argument("--concurrent-mc", action="store_true", help="the hubs multicast without taking turns (as first built; slower)")
    ap.add_argument("--captures", default=os.path.expanduser("~/flash-next-persistent/captures-attn"))
    ap.add_argument("--out", default="")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--fidelity", default="HiFi4")
    ap.add_argument("--f-depth", type=int, default=1)
    ap.add_argument("--w-depth", type=int, default=3)
    ap.add_argument("--f-depth-w", type=int, default=1)
    a = ap.parse_args(argv)
    if a.precompute:
        return precompute(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bench.require_clone_ttnn()
    opts = {"pairs": a.pairs, "f_depth": a.f_depth, "w_depth": a.w_depth, "f_depth_w": a.f_depth_w, "fidelity": a.fidelity, "row_calls": a.row_calls, "serial_mc": not a.concurrent_mc, "fabs": a.fabs, "gate_sigmoid": a.gate_sigmoid, "x12_probe": a.x12_probe, "caster": not a.no_caster}
    ok = True
    mesh = bench.open_mesh()
    try:
        for layer in (int(v) for v in a.layers.split(",")):
            cap = np.load(f"{a.captures}/layer{layer}.npz")
            refs, weights = fl.saved_references(a.captures, layer, a.pairs), None
            for rows in (int(v) for v in a.rows.split(",")):
                lay = RowsLayer(mesh, layer, rows, opts, weights)
                if weights is None:
                    print(f"layer {layer}: weights on the mesh in {lay.load_s:.1f} s; {len(refs)} saved references; fabric links between neighbours: {gr_fold.line(mesh).links}", flush=True)
                weights = lay.weights
                pairs = pick_windows(routed_ids(cap, refs), rows) if a.windows == "auto" else [tuple(int(v) for v in p.split("/")) for p in a.windows.split(",")]
                for pair in pairs:
                    for steps in (int(v) for v in a.steps.split(",")):
                        if not 1 <= steps <= MAX_STEPS:
                            raise SystemExit(f"1 to {MAX_STEPS} steps")
                        for mode in a.modes.split(","):
                            ok &= measure(lay, cap, refs, layer, pair, steps, mode == "check", a, out)
                lay.release_l1()
            for t in weights.values():
                ttnn.deallocate(t)
    finally:
        bench.close_mesh(mesh)
    if not ok:
        raise SystemExit(4)  # a launch finished with a wrong result: the window script tells this from a hang (3)


if __name__ == "__main__":
    main()
