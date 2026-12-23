# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The functional layer as one persistent program per chip of the 1x4 line (NOTES.md 8e), in two scopes:

  --pairs 1   GR read + MoE + GR write (the MLP's gated-residual pair)
  --pairs 2   attention GR read -> a captured attention output -> GR write -> MLP GR read -> MoE -> GR write

    python -m models.demos.blackhole.qwen38_flash_next.persistent.layer --pairs 2 --layer 2 --rows 50/17 --steps 200 --out DIR

Every weight is the checkpoint's, streamed from DRAM in every step: the fixed ones in bf16, all 512 experts' hidden-unit
slices in bfp4_b (routing is decided on the chips, so every expert must be there).  The input is a captured residual
rows (capture.py): two rows take turns, even and odd steps, so a kernel that reads stale data cannot pass.  A step
writes the new residual beside its input.  The last two steps' outputs are checked against a float64 evaluation of the
layer on the same weights, and --check runs also compare a checksum of every step with its row's."""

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
from models.demos.blackhole.qwen38_flash_next.persistent import bench, bfp, layout
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = bench.KDIR
RING, BANKS, R = 4, 8, 5
S = BANKS * R  # streamers
EXPERTS, SHARE, N_SEL = 512, 30, 10
H_LOCAL = 640  # hidden values a chip
MAX_STEPS = 256
MAX_LAYERS = 8
F_CB, W_CB, ACT_CB, OUT_CB = 0, 1, 2, 3  # streamers
HUB_CBS = {  # name: (index, format, pages, page bytes)
    "CB_VF": (0, "f", 1), "CB_VG": (1, "f", 1), "CB_VB": (2, "b", 1), "CB_TOK": (3, "b", 4), "CB_U": (4, "b", 4),
    "CB_X2": (5, "f", 4), "CB_SS": (6, "f", 4), "CB_RC": (7, "f", 1), "CB_SUM": (8, "f", 2), "CB_LR": (9, "b", 1),
    "CB_INJ": (10, "f", 1), "CB_BLK": (11, "b", 1), "CB_LOG": (12, "f", 1), "CB_SC": (13, "f", 2), "CB_HP": (14, "b", 2),
    "CB_XO": (15, "b", 4), "CB_VH": (16, "f", 1), "CB_XM": (17, "b", 4),
}
UNPACK_TO_DEST = ("CB_VF",)


def _regions(items, align=64):
    out, at = {}, 0
    for name, size in items:
        out[name] = at
        at += -(-size // align) * align
    return out, at


HUB, HUB_BYTES = _regions([
    ("MAILBOX", 64), ("STAMP_OFF", 128 * MAX_STEPS), ("XIN_OFF", 8 * 2048), ("GAMMA_OFF", 8 * 4096), ("ONES_OFF", 2048),
    ("MASK_OFF", 4096), ("X12_OFF", 16 * 5696), ("X3_OFF", 8 * 3456), ("X4_OFF", 8 * 10240), ("Z_OFF", 10240),
    ("GU_OFF", 4 * 14080), ("SCIN_OFF", 4096), ("SVEC_OFF", 8192), ("IDS_OFF", 64), ("XOUT_OFF", 2 * MAX_LAYERS * 8192), ("KEPT_OFF", 2 * MAX_LAYERS * 64), ("TOP_OFF", 5 * 128), ("ATTN_OFF", 2 * MAX_LAYERS * 2048), ("BLKA_OFF", 2 * 2048), ("XMID_OFF", 2 * 8192), ("SUMS_OFF", 4 * MAX_STEPS), ("TAIL", 4096),
])
ACT, ACT_BYTES = _regions([
    ("ACT_U", 8192), ("ACT_LR", 1024), ("ACT_BLK", 3072), ("ACT_H", 6144), ("ACT_HP", 4096), ("ACT_IDS", 64), ("ACT_GO", 64),
])
SIZES = {"X12_STRIDE": 5696, "X12_BYTES": 5696, "X12_SS": 5632, "X3_STRIDE": 3456, "X3_BYTES": 3456, "X3_LOGITS": 1280,
         "X4_STRIDE": 10240, "X4_BYTES": 10240, "GU_STRIDE": 14080, "GU_UP": 7040}
STAMP_WORDS = 32


def stamp_names(pairs: int) -> list[str]:
    read = ["u out", "GRD in", "X12", "low rank out", "z in"]
    attn = [f"a: {n}" for n in read] + ["a: block out"] if pairs == 2 else []
    return ["start"] + attn + read + ["block out", "router in", "X3", "logits", "ids out", "gate|up in", "h' out", "y in", "X4", "residual"]


# ------------------------------------------------------------------------------------------------ weights


MTP_LAYER = 48  # the draft layer's index in the launches' layer tables (the backbone has 0 to 47): its tensors are the checkpoint's ``mtp.layers.0.``


def layer_prefix(layer: int) -> str:
    """The checkpoint prefix of layer ``layer``'s tensors: the backbone's, or the MTP layer's for ``MTP_LAYER``."""

    return "mtp.layers.0." if layer == MTP_LAYER else f"model.language_model.layers.{layer}."


class Weights:
    """One layer's checkpoint tensors (bf16), and each chip's matrices in matmul orientation (K rows x N columns)."""

    def __init__(self, layer: int, pairs: int = 1):
        from safetensors import safe_open

        self.layer = layer
        index = json.load(open(f"{bench.CHECKPOINT}/model.safetensors.index.json"))["weight_map"]
        pre = layer_prefix(layer)

        def get(name):
            with safe_open(f"{bench.CHECKPOINT}/{index[pre + name]}", framework="pt") as f:
                return f.get_tensor(pre + name)

        self.gr = []  # one per gated-residual pair, in step order
        for block in ("attn", "mlp")[2 - pairs :]:
            gr = f"{block}_hyper_connection."
            self.gr.append({"norm": get(gr + "hc_norm.weight").view(4, 2560), "down": get(gr + "input_mix_weight_down.weight").view(320, 4, 2560),
                            "up": get(gr + "input_mix_weight_up.weight").view(4, 2560, 320), "inject": get(gr + "block_inject_weight.weight").view(4, 4, 2560)})
        self.router = get("mlp.gate.weight")
        self.sg = get("mlp.shared_expert.gate_proj.weight")
        self.su = get("mlp.shared_expert.up_proj.weight")
        self.sd = get("mlp.shared_expert.down_proj.weight")
        self.sgate = get("mlp.shared_expert_gate.weight")
        self.gate_up = lambda: get("mlp.experts.gate_up_proj")
        self.expert_down = lambda: get("mlp.experts.down_proj")

    def fixed(self, chip: int) -> dict:
        h = slice(640 * chip, 640 * (chip + 1))
        i = slice(160 * chip, 160 * (chip + 1))
        pad = lambda m: torch.nn.functional.pad(m.float(), (0, 32 - m.shape[1]))
        out = {}
        for p, g in enumerate(self.gr):
            for b in range(4):
                out[(f"grd{p}", b)] = torch.cat([g["down"][:, b, h].T.float(), pad(g["inject"][:, b, h].T)], 1).numpy()
            out[(f"gru{p}", 0)] = g["up"][:, h, :].reshape(2560, 320).T.float().numpy()
        return {
            **out,
            ("rtr", 0): torch.cat([self.router[:, h].T.float(), pad(self.sgate[:, h].T)], 1).numpy(),
            ("shg", 0): torch.cat([self.sg[i], self.su[i]]).T.float().numpy(),
            ("shd", 0): self.sd[:, i].T.float().numpy(),
        }

    def gamma(self, chip: int) -> np.ndarray:
        g = np.zeros((4 * len(self.gr), 1024), np.float32)
        g[:, :640] = (1.0 + torch.cat([v["norm"] for v in self.gr])[:, 640 * chip : 640 * (chip + 1)].float().numpy()) / 4
        return g


def slab(v: np.ndarray) -> np.ndarray:
    """1024 values in L1 order -> the 32x32 tile whose four faces hold them in that order."""

    f = v.reshape(4, 16, 16)
    return np.block([[f[0], f[1]], [f[2], f[3]]])


def fixed_plan(pairs: int = 1, rows: int = 1, act: dict | None = None, h_stride: int = 20):
    """Per streamer (flat order: bank, then slot): its fixed units [(phase, Unit, hub offset of each output, parity
    stride)], in the order the compute consumes them.  Phases: GRD and GRU of each gated-residual pair, RTR, SHG, then
    the shared down unit.  ``rows`` only splits the two-column GRU units when rows x 2 outputs do not fit dest (8).
    ``act``: the activation region's offsets (default: the one-row layer's); ``h_stride``: act tiles between two chips' slices of h."""

    inter = [b * R + i for i in range(R) for b in range(BANKS)]  # flat index of the n-th core, banks interleaved
    a = {k: v // 64 for k, v in (act or ACT).items()}
    plan = [[] for _ in range(S)]
    x12, x3 = 4 * SIZES["X12_STRIDE"], 4 * SIZES["X3_STRIDE"]
    extra = 0  # units beyond one a core go round the cores, across phases
    for p in range(pairs):
        for u in range(44):
            b, n = divmod(u, 11)
            j = inter[u] if u < S else inter[extra % S]
            extra += u >= S
            plan[j].append((2 * p, layout.Unit(f"grd{p}", b, n, 0, a["ACT_U"] + 32 * b, kt=20), [(f"X12{p}", (b * 11 + n) * 128)], x12))
        for j in range(S):
            cols = 2 if 2 * rows <= 8 else 1
            for n in range(2 * j, 2 * j + 2, cols):
                plan[j].append((2 * p + 1, layout.Unit(f"gru{p}", 0, n, 0, a["ACT_LR"], kt=10, n_out=cols), [("Z", (n + o) * 128) for o in range(cols)], 0))
    for u in range(17):
        plan[inter[extra % S]].append((2 * pairs, layout.Unit("rtr", 0, u, 0, a["ACT_BLK"], kt=20), [("X3", SIZES["X3_LOGITS"] + u * 128)], x3))
        extra += 1
    for j in range(S):
        n, c = divmod(j, 4)
        plan[j].append((2 * pairs + 1, layout.Unit("shg", 0, n, 20 * c, a["ACT_H"] + h_stride * c, kt=20), [("GU", gu_offset(c, n, 10))], 0))
        plan[j].append((2 * pairs + 2, layout.Unit("shd", 0, 2 * j, 0, a["ACT_HP"] + 50, kt=5, n_out=2), [], 0))
    return plan


def gu_offset(c: int, n: int, item: int) -> int:
    return c * SIZES["GU_STRIDE"] + (n // 5) * SIZES["GU_UP"] + item * 640 + (n % 5) * 128


def _fixed_placement(plan, banks=None) -> tuple[list, list, int]:
    """``fixed_banks``'s placement: (each core's bank, per core (offset tiles, tiles a step), T)."""

    bank = [j // R for j in range(len(plan))] if banks is None else [int(b) for b in banks]
    if len(bank) != len(plan) or (banks is None and len(plan) != S) or any(not 0 <= b < BANKS for b in bank):
        raise ValueError(f"fixed_banks: {len(plan)} cores' plans and {len(bank)} banks (the default is the {S} streamers')")
    totals = [sum(u.tiles for _, u, _, _ in p) for p in plan]
    filled, info = [0] * BANKS, []
    for j, b in enumerate(bank):
        info.append((filled[b], totals[j]))
        filled[b] += totals[j]
    return bank, info, max(filled)


def fixed_info(plan, banks=None) -> tuple[list, int]:
    """``fixed_banks``'s (info, T) without the weights: what a launch needs when its fixed banks come from the weight cache."""

    _, info, T = _fixed_placement(plan, banks)
    return info, T


def fixed_banks(weights: Weights, plan, banks=None) -> tuple[np.ndarray, list, int]:
    """-> (float32 [4 chips, 1, 32, banks x T x 32], per core of ``plan`` (offset tiles, tiles a step), T).  ``banks``: each
    core's DRAM bank (default: the plan is the streamers', streamer j in bank j // R); a bank holds its cores' strips in the
    plan's order."""

    bank, info, T = _fixed_placement(plan, banks)
    out = np.zeros((RING, BANKS, T, 32, 32), np.float32)
    for chip in range(RING):
        mats = weights.fixed(chip)
        for j in range(len(plan)):
            t = info[j][0]
            for _, u, _, _ in plan[j]:
                for i in range(u.tiles):
                    out[chip, bank[j], t] = layout.tile_of(mats, u, i)
                    t += 1
    return out.transpose(0, 3, 1, 2, 4).reshape(RING, 1, 32, BANKS * T * 32), info, T


def expert_banks(weights: Weights, only=None) -> torch.Tensor:
    """bf16 [4 chips, 1, 32, banks x T x 32], T = R x 512 x 30: streamer j = bank x R + slot holds, for every expert in
    order, its 20 tiles of the W01 slice (column n, K chunk c: j = 4 n + c) and its 10 of the W2 slice (columns 2j, 2j + 1)."""

    gu, down = weights.gate_up(), weights.expert_down()  # [512, 1280, 2560], [512, 2560, 640]
    out = torch.empty((RING, 1, 32, S * EXPERTS * SHARE * 32), dtype=torch.bfloat16)
    for chip in range(RING):
        lo, hi = 160 * chip, 160 * (chip + 1)
        g = torch.cat([gu[:, lo:hi], gu[:, 640 + lo : 640 + hi]], 1)  # [e, n*32+cc, k*32+r]
        g = g.view(EXPERTS, 10, 32, 80, 32).permute(0, 1, 3, 4, 2).reshape(EXPERTS, S, 20, 32, 32)
        d = down[:, :, lo:hi].reshape(EXPERTS, 80, 32, 5, 32).permute(0, 1, 3, 4, 2).reshape(EXPERTS, S, 10, 32, 32)
        t = torch.cat([g, d], 2).permute(1, 0, 2, 3, 4).reshape(S * EXPERTS * SHARE, 32, 32)
        out[chip, 0] = t.permute(1, 0, 2).reshape(32, -1)
    return out


# ------------------------------------------------------------------------------------------------ reference


def reference(w: Weights, residual: np.ndarray, attn_out: np.ndarray | None = None) -> dict:
    """Float64 evaluation on the bf16 residual row, the bf16 fixed weights and bfp4-decoded experts.  Two pairs: the
    attention pair's read, its write with ``attn_out``, then the MLP pair; "mid" is the residual between them."""

    d = lambda t: t.double().numpy()
    sig = lambda v: 1 / (1 + np.exp(-v))
    silu = lambda v: v * sig(v)

    def read(g, x):
        n = x / np.sqrt(np.mean(x**2, axis=1) + 1e-6)[:, None] * (1 + d(g["norm"]))
        low = silu(np.einsum("rbh,bh->r", d(g["down"]), n) / 4)
        inj = 2 * sig(np.einsum("ibh,bh->i", d(g["inject"]), n) / 4)
        return np.mean(sig(np.einsum("bhr,r->bh", d(g["up"]), low)) * n, axis=0), inj

    x = residual.astype(np.float64).reshape(4, 2560)
    out_a = {}
    if len(w.gr) == 2:
        block_a, inj_a = read(w.gr[0], x)
        x = x + inj_a[:, None] * attn_out.astype(np.float64)[None]
        out_a = {"attn_block": block_a}
    block, inj = read(w.gr[-1], x)
    logits = d(w.router) @ block
    ids = np.argsort(-logits, kind="stable")[:N_SEL]
    e = np.exp(logits[ids] - logits[ids[0]])
    scores = e / e.sum()
    mats = {}
    gu, down = w.gate_up(), w.expert_down()
    for i, k in enumerate(ids):
        mats[("w01", i)], mats[("w2", i)] = gu[k].float().numpy().T.copy(), down[k].float().numpy().T.copy()
    dec = bench.quantize_bfp4(mats)
    routed = np.zeros(2560)
    for i in range(N_SEL):
        a = block @ dec[("w01", i)].astype(np.float64)
        routed += scores[i] * ((silu(a[:640]) * a[640:]) @ dec[("w2", i)].astype(np.float64))
    shared = sig(d(w.sgate)[0] @ block) * (d(w.sd) @ (silu(d(w.sg) @ block) * (d(w.su) @ block)))
    out = routed + shared
    return dict(**out_a, mid=x.reshape(-1), block=block, inj=inj, logits=logits, ids=ids, scores=scores, moe=out,
                residual=(x + inj[:, None] * out[None]).reshape(-1), update=(inj[:, None] * out[None]).reshape(-1))


def saved_references(captures, layer: int, pairs: int) -> dict:
    """{captured row: reference()} computed ahead of a chip window by rows.py --precompute; empty if there is no file."""

    path = Path(captures) / f"refs-p{pairs}-layer{layer}.npz"
    if not path.exists():
        return {}
    z = np.load(path)
    keys = {k.split("|")[1] for k in z.files}
    return {row: {k: z[f"{row}|{k}"] for k in keys} for row in sorted({int(k.split("|")[0]) for k in z.files})}


# ------------------------------------------------------------------------------------------------ device


def sharded_l1(mesh, cores, n_bytes):
    n = n_bytes // 4
    spec = ttnn.ShardSpec(bench.crs(cores), (1, n), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    return ttnn.from_torch(torch.zeros(1, 1, len(cores), n, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                           device=mesh, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def bank_config(T):
    spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))]), (32, T * 32), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)


def per_chip(mesh, t: torch.Tensor, dtype, mc):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))


def tiny_cb(index, dtype, page_bytes, pages, cores):
    return ttnn.CBDescriptor(total_size=pages * page_bytes, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes, tile=ttnn.TileDescriptor(ttnn.Tile([1, 32])))])


class Layer:
    def __init__(self, mesh, layers: list[int], opts: dict):
        self.mesh, self.opts = mesh, opts
        self.pairs = opts["pairs"]
        self.layers = layers
        if not 1 <= len(layers) <= MAX_LAYERS:
            raise ValueError(f"1 to {MAX_LAYERS} layers")
        self.ws = [Weights(l, self.pairs) for l in layers]
        self.geo = bench.geometry(mesh, R)
        self.plan = fixed_plan(self.pairs)
        self.t = {}
        t0 = time.time()
        for i, w in enumerate(self.ws):  # each layer has its own buffers; the kernels get their addresses
            fixed, self.info, self.T_f = fixed_banks(w, self.plan)
            self.t[f"f{i}"] = per_chip(mesh, torch.from_numpy(fixed), ttnn.bfloat16, bank_config(self.T_f))
            gam = np.stack([np.concatenate([slab(g) for g in w.gamma(c)], 1) for c in range(RING)])[:, None]
            self.t[f"gamma{i}"] = per_chip(mesh, torch.from_numpy(gam.copy()), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG)
            experts = torch.zeros((RING, 1, 32, S * SHARE * 32), dtype=torch.bfloat16) if bench.MOCK else expert_banks(w)
            self.t[f"w{i}"] = per_chip(mesh, experts, ttnn.bfloat4_b, bank_config(R * SHARE * (1 if bench.MOCK else EXPERTS)))
        self.load_s = time.time() - t0
        self.t["hub"] = sharded_l1(mesh, [self.geo.ctrl], HUB_BYTES)
        self.t["act"] = sharded_l1(mesh, self.geo.streamers, ACT_BYTES)
        cores = bench.crs([self.geo.ctrl])
        self.sems = [ttnn.create_global_semaphore(mesh, cores, 0) for _ in range(2)]
        self.hub, self.act = self.t["hub"].buffer_address(), self.t["act"].buffer_address()

    def bytes_per_step(self) -> dict:
        f = sum(t for _, t in self.info) * 2048
        return {"fixed_bf16": f, "gamma_fp32": 16384 * self.pairs, "experts_bfp4": N_SEL * SHARE * S * bfp.BFP4_TILE_BYTES,
                "total": f + 16384 * self.pairs + N_SEL * SHARE * S * bfp.BFP4_TILE_BYTES}

    def program(self, steps: int, check: bool):
        geo, t, o = self.geo, self.t, self.opts
        st, hub = bench.crs(geo.streamers), bench.crs([geo.ctrl])
        full = bench.crs([(x, y) for y in range(geo.grid[1]) for x in range(geo.grid[0])])
        sems = [fp.semaphore_descriptor(i, full) for i in range(5)]
        fmt = {"f": (ttnn.float32, 4096), "b": (ttnn.bfloat16, 2048)}
        cbs = [fp.cb_descriptor(i, *fmt[f], n, hub) for i, f, n in HUB_CBS.values()]
        for total in sorted({n for _, n in self.info}):
            group = bench.crs([c for c, (_, n) in zip(geo.streamers, self.info) if n == total])
            cbs.append(fp.cb_descriptor(F_CB, ttnn.bfloat16, 2048, total, group))
        cbs += [fp.cb_descriptor(W_CB, ttnn.bfloat4_b, bfp.BFP4_TILE_BYTES, N_SEL * SHARE, st),
                tiny_cb(ACT_CB, ttnn.bfloat16, 64, 4, st), tiny_cb(OUT_CB, ttnn.float32, 128, 8, st)]
        payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
        names = {**HUB, **ACT, **SIZES, "MAX_PAYLOAD": payload, "PAIRS": self.pairs, "LAYERS": len(self.layers), "STAMP_WORDS": STAMP_WORDS,
                 "GAMMA_ADDRS": ",".join(str(t[f"gamma{i}"].buffer_address()) for i in range(len(self.layers))), **{k: v[0] for k, v in HUB_CBS.items()}}
        defines = [(k, str(v)) for k, v in names.items()] + ([("CHECK_STEPS", "1")] if check else [])
        P, nfix = self.pairs, 2 * self.pairs + 2
        raising = lambda phase: len({j for j in range(S) for (q, *_r) in self.plan[j] if q == phase})
        counts = [raising(0), raising(1), raising(2 * P), S, S]
        if any((raising(2 * p), raising(2 * p + 1)) != (counts[0], counts[1]) for p in range(P)):
            raise RuntimeError("the pairs share their DONE counters, so the same number of cores must raise them")
        a = {k: v // 64 for k, v in ACT.items()}
        lines = gr_fold.line(self.mesh)
        out = ttnn.MeshProgramDescriptor()
        for rank, (coordinate, node) in enumerate(lines.ranks()):
            region = {**{f"X12{p}": HUB["X12_OFF"] + (8 * p + rank) * SIZES["X12_STRIDE"] for p in range(P)}, "X3": HUB["X3_OFF"] + rank * SIZES["X3_STRIDE"],
                      "X4": HUB["X4_OFF"] + rank * SIZES["X4_STRIDE"], "Z": HUB["Z_OFF"], "GU": HUB["GU_OFF"]}
            reader_rt, compute_rt, writer_rt = [], [], []
            for j, core in enumerate(geo.streamers):
                c = ttnn.CoreCoord(*core)
                off, total = self.info[j]
                n, kc = divmod(j, 4)
                addrs = [v for i in range(len(self.layers)) for v in (
                    t[f"f{i}"].buffer_address() + off * 2048,
                    t[f"w{i}"].buffer_address() + (j % R) * (1 if bench.MOCK else EXPERTS) * SHARE * bfp.BFP4_TILE_BYTES)]
                reader_rt.append((c, [steps, j // R, len(self.layers), total, self.act + ACT["ACT_IDS"], *addrs]))
                units = [[u for q, u, _, _ in self.plan[j] if q == p] for p in range(nfix)]
                compute_rt.append((c, [steps, self.act, a["ACT_H"] + 20 * kc, *[len(u) for u in units], *[u.word for us in units for u in us]]))
                outs = []
                for p in range(2 * P + 1):
                    done = 3 if p == 2 * P else p % 2 + 1
                    ph = [(region[r_] + o_, par) for q, _, offs, par in self.plan[j] if q == p for r_, o_ in offs]
                    outs += [(o_, par | (done if i == len(ph) - 1 else 0)) for i, (o_, par) in enumerate(ph)]
                outs += [(region["GU"] + gu_offset(kc, n, 10), 0)]
                outs += [(region["GU"] + gu_offset(kc, n, e), 4 if e == N_SEL - 1 else 0) for e in range(N_SEL)]
                x4 = 4 * SIZES["X4_STRIDE"]
                outs += [(region["X4"] + 2 * j * 128, x4), (region["X4"] + (2 * j + 1) * 128, x4 | 5)]
                writer_rt.append((c, [steps, *geo.ctrl_noc, self.hub, len(outs), *[v for e in outs for v in e]]))
            kernels = [
                fp.reader_kernel(f"{KDIR}/fl_reader.cpp", st, [F_CB, W_CB, ACT["ACT_GO"] - ACT["ACT_IDS"], 10, o["f_depth"], o["w_depth"], o["f_depth_w"], 2 * P + 5, 2 * P + 3], reader_rt),
                fp.compute_kernel(f"{KDIR}/fl_compute.cpp", st, [F_CB, W_CB, ACT_CB, OUT_CB, ACT["ACT_GO"], a["ACT_HP"], P], compute_rt,
                                  fidelity=getattr(ttnn.MathFidelity, o["fidelity"]), fp32_dest=True),
                fp.writer_kernel(f"{KDIR}/fl_writer.cpp", st, [OUT_CB, 0], writer_rt),
                fp.compute_kernel(f"{KDIR}/fl_hub_compute.cpp", hub, [], [(ttnn.CoreCoord(*geo.ctrl), [steps, self.hub, rank])], defines,
                                  fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, dst_full_sync=True, unpack_to_dest_fp32=[HUB_CBS[k][0] for k in UNPACK_TO_DEST]),
            ]
            rects = []
            for x0, y0, x1, y1, dests, loop in geo.rects:
                rects += [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]
            rt = [steps, rank, self.hub, self.act, *[int(ttnn.get_global_semaphore_address(s)) for s in self.sems], 0, *counts, len(geo.rects), *rects]
            core, ct = ttnn.CoreCoord(*geo.ctrl), fp.accessor_args(t["gamma0"])

            def hub_dm(fwd, bwd):
                return [fp.reader_kernel(f"{KDIR}/fl_hub_dm.cpp", hub, ct, [(core, rt + list(bwd))], defines=defines),
                        fp.writer_kernel(f"{KDIR}/fl_hub_dm.cpp", hub, ct, [(core, rt + list(fwd))], defines=defines)]

            seed = fp.program_descriptor(kernels + hub_dm([], []), cbs=cbs, semaphores=sems)
            bwd = ttnn.setup_fabric_connection(node, lines.nodes[rank - 1], 0, seed, core) if rank > 0 else []
            fwd = ttnn.setup_fabric_connection(node, lines.nodes[rank + 1], 0, seed, core) if rank + 1 < RING else []
            out[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
                kernels=kernels + hub_dm(fwd, bwd), semaphores=list(seed.semaphores), cbs=list(cbs))
        return out

    # ---- L1 access
    def poke(self, dev, off, data: bytes):
        for i in range(0, len(data), 4096):
            ttnn.cluster.write_to_core(dev, *self.geo.ctrl_noc, self.hub + off + i, data[i : i + 4096])

    def peek(self, dev, off, n, dtype=np.float32):
        raw = b"".join(ttnn.cluster.read_from_core(dev, *self.geo.ctrl_noc, self.hub + off + i, min(4096, n - i)) for i in range(0, n, 4096))
        if dtype == "bf16":
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float().numpy()
        return np.frombuffer(raw, dtype=dtype)

    def run(self, residuals, attn, steps: int, timeout: float, check: bool) -> dict:
        devs = self.geo.device_ids
        bf = lambda v: torch.from_numpy(np.ascontiguousarray(v)).bfloat16().view(torch.int16).numpy().tobytes()
        ones = np.zeros((4, 16, 16), np.float32)
        ones[:, 0] = 1.0
        mask = np.zeros(1024, np.float32)
        mask[:640] = 1.0
        prog = self.program(steps, check)
        if not bench.MOCK:
            zero = bytes(64)
            for c, d in enumerate(devs):
                xin = np.zeros((2, 4, 1024), np.float32)
                for i in (0, 1):
                    xin[i, :, :640] = residuals[i].reshape(4, 2560)[:, 640 * c : 640 * (c + 1)]
                self.poke(d, HUB["XIN_OFF"], bf(xin))
                if self.pairs == 2:
                    stand_in = np.zeros((2, len(self.layers), 1024), np.float32)
                    for i in (0, 1):
                        for l in range(len(self.layers)):
                            stand_in[i, l, :640] = attn[i][l][640 * c : 640 * (c + 1)]
                    self.poke(d, HUB["ATTN_OFF"], bf(stand_in))
                self.poke(d, HUB["ONES_OFF"], bf(ones))
                self.poke(d, HUB["MASK_OFF"], mask.tobytes())
                for off, n in ((HUB["TOP_OFF"], 640), (HUB["SCIN_OFF"], 4096), (HUB["SVEC_OFF"], 8192), (HUB["MAILBOX"], 64)):
                    self.poke(d, off, bytes(n))
                for core in self.geo.streamers:
                    ttnn.cluster.write_to_core(d, *self.geo.noc[core], self.act + ACT["ACT_GO"], zero)
        ttnn.generic_op(list(self.t.values()), prog)
        if bench.MOCK:
            ttnn.synchronize_device(self.mesh)
            return {"compiled_only": True}
        ack = lambda d: struct.unpack("<I", ttnn.cluster.read_from_core(d, *self.geo.ctrl_noc, self.hub + 4, 4))[0]
        t0 = time.perf_counter()
        for d in devs:
            ttnn.cluster.write_to_core_immediate(d, *self.geo.ctrl_noc, self.hub, struct.pack("<I", steps))
        deadline = time.monotonic() + timeout
        while not all(ack(d) >= steps for d in devs):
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
        res = {"host_s": host_s, "mhz": bench.wall_clock_mhz(devs[0], *self.geo.ctrl_noc), "chips": [], "sums": []}
        for d in devs:
            res["chips"].append(self.peek(d, HUB["STAMP_OFF"], 4 * STAMP_WORDS * steps, np.uint32).reshape(steps, STAMP_WORDS)[:, : len(stamp_names(self.pairs))].astype(np.int64).tolist())
            res["sums"].append(self.peek(d, HUB["SUMS_OFF"], 4 * steps, np.uint32).tolist())
        n = len(self.layers)
        if n > 1:  # a chain: every layer's new residual and expert ids, for the last two passes
            for turn in {(steps // n - 1) & 1, max(steps // n - 2, 0) & 1}:
                res[turn] = [self.kept(devs, turn * n + l) for l in range(n)]
            return res
        for par in {(steps - 1) & 1, max(steps - 2, 0) & 1}:
            res[par] = self.collect(devs, par, last=par == (steps - 1) & 1)
        return res

    def kept(self, devs, slot: int) -> dict:
        residual = np.concatenate([self.peek(d, HUB["XOUT_OFF"] + 8192 * slot, 8192, "bf16").reshape(4, 1024)[:, :640] for d in devs], axis=1)
        return {"residual": residual.reshape(-1), "ids": [self.peek(d, HUB["KEPT_OFF"] + 64 * slot, 40, np.uint32) for d in devs]}

    def collect(self, devs, par: int, last: bool) -> dict:
        """The two kept steps' results by input: everything the hubs computed (the raw partials for debugging; those
        without a parity copy, z, gate|up and the scores, belong to the last step only)."""

        out = {"logits": [], "ids": [], "raw": [], "last": last}
        block, residual, attn_block, mid = [], [], [], []
        for c, d in enumerate(devs):
            x3, x4, x12 = (HUB[k + "_OFF"] + (par + (2 * self.pairs - 2 if k == "X12" else 0)) * 4 * SIZES[k + "_STRIDE"] for k in ("X3", "X4", "X12"))
            block.append(self.peek(d, x3 + c * SIZES["X3_STRIDE"], 1280, "bf16"))
            parts = np.stack([self.peek(d, x3 + r * SIZES["X3_STRIDE"] + SIZES["X3_LOGITS"], 2048) for r in range(RING)])
            tot = parts[0]
            for q in parts[1:]:
                tot = (tot + q).astype(np.float32)
            out["logits"].append(tot)
            out["ids"].append(self.peek(d, HUB["KEPT_OFF"] + 64 * par, 40, np.uint32))
            residual.append(self.peek(d, HUB["XOUT_OFF"] + 8192 * par, 8192, "bf16").reshape(4, 1024)[:, :640])
            if self.pairs == 2:
                attn_block.append(self.peek(d, HUB["BLKA_OFF"] + 2048 * par, 1280, "bf16"))
                mid.append(self.peek(d, HUB["XMID_OFF"] + 8192 * par, 8192, "bf16").reshape(4, 1024)[:, :640])
            raw = dict(y=self.peek(d, x4 + c * SIZES["X4_STRIDE"], 10240),
                       x12=np.stack([self.peek(d, x12 + r * SIZES["X12_STRIDE"], 5648) for r in range(RING)]))
            if last:
                raw.update(gu=self.peek(d, HUB["GU_OFF"], 4 * 14080), z=self.peek(d, HUB["Z_OFF"], 10240), svec=self.peek(d, HUB["SVEC_OFF"], 7040))
            out["raw"].append(raw)
        out["block"] = np.concatenate(block)
        out["residual"] = np.concatenate(residual, axis=1).reshape(-1)
        if self.pairs == 2:
            out["attn_block"], out["mid"] = np.concatenate(attn_block), np.concatenate(mid, axis=1).reshape(-1)
        if last:
            out["scores"] = out["raw"][0]["svec"].reshape(11, 160)[:10, 0].copy()
        return out

    def post_mortem(self, devs, ack):
        print("WATCHDOG: steps not acked; exiting 3 for a board reset", flush=True)
        for c, d in enumerate(devs):
            st = self.peek(d, HUB["STAMP_OFF"], 12 * STAMP_WORDS, np.uint32).reshape(-1, STAMP_WORDS)
            done = [int(np.count_nonzero(v)) for v in st[:3]]
            print(f"chip {d}: ack {ack(d)}, mailbox {self.peek(d, 0, 16, np.uint32).tolist()}, stamps in steps 0-2: {done} (last: {stamp_names(self.pairs)[done[0] - 1] if done[0] else None})", flush=True)
            go = [struct.unpack("<I", ttnn.cluster.read_from_core(d, *self.geo.noc[k], self.act + ACT["ACT_GO"], 4))[0] for k in self.geo.streamers]
            sems = [struct.unpack("<I", ttnn.cluster.read_from_core(d, *self.geo.ctrl_noc, int(ttnn.get_global_semaphore_address(v)), 4))[0] for v in self.sems]
            print(f"  GO on the streamers: {sorted(set(go))}, exchange counters {sems}", flush=True)
            x12 = HUB["X12_OFF"] + c * SIZES["X12_STRIDE"]
            print(f"  GO own sumsq {self.peek(d, x12 + SIZES['X12_SS'], 16).tolist()}, P_0[:4] {self.peek(d, x12, 16).tolist()}, z[:4] {self.peek(d, HUB['Z_OFF'], 16).tolist()}", flush=True)


def stamp_stats(chips, mhz, names):
    """Per chip: the period and each stamp's interval, median over the warm steps; the worst chip's period and p99."""

    out = []
    for st in chips:
        st = np.array(st, dtype=np.int64)
        warm = min(10, len(st) // 4)
        period = np.diff(st[:, 0]) % (1 << 32) / mhz
        seg = np.diff(st, axis=1) % (1 << 32) / mhz
        step = (st[:, -1] - st[:, 0]) % (1 << 32) / mhz
        p = period[warm:] if len(period) > warm else step
        out.append({"period_med": float(np.median(p)), "period_p99": float(np.percentile(p, 99)), "period_mean": float(np.mean(p)), "period_max": float(np.max(p)),
                    "step_med": float(np.median(step[warm:])), "segments": dict(zip(names[1:], [round(float(v), 2) for v in np.median(seg[warm:], axis=0)]))})
    return out


def run_chain(lay, a, caps, names, out):
    """--layers: a pass is one step per layer, each layer reading the residual the one before it wrote.  Reference: the
    same chain in float64, so errors accumulate along it exactly as they would in a model."""

    n = len(lay.layers)
    x0 = caps[0]["residual" if a.pairs == 1 else "attn_residual"]
    for pair in a.rows.split(","):
        rows = [int(r) for r in pair.split("/")]
        for steps in (int(v) for v in a.steps.split(",")):
            if steps % n or steps > MAX_STEPS:
                raise SystemExit(f"--steps {steps} must be a multiple of {n} layers and at most {MAX_STEPS}")
            r = lay.run([x0[k] for k in rows], [[c["attn_out"][k] for c in caps] for k in rows], steps, a.timeout, a.check)
            if r.get("compiled_only"):
                print("compiled chain", flush=True)
                continue
            rec = {"layers": lay.layers, "rows": rows, "steps": steps, "check": a.check, "opts": lay.opts, "mhz": r["mhz"],
                   "bytes_per_step": lay.bytes_per_step(), "host_us_per_step": r["host_s"] * 1e6 / steps, "timing": stamp_stats(r["chips"], r["mhz"], names), "results": {}}
            if a.check:
                sums = np.array(r["sums"])
                want = [steps - 2 * n + i % (2 * n) if steps >= 2 * n else i for i in range(steps)]
                want = [w + (0 if (steps // n) % 2 == 0 else n) - (2 * n if w + (0 if (steps // n) % 2 == 0 else n) >= steps else 0) for w in want]
                rec["steps_with_a_different_checksum"] = [int(v) for v in np.nonzero(np.any(sums != sums[:, want], axis=0))[0]]
            for turn in (0, 1):
                if turn not in r:
                    continue
                x, per = x0[rows[turn]], []
                for l, (w, cap) in enumerate(zip(lay.ws, caps)):
                    ref = reference(w, x, cap["attn_out"][rows[turn]])
                    g = r[turn][l]
                    per.append({"layer": lay.layers[l], "residual_out": bench.compare(g["residual"], ref["residual"]), "ids": g["ids"][0].tolist(), "ids_ref": ref["ids"].tolist(),
                                "chips_agree": all(np.array_equal(v, g["ids"][0]) for v in g["ids"])})
                    x = ref["residual"]
                rec["results"][str(rows[turn])] = per
            name = f"chain-p{a.pairs}-layers{'-'.join(map(str, lay.layers))}-rows{'-'.join(map(str, rows))}-s{steps}{'-check' if a.check else ''}"
            np.savez(out / f"{name}.npz", stamps=np.array(r["chips"]), **{f"r{rows[t]}_l{l}": r[t][l]["residual"] for t in (0, 1) if t in r for l in range(n)})
            (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
            worst = max(rec["timing"], key=lambda v: v["period_med"])
            print(f"== {name}: {worst['period_med']:.2f} us a layer (mean {worst['period_mean']:.2f}, p99 {worst['period_p99']:.2f}; host clock {rec['host_us_per_step']:.2f})"
                  + (f"; steps with a different checksum: {rec['steps_with_a_different_checksum'][:12]}" if a.check else ""), flush=True)
            for row, per in rec["results"].items():
                print(f"==   row {row}: " + "; ".join(f"L{q['layer']} rms {q['residual_out']['rms_rel']:.2e} top-10 set {sorted(q['ids']) == sorted(q['ids_ref'])} agree {q['chips_agree']}" for q in per), flush=True)
            print("   segments", worst["segments"], flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--layers", default="", help="comma list: run these layers as a chain, one after another")
    ap.add_argument("--rows", default="50/17", help="comma list of pairs A/B: even steps read row A, odd steps row B")
    ap.add_argument("--check", action="store_true", help="checksum every step's output (slower: not a timing run)")
    ap.add_argument("--steps", default="1,200", help="comma list: each row runs once per entry")
    ap.add_argument("--pairs", type=int, default=1, choices=(1, 2), help="gated-residual pairs a step")
    ap.add_argument("--captures", default=os.path.expanduser("~/flash-next-persistent/captures-attn"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--fidelity", default="HiFi4")
    ap.add_argument("--f-depth", type=int, default=1)
    ap.add_argument("--w-depth", type=int, default=3)
    ap.add_argument("--f-depth-w", type=int, default=1)
    ap.add_argument("--only", default="", help="unused (run.fish)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bench.require_clone_ttnn()
    layers = [int(v) for v in a.layers.split(",")] if a.layers else [a.layer]
    caps = [np.load(f"{a.captures}/layer{l}.npz") for l in layers]
    cap = caps[0]
    mesh = bench.open_mesh()
    try:
        lay = Layer(mesh, layers, {"pairs": a.pairs, "f_depth": a.f_depth, "w_depth": a.w_depth, "f_depth_w": a.f_depth_w, "fidelity": a.fidelity})
        print(f"weights on the mesh in {lay.load_s:.1f} s; bytes a step {lay.bytes_per_step()}", flush=True)
        refs = {}
        xs = cap["residual" if a.pairs == 1 else "attn_residual"]
        names = stamp_names(a.pairs)
        if len(layers) > 1:
            return run_chain(lay, a, caps, names, out)
        for pair in a.rows.split(","):
            rows = [int(r) for r in pair.split("/")]
            for steps in (int(v) for v in a.steps.split(",")):
                r = lay.run([xs[k] for k in rows], [[cap["attn_out"][k]] for k in rows], steps, a.timeout, a.check)
                if r.get("compiled_only"):
                    print("compiled layer", flush=True)
                    continue
                rec = {"layer": a.layer, "rows": rows, "steps": steps, "check": a.check, "opts": lay.opts, "bytes_per_step": lay.bytes_per_step(),
                       "mhz": r["mhz"], "host_us_per_step": r["host_s"] * 1e6 / steps, "timing": stamp_stats(r["chips"], r["mhz"], names), "results": {}}
                if a.check:
                    sums = np.array(r["sums"])
                    rec["steps_with_a_different_checksum"] = [int(v) for v in np.nonzero(np.any(sums != sums[:, [(steps - 1) - ((steps - 1 - i) & 1) for i in range(steps)]], axis=0))[0]]
                name = f"p{a.pairs}-layer{a.layer}-rows{'-'.join(map(str, rows))}-s{steps}{'-check' if a.check else ''}"
                save = {"stamps": np.array(r["chips"])}
                for par in (0, 1):
                    if par not in r:
                        continue
                    g, row = r[par], rows[par]
                    if row not in refs:
                        refs[row] = reference(lay.ws[0], xs[row], cap["attn_out"][row])
                    ref = refs[row]
                    srt = np.sort(ref["logits"])[::-1]
                    q = rec["results"][str(row)] = {
                        "block_in": bench.compare(g["block"], ref["block"]), "logits": bench.compare(g["logits"][0], ref["logits"]),
                        "residual_out": bench.compare(g["residual"], ref["residual"]), "residual_update": bench.compare(g["residual"] - ref["mid"], ref["update"]),
                        "ids": g["ids"][0].tolist(), "ids_ref": ref["ids"].tolist(), "top10_matches_reference": g["ids"][0].tolist() == ref["ids"].tolist(),
                        "chips_agree": all(np.array_equal(v, g["ids"][0]) for v in g["ids"]) and all(np.array_equal(v, g["logits"][0]) for v in g["logits"]),
                        "gap_10_11": float(srt[9] - srt[10])}
                    if a.pairs == 2:
                        q["attn_block_in"] = bench.compare(g["attn_block"], ref["attn_block"])
                        q["residual_mid"] = bench.compare(g["mid"], ref["mid"])
                    if "scores" in g:
                        q["scores_max_abs_err"] = float(np.max(np.abs(g["scores"] - ref["scores"])))
                    save.update({f"r{row}_{k}": g[k] for k in ("residual", "block", "attn_block", "mid") if k in g}, **{f"r{row}_raw{c}_{k}": v for c, raw in enumerate(g["raw"]) for k, v in raw.items()})
                np.savez(out / f"{name}.npz", **save)
                (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
                worst = max(rec["timing"], key=lambda v: v["period_med"])
                print(f"== {name}: period {worst['period_med']:.2f} us (mean {worst['period_mean']:.2f}, p99 {worst['period_p99']:.2f}; host clock {rec['host_us_per_step']:.2f} a step)"
                      + (f"; steps with a different checksum: {rec['steps_with_a_different_checksum'][:12]}" if a.check else ""), flush=True)
                for row, q in rec["results"].items():
                    print(f"==   row {row}: top10 {q['top10_matches_reference']} agree {q['chips_agree']}; block rms {q['block_in']['rms_rel']:.2e} pcc {q['block_in']['pcc']:.7f}; "
                          f"update rms {q['residual_update']['rms_rel']:.2e} pcc {q['residual_update']['pcc']:.7f}; residual rms {q['residual_out']['rms_rel']:.2e} pcc {q['residual_out']['pcc']:.8f}", flush=True)
                    if a.pairs == 2:
                        print(f"==      attention block rms {q['attn_block_in']['rms_rel']:.2e}; residual between the pairs rms {q['residual_mid']['rms_rel']:.2e}", flush=True)
                print("   segments", worst["segments"], flush=True)
    finally:
        bench.close_mesh(mesh)


if __name__ == "__main__":
    main()
