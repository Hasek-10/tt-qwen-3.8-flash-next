# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU reference of the spike, numpy only: the routed-expert matvecs on bfp4-decoded weights (fp32 math on the
device's exact operands: bf16 activations, decoded bfp4 weights), the reassembly of the device's per-unit partial
tiles, and the GR + MoE layer math for one decode row (the tt/ oracle's equations: reference.py:44-131,
tt/gr.py:209-260, tt/moe.py:280-380) that the full persistent layer must reproduce."""

from __future__ import annotations

import numpy as np

from models.demos.blackhole.qwen38_flash_next.persistent import layout


def bf16(a: np.ndarray) -> np.ndarray:
    """Round to bfloat16 (nearest even), returned as float32."""

    u = np.asarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16
    return u.astype(np.uint32).view(np.float32)


def silu(v):
    return v / (1.0 + np.exp(-v))


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def experts_reference(x_bf16: np.ndarray, dec: dict, n_experts: int) -> dict:
    """Per expert e: gu = x @ W01_e (gate | up, 1280), h = silu(gate) * up rounded to bf16 (the device's act for W2),
    y = h @ W2_e (2560); fp32 accumulation over exact operands."""

    out = {"gu": [], "h_bf16": [], "y": []}
    x = x_bf16.astype(np.float32)
    for e in range(n_experts):
        gu = x @ dec[("w01", e)]
        h = bf16(silu(gu[: layout.I]) * gu[layout.I :])
        out["gu"].append(gu)
        out["h_bf16"].append(h)
        out["y"].append(h @ dec[("w2", e)])
    return out


def assemble(units, per_core, unit_base, row0: np.ndarray, n_experts: int) -> dict:
    """The device's per-unit partials (row 0 of each result tile, (n_tiles, 32)) summed into gu (1280) and y (2560)
    per expert."""

    gu = [np.zeros(2 * layout.I, dtype=np.float64) for _ in range(n_experts)]
    y = [np.zeros(layout.D, dtype=np.float64) for _ in range(n_experts)]
    for j, us in enumerate(per_core):
        for i, u in enumerate(us):
            unit = units[u]
            tile = row0[unit_base[j] + i].astype(np.float64)
            target = gu if unit.mat == "w01" else y
            target[unit.expert][unit.n * 32 : (unit.n + 1) * 32] += tile
    return {"gu": gu, "y": y}


def assemble_outputs(units, per_core, out_base, row0: np.ndarray) -> dict:
    """Any unit kind: the device's output tiles (row 0 of each, (n, 32)) summed into {(mat, expert): vector}; a core's
    tiles are its units' outputs in order from out_base[core]."""

    out: dict = {}
    for j, us in enumerate(per_core):
        t = out_base[j]
        for u in us:
            unit = units[u]
            for o in range(unit.outputs):
                vec = out.setdefault((unit.mat, unit.expert), np.zeros(0))
                need = (unit.n + o + 1) * 32
                if vec.size < need:
                    vec = np.concatenate([vec, np.zeros(need - vec.size)])
                vec[(unit.n + o) * 32 : (unit.n + o + 1) * 32] += row0[t].astype(np.float64)
                out[(unit.mat, unit.expert)] = vec
                t += 1
    return out


def quarters_reference(x_bf16: np.ndarray, qmats: dict, n_quarters: int) -> dict:
    """Per quarter q: gu = x @ W01_slice (320), h = bf16(silu(g) * u) (160), y = h @ W2_slice (2560)."""

    out = {"gu": [], "h_bf16": [], "y": []}
    x = x_bf16.astype(np.float32)
    for q in range(n_quarters):
        gu = x @ qmats[("w01q", q)]
        h = bf16(silu(gu[:SLICE_]) * gu[SLICE_:])
        out["gu"].append(gu)
        out["h_bf16"].append(h)
        out["y"].append(h @ qmats[("w2q", q)])
    return out


SLICE_ = 160


# ---------------------------------------------------------------------------------------------- the layer (oracle)


def gr_read(residual: np.ndarray, norm_w: np.ndarray, down: np.ndarray, inject: np.ndarray, up: np.ndarray, eps=1e-6):
    """One row's gated-residual read over the full hidden (reference.py:44-70): residual (4, 2560) branches;
    norm_w (4 x 2560,); down (320, 10240); inject (4, 10240); up (10240, 320) -> block_input (2560,), injection (4,)."""

    b, d = residual.shape
    var = np.mean(residual.astype(np.float64) ** 2, axis=1, keepdims=True)
    normalized = residual / np.sqrt(var + eps) * (1.0 + norm_w.reshape(b, d))
    nf = normalized.reshape(-1)
    low = silu(down @ nf / b)
    gate = sigmoid((up @ low).reshape(b, d))
    block_input = np.mean(gate * normalized, axis=0)
    injection = 2.0 * sigmoid(inject @ nf / b)
    return block_input, injection


def moe(h: np.ndarray, router: np.ndarray, experts: dict, shared: dict, top_k: int = 10):
    """One row's MoE (tt/moe.py): router (512, 2560); experts {e: (W01 (2560, 1280), W2 (640, 2560))} for the
    selected ones; shared {"gate": (640, 2560), "up": (640, 2560), "down": (2560, 640), "scalar": (1, 2560)}.
    -> output (2560,), the top-k ids, their renormalised scores."""

    logits = router @ h
    top = np.argsort(-logits, kind="stable")[:top_k]
    p = np.exp(logits[top] - logits[top].max())
    scores = p / p.sum()
    out = np.zeros_like(h, dtype=np.float64)
    for e, s in zip(top, scores):
        w01, w2 = experts[int(e)]
        gu = h @ w01
        out += s * ((silu(gu[: layout.I]) * gu[layout.I :]) @ w2)
    sh = (silu(shared["gate"] @ h) * (shared["up"] @ h)) @ shared["down"].T
    out += sigmoid(float(shared["scalar"] @ h)) * sh
    return out, top, scores


def gr_write(residual: np.ndarray, injection: np.ndarray, block_output: np.ndarray) -> np.ndarray:
    return residual + injection[:, None] * block_output[None, :]


# ------------------------------------------------------------------------------- hidden-unit slicing, router row split

CHIPS = 4
SLICE = layout.I // CHIPS  # 160 hidden units of every expert per chip


def expert_slice(w01: np.ndarray, w2: np.ndarray, chip: int):
    """Chip ``chip``'s hidden-unit slice of one expert: gate columns [160c, 160c + 160) and the same up columns of
    W01 (2560 x 1280 -> 2560 x 320, gate | up), and the matching rows of W2 (640 x 2560 -> 160 x 2560).  Whole tiles
    (5 tile columns of gate, 5 of up, 5 tile rows of W2), so bfp4 bytes are those of the unsliced expert."""

    lo, hi = chip * SLICE, (chip + 1) * SLICE
    return np.concatenate([w01[:, lo:hi], w01[:, layout.I + lo : layout.I + hi]], axis=1), w2[lo:hi]


def expert_slice_partial(x: np.ndarray, w01: np.ndarray, w2: np.ndarray, chip: int, round_h=True) -> np.ndarray:
    """One chip's partial of one expert's output from its slice: silu(g_c) * u_c (bf16 when round_h) @ W2_c."""

    s01, s2 = expert_slice(w01, w2, chip)
    gu = x.astype(np.float32) @ s01
    h = silu(gu[:SLICE]) * gu[SLICE:]
    if round_h:
        h = bf16(h)
    return h @ s2


def router_chain_logits(h: np.ndarray, router_t: np.ndarray) -> np.ndarray:
    """The chain's logits as one replicated matmul: fp32 accumulation over the 80 K tiles in order (the DRAM-sharded
    router keeps the full K on one core).  router_t: (2560, 512) = gate.weight.T."""

    acc = np.zeros(router_t.shape[1], dtype=np.float32)
    for k in range(0, layout.D, 32):
        acc = (acc + h[k : k + 32].astype(np.float32) @ router_t[k : k + 32].astype(np.float32)).astype(np.float32)
    return acc


def router_split_logits(h: np.ndarray, router_t: np.ndarray) -> np.ndarray:
    """The split router: chip c's partial from its own 640 rows (K tiles in order, fp32), then the four partials
    summed in rank order 0..3 on every chip (so every chip holds the same logits bit for bit)."""

    parts = []
    w = layout.D // CHIPS
    for c in range(CHIPS):
        acc = np.zeros(router_t.shape[1], dtype=np.float32)
        for k in range(c * w, (c + 1) * w, 32):
            acc = (acc + h[k : k + 32].astype(np.float32) @ router_t[k : k + 32].astype(np.float32)).astype(np.float32)
        parts.append(acc)
    total = parts[0]
    for p in parts[1:]:
        total = (total + p).astype(np.float32)
    return total


def topk_ids(logits: np.ndarray, k: int = 10) -> np.ndarray:
    return np.argsort(-logits.astype(np.float64), kind="stable")[:k]


def max_chip_count(ids: np.ndarray, experts_per_chip: int = 128) -> int:
    return int(np.bincount(np.asarray(ids) // experts_per_chip, minlength=CHIPS).max())


def uniform_max_chip_count(n_draws: int = 200_000, seed: int = 0, n_experts: int = 512, k: int = 10) -> np.ndarray:
    """max over chips of the local count when the top-k is a uniform random k-subset of the experts."""

    rng = np.random.default_rng(seed)
    ids = np.argsort(rng.random((n_draws, n_experts)), axis=1)[:, :k]
    counts = np.stack([np.sum(ids // (n_experts // CHIPS) == c, axis=1) for c in range(CHIPS)], axis=1)
    return counts.max(axis=1)
