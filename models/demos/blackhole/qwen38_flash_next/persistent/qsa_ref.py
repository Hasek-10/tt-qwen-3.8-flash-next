# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""One QSA layer's attention in float64 on the tensors ``full.py --qsa-capture`` saved from today's eager body, piece by
piece, each piece from the DEVICE's inputs to that piece (so an error does not carry from one piece to the next):

  projections   layer input -> index query, raw index key, query, gate, key, value (weights from the checkpoint)
  scores        index query and block keys -> block scores
  selection     scores -> the 512 best complete blocks (the reference's rule: torch.topk)
  attention     query, the cache rows (V then K) the device's index row names -> sum p V  (today's ``sparse_sdpa`` output)
  gate          that times sigmoid(gate)
  output        the gated values of the four chips through the output projection

    python -m models.demos.blackhole.qwen38_flash_next.persistent.qsa_ref CAPTURE.npz [--layers 3,47]

No device is opened.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

CHECKPOINT = "/data/Qwen3.8-Flash-Next"
HEADS, HEAD_DIM, INDEX_DIM, ROPE_DIM, RING, BUDGET, RATIO = 6, 256, 128, 64, 4, 2048, 4


def bf16(u16: np.ndarray) -> np.ndarray:
    """BF16 bit patterns -> float64."""

    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def to_bf16(x: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.asarray(x, np.float32)).to(torch.bfloat16).float().numpy().astype(np.float64)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * (1.0 + weight)


def rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    r = cos.shape[-1]
    a, rest = x[..., :r], x[..., r:]
    half = np.concatenate([-a[..., r // 2 :], a[..., : r // 2]], -1)
    return np.concatenate([a * cos + half * sin, rest], -1)


def weights(layer: int):
    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.tt.qsa import Qwen38QSAWeights

    return Qwen38QSAWeights.from_checkpoint(Qwen38Checkpoint(Path(CHECKPOINT)), layer)


def record(z, layer: int, position: int) -> dict:
    p = f"L{layer}_p{position}_"
    return {n[len(p) :]: z[n] for n in z.files if n.startswith(p)}


def positions(z, layer: int) -> list[int]:
    return sorted({int(n.split("_")[1][1:]) for n in z.files if n.startswith(f"L{layer}_p")})


def block_scores(index_query: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """index_query [4 heads, 128] (normed and rotated), keys [blocks, 128] -> [blocks]."""

    return np.maximum(keys @ index_query.T, 0.0).sum(1) / math.sqrt(INDEX_DIM)


def attention(query: np.ndarray, kv: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """One chip: query [6, 256] (normed and rotated), kv [tokens, 512] (a row is V then K, as today's packed cache), rows the
    selected tokens -> [6, 256]."""

    v, k = kv[rows, :HEAD_DIM], kv[rows, HEAD_DIM:]
    s = query @ k.T / math.sqrt(HEAD_DIM)
    e = np.exp(s - s.max(1, keepdims=True))
    return (e / e.sum(1, keepdims=True)) @ v


def attention_bf16_scores(query: np.ndarray, kv: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``attention`` in the eager layer's form: ``sparse_sdpa`` packs the raw scores q.k (before the 1/sqrt(HEAD_DIM) scale) into a BF16
    buffer (cb_qk_im, sparse_sdpa_program_factory.cpp) and subtracts the maximum after that, so every logit is rounded to 8 significant
    bits (a step of 2 to 4 at the draft layer's logits of 256 to 1024) before the exp."""

    v, k = kv[rows, :HEAD_DIM], kv[rows, HEAD_DIM:]
    s = to_bf16(query @ k.T)
    e = np.exp((s - s.max(1, keepdims=True)) / math.sqrt(HEAD_DIM))
    return (e / e.sum(1, keepdims=True)) @ v


def compare(got: np.ndarray, want: np.ndarray) -> float:
    got, want = np.asarray(got, np.float64).reshape(-1), np.asarray(want, np.float64).reshape(-1)
    return float(np.sqrt(((got - want) ** 2).mean()) / max(np.sqrt((want**2).mean()), 1e-30))


def check(z, layer: int, position: int, w=None) -> dict:
    r = record(z, layer, position)
    kv = bf16(z[f"L{layer}_kv_bf16"])  # [4, tokens, 512]
    keys = bf16(z[f"L{layer}_block_keys_bf16"])
    complete = int(r["complete_blocks"])
    out = {"position": position, "complete_blocks": complete}

    iq = r["index_query"].reshape(RING, INDEX_DIM).astype(np.float64)
    want = block_scores(iq, keys[:complete])
    got = r["scores"][:complete].astype(np.float64)
    out["scores"] = compare(got, want)

    # the reference's selection on the device's scores, and on float64 scores
    k = min(BUDGET // RATIO, complete)
    dev_ids = set(r["block_ids"][:k].tolist())
    topk_dev = set(torch.from_numpy(got.astype(np.float32)).topk(k).indices.tolist())
    topk_ref = set(torch.from_numpy(want.astype(np.float32)).topk(k).indices.tolist())
    out["selection"] = {"k": k, "device_vs_topk_of_device_scores": len(dev_ids - topk_dev), "device_vs_topk_of_float64_scores": len(dev_ids - topk_ref)}

    rows = r["sparse_indices"]
    rows = rows[rows < kv.shape[1]]
    out["selected_rows"] = int(len(rows))
    expect = np.concatenate([np.arange(4 * b, 4 * b + 4) for b in r["block_ids"][:k]] + [np.arange(4 * complete, position + 1)])
    out["rows_are_blocks_then_tail"] = bool(np.array_equal(rows, expect))
    q = r["query"].reshape(RING, HEADS, HEAD_DIM).astype(np.float64)
    sd = np.stack([attention(q[c], kv[c], rows) for c in range(RING)])  # [4, 6, 256]
    dev_sd = r["sdpa"].reshape(RING, -1, HEAD_DIM)[:, :HEADS].astype(np.float64)
    out["attention"] = compare(dev_sd, sd)
    s_all = np.concatenate([(q[c] @ kv[c][rows, HEAD_DIM:].T / 16.0).reshape(-1) for c in range(RING)])
    out["score_range"] = (float(s_all.min()), float(s_all.max()))

    gate = r["gate"].reshape(RING, HEADS * HEAD_DIM).astype(np.float64)
    gated = dev_sd.reshape(RING, -1) / (1.0 + np.exp(-gate))
    dev_gated = r["gated"].reshape(RING, -1).astype(np.float64)
    out["gate"] = compare(dev_gated, gated)

    if w is not None:
        x = r["input"].reshape(-1).astype(np.float64)
        f = lambda t: t.float().numpy().astype(np.float64)
        total = sum(dev_gated[c] @ f(w.device_shard(c).out).T for c in range(RING))
        out["output"] = compare(r["output"].reshape(-1), total)
        cos, sin = r["cos"].reshape(-1).astype(np.float64), r["sin"].reshape(-1).astype(np.float64)
        proj = {"index_query": [], "raw_key": [], "query": [], "gate": [], "key": [], "value": []}
        for c in range(RING):
            s = w.device_shard(c)
            proj["index_query"].append(rope(rms_norm(f(s.index_q) @ x, f(s.index_q_norm), w.rms_norm_eps), cos, sin))
            proj["raw_key"].append(f(s.index_k) @ x)
            qg = (f(s.qg) @ x).reshape(HEADS, 2, HEAD_DIM)
            proj["query"].append(rope(rms_norm(qg[:, 0], f(s.q_norm), w.rms_norm_eps), cos, sin))
            proj["gate"].append(qg[:, 1])
            proj["key"].append(rope(rms_norm(f(s.k) @ x, f(s.k_norm), w.rms_norm_eps), cos, sin))
            proj["value"].append(f(s.v) @ x)
        for name, ref in proj.items():
            out[f"proj_{name}"] = compare(r[name].reshape(RING, -1), np.stack(ref).reshape(RING, -1))
        # the row this step appended, and the block key when the step completed a block
        out["kv_row"] = compare(kv[:, position], np.concatenate([np.stack(proj["value"]), np.stack(proj["key"])], 1)) if position < kv.shape[1] else None
        out["kv_row_device"] = compare(kv[:, position], np.concatenate([r["value"].reshape(RING, -1), r["key"].reshape(RING, -1)], 1)) if position < kv.shape[1] else None
    return out


def lowest_index_select(scores_bf16: np.ndarray, k: int) -> tuple[np.ndarray, dict]:
    """The selection kernels' rule (select.py): every block above the K-th score and, of the blocks equal to it, the lowest
    block numbers.  ``scores_bf16``: float values that are exact BF16.  -> (sorted block numbers, the tie counts)."""

    s = np.asarray(scores_bf16, np.float32)
    k = min(k, len(s))
    kth = np.sort(s)[::-1][k - 1]
    above, equal = np.flatnonzero(s > kth), np.flatnonzero(s == kth)
    chosen = np.sort(np.concatenate([above, equal[: k - len(above)]]))
    return chosen, {"kth_score": float(kth), "above": int(len(above)), "equal": int(len(equal)), "taken_of_equal": int(k - len(above))}


def tie_effect(z, layer: int, position: int, w=None) -> dict:
    """Where the tie rule changes the selected set, on the device's own BF16 scores, and what that does to the attention
    output: float64 on the device's query, gate and cache rows, once with today's blocks and once with the lowest-index rule."""

    r = record(z, layer, position)
    kv = bf16(z[f"L{layer}_kv_bf16"])
    complete = int(r["complete_blocks"])
    k = min(BUDGET // RATIO, complete)
    scores = r["scores"][:complete].astype(np.float32)
    today = np.sort(r["block_ids"][:k])
    mine, ties = lowest_index_select(scores, k)
    topk = np.sort(torch.from_numpy(scores).topk(k).indices.numpy())
    out = {"position": position, "k": k, **ties, "mine_not_in_todays": int(len(np.setdiff1d(mine, today))), "mine_not_in_torch_topk": int(len(np.setdiff1d(mine, topk))),
           "todays_not_in_torch_topk": int(len(np.setdiff1d(today, topk)))}
    swapped = np.setxor1d(mine, today)
    out["all_differences_are_ties"] = bool(np.all(scores[swapped] == ties["kth_score"]))
    out["todays_below_the_kth"] = int((scores[today] < ties["kth_score"]).sum())  # blocks today's sort took that score less than the K-th
    tail = np.arange(4 * complete, position + 1)
    rows_of = lambda blocks: np.concatenate([np.concatenate([np.arange(4 * b, 4 * b + 4) for b in blocks]), tail]).astype(np.int64)
    q = r["query"].reshape(RING, HEADS, HEAD_DIM).astype(np.float64)
    gate = 1.0 / (1.0 + np.exp(-r["gate"].reshape(RING, HEADS * HEAD_DIM).astype(np.float64)))
    a = np.stack([attention(q[c], kv[c], rows_of(today)).reshape(-1) * gate[c] for c in range(RING)])
    b = np.stack([attention(q[c], kv[c], rows_of(mine)).reshape(-1) * gate[c] for c in range(RING)])
    out["gated_rms_difference"] = compare(b, a)
    if w is not None:
        f = lambda t: t.float().numpy().astype(np.float64)
        oa = sum(a[c] @ f(w.device_shard(c).out).T for c in range(RING))
        ob = sum(b[c] @ f(w.device_shard(c).out).T for c in range(RING))
        out["output_rms_difference"] = compare(ob, oa)
        out["output_max_abs_difference"] = float(np.abs(ob - oa).max())
        out["output_rms"] = float(np.sqrt((oa**2).mean()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--layers", default="")
    ap.add_argument("--no-weights", action="store_true")
    ap.add_argument("--ties", action="store_true", help="also: where the lowest-index tie rule changes the selected set and the output")
    a = ap.parse_args(argv)
    z = np.load(a.capture)
    layers = [int(v) for v in a.layers.split(",")] if a.layers else [int(v) for v in z["layers"]]
    for layer in layers:
        w = None if a.no_weights else weights(layer)
        for position in positions(z, layer):
            o = check(z, layer, position, w)
            sel = o["selection"]
            print(f"== layer {layer} position {position}: {o['complete_blocks']} complete blocks, {o['selected_rows']} rows selected (blocks then tail: {o['rows_are_blocks_then_tail']}); "
                  f"device against float64 on the device's inputs, rms: scores {o['scores']:.2e}, attention {o['attention']:.2e}, gate {o['gate']:.2e}"
                  + (f", output {o['output']:.2e}" if "output" in o else "") + f"; scores q.k/16 in [{o['score_range'][0]:.1f}, {o['score_range'][1]:.1f}]", flush=True)
            print(f"   selection, top {sel['k']}: device's blocks not in torch.topk of the device's scores {sel['device_vs_topk_of_device_scores']}, "
                  f"not in torch.topk of float64 scores {sel['device_vs_topk_of_float64_scores']}", flush=True)
            if w is not None:
                print("   projections from the layer input: " + ", ".join(f"{n[5:]} {o[n]:.2e}" for n in o if n.startswith("proj_"))
                      + (f"; the row the step appended (V then K) {o['kv_row']:.2e}, against the device's own key and value {o['kv_row_device']:.2e}"
                         if o.get("kv_row") is not None else ""), flush=True)
            if a.ties:
                t = tie_effect(z, layer, position, w)
                print(f"   ties: K-th score {t['kth_score']:.4g}, {t['above']} above, {t['equal']} equal ({t['taken_of_equal']} taken); lowest-index rule against today's top-k: "
                      f"{t['mine_not_in_todays']} blocks differ (all ties at the K-th score: {t['all_differences_are_ties']}; today's blocks scoring below the K-th: "
                      f"{t['todays_below_the_kth']}); against torch.topk {t['mine_not_in_torch_topk']}; today's against torch.topk {t['todays_not_in_torch_topk']}; "
                      f"gated attention differs by {t['gated_rms_difference']:.2e} rms"
                      + (f", the layer's attention output by {t['output_rms_difference']:.2e} rms (largest element {t['output_max_abs_difference']:.2e} of rms {t['output_rms']:.2e})"
                         if "output_rms_difference" in t else ""), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
