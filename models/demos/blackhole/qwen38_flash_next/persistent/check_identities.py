# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The two design identities and E[max] on a real layer's weights (no device):

    python -m models.demos.blackhole.qwen38_flash_next.persistent.check_identities --layer 2 --out FILE.json

1. hidden-unit slicing of the routed experts: sum over the 4 chips' slices == the whole expert, on bfp4-decoded
   layer weights (fp64: exact up to rounding; fp32 with bf16 h: the device's operands);
2. the router split by input rows: top-10 set and order of the split (4 partials summed in rank order) against the
   chain (one fp32 accumulation over K), on proxy inputs (the layer has no captured MoE inputs on this box): real
   token embeddings at unit RMS and Gaussian rows; every disagreement is reported with its logit gap;
3. E[max over chips of the local expert count]: uniform top-10 (simulation) and the real router on the proxies."""

from __future__ import annotations

import argparse
import json

import numpy as np

from models.demos.blackhole.qwen38_flash_next.persistent import reference_np as ref
from models.demos.blackhole.qwen38_flash_next.persistent.bench import CHECKPOINT, load_expert_mats, quantize_bfp4


def load(name_suffix: str, layer: int | None, rows=None):
    from safetensors import safe_open

    idx = json.load(open(f"{CHECKPOINT}/model.safetensors.index.json"))["weight_map"]
    name = f"model.language_model.layers.{layer}.{name_suffix}" if layer is not None else f"model.language_model.{name_suffix}"
    with safe_open(f"{CHECKPOINT}/{idx[name]}", framework="pt") as f:
        sl = f.get_slice(name)
        t = sl[rows] if rows is not None else sl[:]
    return t.float().numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(7)
    report = {"layer": a.layer}

    # 1. slicing
    dec = quantize_bfp4(load_expert_mats(a.layer, list(range(a.experts))))
    worst64, worst32 = 0.0, 0.0
    for e in range(a.experts):
        x = ref.bf16(rng.standard_normal(2560).astype(np.float32))
        w01, w2 = dec[("w01", e)], dec[("w2", e)]
        gu = x.astype(np.float64) @ w01.astype(np.float64)
        full64 = (ref.silu(gu[:640]) * gu[640:]) @ w2.astype(np.float64)
        parts64 = sum(ref.expert_slice_partial(x.astype(np.float64), w01.astype(np.float64), w2.astype(np.float64), c, round_h=False) for c in range(4))
        worst64 = max(worst64, float(np.max(np.abs(parts64 - full64)) / np.max(np.abs(full64))))
        full32 = ref.experts_reference(x, {("w01", 0): w01, ("w2", 0): w2}, 1)["y"][0]
        parts32 = np.sum([ref.expert_slice_partial(x, w01, w2, c) for c in range(4)], axis=0, dtype=np.float32)
        worst32 = max(worst32, float(np.sqrt(np.mean((parts32 - full32) ** 2)) / np.sqrt(np.mean(full32**2))))
    report["slicing"] = {"experts": a.experts, "max_abs_rel_fp64": worst64, "rms_rel_fp32_bf16h": worst32}

    # 2. router split, 3. E[max]
    router_t = load("mlp.gate.weight", a.layer).T.copy()  # (2560, 512)
    from safetensors import safe_open

    idx = json.load(open(f"{CHECKPOINT}/model.safetensors.index.json"))["weight_map"]
    ename = "model.language_model.embed_tokens.weight"
    with safe_open(f"{CHECKPOINT}/{idx[ename]}", framework="pt") as f:
        vocab = f.get_slice(ename).get_shape()[0]
    emb_rows = np.sort(rng.choice(vocab, size=a.rows, replace=False))
    emb = np.stack([load("embed_tokens.weight", None, rows=int(r)) for r in emb_rows])
    emb = emb / np.sqrt(np.mean(emb.astype(np.float64) ** 2, axis=1, keepdims=True))
    gauss = rng.standard_normal((a.rows, 2560))
    out = {}
    for name, inputs in (("embeddings", emb), ("gaussian", gauss)):
        set_flips, order_flips, gaps, maxcounts = [], 0, [], []
        for i, h in enumerate(inputs):
            h = ref.bf16(h.astype(np.float32))
            lc = ref.router_chain_logits(h, router_t)
            ls = ref.router_split_logits(h, router_t)
            tc, ts = ref.topk_ids(lc), ref.topk_ids(ls)
            srt = np.sort(lc.astype(np.float64))[::-1]
            gaps.append(float(srt[9] - srt[10]))
            if set(tc) != set(ts):
                set_flips.append({"row": i, "gap_10_11": float(srt[9] - srt[10]), "max_logit_diff": float(np.max(np.abs(lc - ls)))})
            elif not np.array_equal(tc, ts):
                order_flips += 1
            maxcounts.append(ref.max_chip_count(tc))
        g = np.array(gaps)
        out[name] = {
            "rows": len(inputs),
            "top10_set_disagreements": len(set_flips),
            "set_disagreement_examples": set_flips[:5],
            "top10_order_only_disagreements": order_flips,
            "gap_10_11_min": float(g.min()),
            "gap_10_11_p1": float(np.percentile(g, 1)),
            "rows_with_gap_below_1e-4": int(np.sum(g < 1e-4)),
            "E_max_chip_count": float(np.mean(maxcounts)),
            "max_chip_count_hist": {int(k): int(v) for k, v in zip(*np.unique(maxcounts, return_counts=True))},
        }
    u = ref.uniform_max_chip_count()
    out["uniform"] = {"E_max_chip_count": float(u.mean()), "hist": {int(k): float(v / len(u)) for k, v in zip(*np.unique(u, return_counts=True))}}
    report["router_split_and_emax"] = out
    json.dump(report, open(a.out, "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
