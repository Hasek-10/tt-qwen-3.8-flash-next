# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Two whole-step runs of full.py (``--observe``) against the oracle and against each other, as for M3: per-layer residuals,
top-1, KL, the final hidden state.  Off-chip.

    python compare_runs.py ORACLE.npz TODAY.npz BUILD.npz [OUT.json]
"""

import json
import sys

import numpy as np
import torch


def rel(x, o):
    return float(np.sqrt(((x.astype(np.float64) - o) ** 2).mean()) / np.sqrt((o.astype(np.float64) ** 2).mean()))


def kl(p, q):
    lp, lq = torch.log_softmax(torch.from_numpy(p).double(), -1), torch.log_softmax(torch.from_numpy(q).double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).numpy()


def pcc(x, o):
    return np.array([np.corrcoef(a.astype(np.float64), b.astype(np.float64))[0, 1] for a, b in zip(x, o)])


def main():
    o, a, b = (np.load(p) for p in sys.argv[1:4])
    n = min(len(a["ids"]), len(b["ids"]), len(o["ids"]))
    assert np.array_equal(a["ids"][:n], o["ids"][:n]) and np.array_equal(b["ids"][:n], o["ids"][:n])
    lo, la, lb = o["logits"][:n], a["logits"][:n], b["logits"][:n]
    to, ta, tb = lo.argmax(1), la.argmax(1), lb.argmax(1)
    rec = {"tokens": int(n), "top1_equals_oracle": {"today": int((ta == to).sum()), "build": int((tb == to).sum())}, "top1_build_equals_today": int((tb == ta).sum()),
           "kl_oracle_to": {"today": float(kl(lo, la).mean()), "build": float(kl(lo, lb).mean())}, "kl_today_to_build": float(kl(la, lb).mean()),
           "hidden_pcc_median_against_oracle": {"today": float(np.median(pcc(a["hidden"][:n], o["hidden"][:n]))), "build": float(np.median(pcc(b["hidden"][:n], o["hidden"][:n])))},
           "hidden_rel_rms_against_oracle": {"today": rel(a["hidden"][:n], o["hidden"][:n]), "build": rel(b["hidden"][:n], o["hidden"][:n])}}
    if "layers" in a.files and "layers" in b.files:
        layers = a["layers"].shape[1]
        per = [(rel(a["layers"][:n, l], o[f"layer{l}"][:n]), rel(b["layers"][:n, l], o[f"layer{l}"][:n]), rel(b["layers"][:n, l], a["layers"][:n, l])) for l in range(layers)]
        rec["layers"] = {"today_against_oracle": [p[0] for p in per], "build_against_oracle": [p[1] for p in per], "build_against_today": [p[2] for p in per],
                         "build_closer_to_oracle_on": int(sum(p[1] < p[0] for p in per)), "of": layers}
        qsa = [l for l in range(layers) if l % 4 == 3]
        print("residual against the oracle, today / build (build against today), QSA layers: "
              + "; ".join(f"L{l} {per[l][0]:.2e} / {per[l][1]:.2e} ({per[l][2]:.2e})" for l in qsa))
        print(f"build closer to the oracle on {rec['layers']['build_closer_to_oracle_on']} of {layers} layers; last layer {per[-1][0]:.3e} / {per[-1][1]:.3e}")
    t = rec["top1_equals_oracle"]
    print(f"top-1 = oracle: today {t['today']}, build {t['build']} of {n}; build = today {rec['top1_build_equals_today']}; KL oracle->today "
          f"{rec['kl_oracle_to']['today']:.3f}, oracle->build {rec['kl_oracle_to']['build']:.3f}, today->build {rec['kl_today_to_build']:.3f}; hidden PCC median "
          f"{rec['hidden_pcc_median_against_oracle']['today']:.4f} / {rec['hidden_pcc_median_against_oracle']['build']:.4f}")
    if len(sys.argv) > 4:
        json.dump(rec, open(sys.argv[4], "w"), indent=1)


if __name__ == "__main__":
    main()
