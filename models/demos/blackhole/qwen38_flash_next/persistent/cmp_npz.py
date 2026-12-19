# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Two runs' saved arrays, key by key: bit for bit, and if not, how far apart."""
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
for k in sorted(set(a.files) | set(b.files)):
    if k not in a.files or k not in b.files:
        print(f"{k}: only in {'first' if k in a.files else 'second'}")
        continue
    x, y = a[k], b[k]
    if x.shape != y.shape:
        print(f"{k}: shapes {x.shape} and {y.shape}")
        continue
    same = np.array_equal(x, y) if x.dtype.kind != "f" else np.array_equal(x.view(np.uint8), y.view(np.uint8))
    line = f"{k}: {x.shape} {x.dtype} {'BIT-EQUAL' if same else 'DIFFERENT'}"
    if not same and x.dtype.kind == "f":
        d = np.abs(x.astype(np.float64) - y.astype(np.float64))
        line += f"; max abs {d.max():.3e}, elements differing {int((d > 0).sum())} of {d.size}"
        if x.ndim >= 2:
            rows = [int(np.any(d[t] > 0)) for t in range(x.shape[0])]
            line += f"; first differing index {rows.index(1) if 1 in rows else None}"
    print(line)
if "logits" in a.files and "logits" in b.files:
    ta, tb = a["logits"].reshape(a["logits"].shape[0], -1).argmax(1), b["logits"].reshape(b["logits"].shape[0], -1).argmax(1)
    print(f"top-1 equal on {int((ta == tb).sum())} of {len(ta)}")
