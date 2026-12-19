"""Pick windows of consecutive captured rows by how much the rows share experts: the most, the least, and typical ones."""
import os
import numpy as np
d = os.path.expanduser('~/flash-next-persistent/captures-attn')
for L in (2, 12, 47):
    ids = np.load(f'{d}/layer{L}.npz')['indices'].reshape(51, 10)
    for m in (2, 3, 5):
        u = [(len(set(ids[i:i + m].ravel())), i) for i in range(51 - m + 1)]
        s = sorted(u)
        med = s[len(s) // 2]
        print(f'layer {L} rows {m}: most shared (union, start) {s[0]} {s[1]}; typical {med}; least shared {s[-2]} {s[-1]}; max possible {10 * m}')
