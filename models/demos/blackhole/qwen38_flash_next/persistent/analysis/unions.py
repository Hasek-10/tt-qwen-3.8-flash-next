"""How many distinct experts do M consecutive rows pick?  (an MTP verify pass decodes consecutive positions)"""
import os, sys
import numpy as np
d = os.path.expanduser('~/flash-next-persistent/captures-attn')
allw = {m: [] for m in (1, 2, 3, 4, 5)}
for L in (2, 3, 4, 5, 12, 47):
    ids = np.load(f'{d}/layer{L}.npz')['indices'].reshape(51, 10)
    line = []
    for m in allw:
        u = [len(set(ids[i:i + m].ravel())) for i in range(51 - m + 1)]
        allw[m] += u
        line.append(f'{m} rows: mean {np.mean(u):.1f} p90 {np.percentile(u, 90):.0f} max {max(u)}')
    print(f'layer {L}: ' + '; '.join(line))
for m, u in allw.items():
    print(f'all: {m} rows mean {np.mean(u):.2f} median {np.median(u):.0f} p90 {np.percentile(u, 90):.0f} min {min(u)} max {max(u)} of {10 * m}; windows {len(u)}')
# how many rows use an expert of the union
ids = np.concatenate([np.load(f'{d}/layer{L}.npz')['indices'].reshape(1, 51, 10) for L in (2, 3, 4, 5, 12, 47)])
share = np.zeros(6)
for l in range(6):
    for i in range(47):
        _, c = np.unique(ids[l, i:i + 5].ravel(), return_counts=True)
        share += np.bincount(c, minlength=6)
print('5 rows: share of the union used by 1..5 rows', np.round(share[1:] / share.sum(), 3))
