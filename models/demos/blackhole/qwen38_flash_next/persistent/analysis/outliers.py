"""Rows whose new residual is far from float64: are they the top-10 near-tie rows, and what does today's 5-row path give there?"""
import glob, json, os, sys
import numpy as np
root = os.path.expanduser('~/flash-next-persistent/runs'); pre = sys.argv[1] if len(sys.argv) > 1 else ''
cap = os.path.expanduser('~/flash-next-persistent/captures-attn')
for p in (1, 2):
    today = {}
    for f in glob.glob(f'{root}/{pre}chain-today-five-2026*/time5-p{p}-layer*.json'):
        for t in json.load(open(f)):
            for i, e in enumerate(t['residual_out']):
                today[(t['layer'], t['start'] + i)] = e['rms_rel']
    seen = {}
    for L in (2, 12, 47):
        z = np.load(f'{cap}/refs-p{p}-layer{L}.npz')
        for d in glob.glob(f'{root}/{pre}rows-p{p}-L{L}-2026*'):
            for f in glob.glob(d + '/*.json'):
                r = json.load(open(f))
                if r['check']:
                    continue
                for key, q in r['results'].items():
                    k = int(key.split(':')[1])
                    seen.setdefault((L, k), []).append((r['rows'], q['residual_out']['rms_rel'], sorted(q['ids']) == sorted(q['ids_ref']), q['block_in']['rms_rel']))
    big = {k: v for k, v in seen.items() if max(x[1] for x in v) > 1e-2}
    miss = {k for k, v in seen.items() if not all(x[2] for x in v)}
    print(f'{p} pair(s): {len(seen)} distinct (layer, row); residual error above 1e-2 on {sorted(big)}; top-10 set differs on {sorted(miss)}')
    for (L, k), v in sorted(big.items()):
        z = np.load(f'{cap}/refs-p{p}-layer{L}.npz'); lg = np.sort(z[f'{k}|logits'])[::-1]
        print(f'   layer {L} row {k}: gap between the 10th and 11th logit {lg[9] - lg[10]:.1e} (10th to 9th {lg[8] - lg[9]:.1e}); persistent by rows a step {[(m, f"{e:.1e}", "set ok" if ok else "set differs") for m, e, ok, _ in sorted(v)]}; block input {max(x[3] for x in v):.1e}; today 5 rows on this row: {today.get((L, k), "not in today\'s windows")}')
    others = [x[1] for k, v in seen.items() if k not in big for x in v]
    print(f'   every other row: residual median {np.median(others):.1e}, max {max(others):.1e}')
