"""Five rows a step by variant (runs rows-v{base,fast,probe}-p{1,2}-L{2,12,47}-*): the median step of each window, the median of the
layer medians, the part before routing on chip 0's first hub (which the experts chosen cannot move), and accuracy."""
import glob, json, os, sys
import numpy as np
root = os.path.expanduser('~/flash-next-persistent/runs')
tag = sys.argv[1] if len(sys.argv) > 1 else ''
PRE = ["a: u out", "a: sumsq out", "a: X12", "a: low rank out", "a: z in", "a: block out", "u out", "sumsq out", "X12", "low rank out", "z in", "block out", "block delivered", "X3"]
for p in (1, 2):
    print(f'===== {p} gated-residual pair(s), 5 rows a step')
    for v in ('base', 'fast', 'probe', 'fab2', 'fab1', 'conc', 'turns'):
        per_layer, pre, acc = [], [], []
        for L in (2, 12, 47):
            ds = sorted(glob.glob(f'{root}/rows-v{tag}{v}-p{p}-L{L}-2026*'))
            if not ds:
                continue
            recs = [json.load(open(f)) for f in glob.glob(ds[-1] + '/*.json')]
            med = [w['median'] for r in recs for w in r['per_window']]
            per_layer.append(float(np.median(med)))
            pre += [sum(r['timing'][0]['segments'].get(k, 0.0) for k in PRE) for r in recs]
            acc += [q for r in recs for q in r['results'].values()]
            print(f'  {v:5s} layer {L:2d}: {np.median(med):7.2f} us a step ({min(med):.1f}-{max(med):.1f} over {len(med)} windows)')
        if per_layer:
            sets = sum(sorted(q["ids"]) == sorted(q["ids_ref"]) for q in acc)
            print(f'  {v:5s} median of layer medians {np.median(per_layer):7.2f} us; before routing {np.median(pre):6.2f} us; top-10 set = float64 on {sets} of {len(acc)}, '
                  f'block rms max {max(q["block_in"]["rms_rel"] for q in acc):.2e}, residual rms median {np.median([q["residual_out"]["rms_rel"] for q in acc]):.2e}')
