import json, glob, os, numpy as np
root = os.path.expanduser('~/flash-next-persistent/runs')
for L in (2, 12, 47):
    c = sorted(glob.glob(f'{root}/layer-wide-check-L{L}-*'))[-1]; t = sorted(glob.glob(f'{root}/layer-wide-time-L{L}-*'))[-1]
    C = [json.load(open(f)) for f in glob.glob(c + '/*.json')]; T = [json.load(open(f)) for f in glob.glob(t + '/*.json')]
    bad = sum(len(r['steps_with_a_different_checksum']) for r in C); steps = sum(r['steps'] for r in C)
    rows = {k: v for r in C for k, v in r['results'].items()}
    per = [max(x['period_med'] for x in r['timing']) for r in T]; p99 = [max(x['period_p99'] for x in r['timing']) for r in T]
    g = lambda k, m='rms_rel': np.array([v[k][m] for v in rows.values()])
    miss = [(k, v['gap_10_11'], sorted(v['ids']) == sorted(v['ids_ref'])) for k, v in rows.items() if not v['top10_matches_reference']]
    print(f'layer {L}: {len(T)} pairs; period median {np.median(per):.2f}, range {min(per):.2f}-{max(per):.2f}, worst p99 {max(p99):.2f} us')
    print(f'   steps checked {steps}, inconsistent {bad}; rows {len(rows)}, top-10 order differs on {miss}; chips agree {all(v["chips_agree"] for v in rows.values())}')
    for k in ('block_in', 'residual_update', 'residual_out'): print('   ', k, 'rms_rel median %.2e max %.2e' % (np.median(g(k)), g(k).max()), 'pcc min %.7f' % g(k, 'pcc').min())
