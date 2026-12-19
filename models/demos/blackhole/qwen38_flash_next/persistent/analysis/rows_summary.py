"""Summarise a multi-row window: persistent us a step by scope, rows and layer; today's 5-row path; accuracy; checksums.

    python rows_summary.py [TAG]     TAG picks runs named rows-TAGp{1,2}-L{2,12,47}-* (default: none)"""
import glob, json, os, sys
import numpy as np
root = os.path.expanduser('~/flash-next-persistent/runs')
tag = sys.argv[1] if len(sys.argv) > 1 else ''
last = lambda p: (sorted(glob.glob(f'{root}/{p}-2026*')) or [None])[-1]
today = {}
d = last('chain-today-five')
for f in glob.glob(f'{d}/time5-*.json') if d else []:
    for t in json.load(open(f)):
        today.setdefault((t['pairs'], t['layer']), []).append(t)
for p in (1, 2):
    print(f'===== {p} gated-residual pair(s)')
    allrows = {}
    for L in (2, 12, 47):
        d = last(f'rows-{tag}p{p}-L{L}')
        if not d:
            continue
        recs = [json.load(open(f)) for f in glob.glob(d + '/*.json')]
        for m in (2, 3, 5):
            T = [r for r in recs if r['rows'] == m and not r['check']]; C = [r for r in recs if r['rows'] == m and r['check']]
            win = [(w['median'], w['p99'], r['union'][str(i)]) for r in T for i, w in enumerate(r['per_window'])]
            res = [q for r in T for q in r['results'].values()]
            bad = sum(len(r['steps_with_a_different_checksum']) for r in C); steps = sum(r['steps'] for r in C)
            med = [w[0] for w in win]
            allrows.setdefault(m, []).extend(med)
            print(f'layer {L} rows {m}: {np.median(med):7.2f} us a step ({min(med):.1f}-{max(med):.1f} over {len(win)} windows, unions {sorted(w[2] for w in win)}), {np.median(med) / m:5.2f} a row, worst p99 {max(w[1] for w in win):.1f}; '
                  f'checksummed steps {steps}, inconsistent {bad}; rows {len(res)}: top-10 set = float64 on {sum(sorted(q["ids"]) == sorted(q["ids_ref"]) for q in res)}, chips agree {all(q["chips_agree"] for q in res)}, '
                  f'block rms max {max(q["block_in"]["rms_rel"] for q in res):.1e}, residual rms median {np.median([q["residual_out"]["rms_rel"] for q in res]):.1e} max {max(q["residual_out"]["rms_rel"] for q in res):.1e}, all passed {all(r["passed"] for r in T + C)}')
        if (p, L) in today:
            t = today[(p, L)]; us = [float(np.median(x['us_per_launch'])) for x in t]
            rms = [e['rms_rel'] for x in t for e in x['residual_out']]
            print(f'   today, 5 rows: {np.median(us):.1f} us a launch ({min(us):.1f}-{max(us):.1f} over {len(t)} windows, experts {sorted(x["experts"] for x in t)}); traced = untraced {sum(x["output_equals_untraced"] for x in t)} of {len(t)}; '
                  f'residual rms median {np.median(rms):.1e} max {max(rms):.1e}')
    t5 = [float(np.median(x['us_per_launch'])) for k, v in today.items() if k[0] == p for x in v]
    for m, v in allrows.items():
        print(f'all layers, rows {m}: median {np.median(v):.1f} us a step, {np.median(v) / m:.1f} a row' + (f'; today 5 rows median {np.median(t5):.1f} -> {np.median(t5) / np.median(v):.2f}x' if m == 5 and t5 else ''))
d = last(f'rows-{tag}rowcalls')
if d:
    for f in glob.glob(d + '/*.json'):
        r = json.load(open(f)); print('one matmul call a row, 5 rows, both pairs, layer 2:', [round(w['median'], 1) for w in r['per_window']], 'us a step')
