"""Summarise the evidence runs: timing, per-step checksums, top-10, and the component rule against today's chain."""
import glob, json, os
import numpy as np
root = os.path.expanduser('~/flash-next-persistent/runs')
last = lambda p: sorted(glob.glob(f'{root}/{p}-2026*'))[-1]
load = lambda d: [json.load(open(f)) for f in glob.glob(d + '/*.json')]
CH = {1: lambda L: last('chain-l2') + f'/chain-layer{L}.json' if L == 2 else last('chain-l12-47') + f'/chain-layer{L}.json', 2: lambda L: last('chain-ev-p2') + f'/chain-p2-layer{L}.json'}
for p in (1, 2):
    print(f'===== {p} gated-residual pair(s)')
    allmed, steps_all, bad_all, over_all, worse_all = [], 0, 0, 0, 0
    for L in (2, 12, 47):
        c, t = last(f'layer-ev-p{p}-check-L{L}'), last(f'layer-ev-p{p}-time-L{L}')
        C, T = load(c), load(t)
        med = [max(x['period_med'] for x in r['timing']) for r in T]; p99 = [max(x['period_p99'] for x in r['timing']) for r in T]; host = [r['host_us_per_step'] for r in T]
        bad, steps = sum(len(r['steps_with_a_different_checksum']) for r in C), sum(r['steps'] for r in C)
        same = tot = 0
        for f in glob.glob(t + '/*.npz'):
            a, b = np.load(f), np.load(c + '/' + os.path.basename(f).replace('.npz', '-check.npz'))
            for k in a.files:
                if not k.startswith('stamps') and 'raw' not in k:
                    tot += 1; same += np.array_equal(a[k], b[k])
        o = {k: v for r in T for k, v in r['results'].items()}
        st = lambda d, r: sorted(d[r]['ids']) == sorted(d[r]['ids_ref'])
        print(f'layer {L}: median {np.median(med):.2f} us, medians {min(med):.2f}-{max(med):.2f}, worst p99 {max(p99):.2f}; host clock median {np.median(host):.2f}; {len(T)} row pairs')
        print(f'   checksummed steps {steps}, inconsistent {bad}; timing and check outputs identical on {same} of {tot} arrays; chips agree on all rows {all(v["chips_agree"] for v in o.values())}')
        allmed += med; steps_all += steps; bad_all += bad
        try: ch = json.load(open(CH[p](L)))
        except (IndexError, FileNotFoundError): print('   (no chain run yet)'); continue
        rows = sorted(o, key=int); assert set(rows) <= set(ch)
        print(f'   top-10 set equals float64: persistent {sum(st(o, r) for r in rows)}, chain {sum(st(ch, r) for r in rows)} of {len(rows)}; same order {sum(o[r]["ids"] == o[r]["ids_ref"] for r in rows)}, {sum(ch[r]["ids"] == ch[r]["ids_ref"] for r in rows)}; both pick the same set {sum(sorted(o[r]["ids"]) == sorted(ch[r]["ids"]) for r in rows)}')
        for k in (('attn_block_in', 'residual_mid') if p == 2 else ()) + ('block_in', 'residual_update', 'residual_out'):
            x, y = (np.array([d[r][k]['rms_rel'] for r in rows]) for d in (o, ch))
            px, py = (min(d[r][k]['pcc'] for r in rows) for d in (o, ch))
            over = [r for r, a, b in zip(rows, x, y) if a > 1.1 * b + 1e-3]; worse = [(r, f'{a:.1e}', f'{b:.1e}') for r, a, b in zip(rows, x, y) if a >= b]
            over_all += len(over); worse_all += len(worse)
            print(f'   {k:16s} persistent {np.median(x):.2e} (max {x.max():.2e}) pcc>={px:.6f} | chain {np.median(y):.2e} (max {y.max():.2e}) pcc>={py:.6f} | over the rule {over} | not better {worse[:4]}{" ..." if len(worse) > 4 else ""} ({len(worse)})')
    print(f'all layers: median of medians {np.median(allmed):.2f}, range {min(allmed):.2f}-{max(allmed):.2f}; steps {steps_all}, inconsistent {bad_all}; rule violations {over_all}; row-quantities where the chain is as good or better {worse_all}')
