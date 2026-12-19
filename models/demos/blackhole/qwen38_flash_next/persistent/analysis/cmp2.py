import json, glob, os, numpy as np
root = os.path.expanduser('~/flash-next-persistent/runs'); last = lambda p: sorted(glob.glob(f'{root}/{p}-*'))[-1]
for L in (2, 12, 47):
    c, t = last(f'layer-wide-check-L{L}'), last(f'layer-wide-time-L{L}')
    same = tot = 0
    for f in glob.glob(t + '/*.npz'):
        a = np.load(f); b = np.load(c + '/' + os.path.basename(f).replace('-s200', '-s40-check'))
        for k in a.files:
            if k.endswith('_residual') or k.endswith('_block'):
                tot += 1; same += np.array_equal(a[k], b[k])
    print(f'layer {L}: timed and checked runs give identical outputs on {same} of {tot} arrays')
    ours = {k: v for f in glob.glob(t + '/*.json') for k, v in json.load(open(f))['results'].items()}
    fs = sorted(glob.glob(f'{root}/chain-*/chain-layer{L}.json'))
    if not fs: continue
    ch = json.load(open(fs[-1])); rows = sorted(set(ours) & set(ch), key=int)
    for k in ('block_in', 'residual_update', 'residual_out'):
        o = np.array([ours[r][k]['rms_rel'] for r in rows]); q = np.array([ch[r][k]['rms_rel'] for r in rows])
        op = np.array([ours[r][k]['pcc'] for r in rows]); qp = np.array([ch[r][k]['pcc'] for r in rows])
        print(f'   {k}: persistent median {np.median(o):.2e} max {o.max():.2e} pcc min {op.min():.6f} | chain median {np.median(q):.2e} max {q.max():.2e} pcc min {qp.min():.6f} | rows over 1.10 x chain + 1e-3: {[r for r, x, y in zip(rows, o, q) if x > 1.1 * y + 1e-3]}')
    s = lambda d, r: sorted(d[r]['ids']) == sorted(d[r]['ids_ref'])
    print(f"   top-10 set equals the float64 reference: persistent {sum(s(ours, r) for r in rows)}, chain {sum(s(ch, r) for r in rows)} of {len(rows)}; same order: {sum(ours[r]['ids'] == ours[r]['ids_ref'] for r in rows)}, {sum(ch[r]['ids'] == ch[r]['ids_ref'] for r in rows)}; persistent and chain pick the same set on {sum(sorted(ours[r]['ids']) == sorted(ch[r]['ids']) for r in rows)}")
