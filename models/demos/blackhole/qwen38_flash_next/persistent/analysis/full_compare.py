"""M3: today's path and the hybrid against the CPU oracle and against each other, on the teacher-forced prompt.

    python full_compare.py TODAY.npz HYBRID.npz [ORACLE.npz]

Per token: top-1 of the logits, KL divergence of the next-token distributions (nats), PCC of the final hidden state and of the
layer-47 residual; with the per-layer residuals saved (--observe), each layer's rms error against the oracle."""
import os, sys
import numpy as np

today, hybrid = np.load(sys.argv[1]), np.load(sys.argv[2])
oracle = np.load(sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser('~/flash-next-persistent/captures-full/oracle.npz'))
n = min(len(today['ids']), len(hybrid['ids']))
assert today['ids'][:n].tolist() == hybrid['ids'][:n].tolist() == oracle['ids'][:n].tolist()


def logp(x):
    x = x.astype(np.float64)
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def kl(p, q):  # sum p (log p - log q), per token
    return (np.exp(p) * (p - q)).sum(axis=1)


def pcc(a, b):
    return np.array([np.corrcoef(x, y)[0, 1] for x, y in zip(a.astype(np.float64), b.astype(np.float64))])


def rms(a, b):
    return np.sqrt(((a - b) ** 2).mean(axis=-1)) / np.sqrt((b**2).mean(axis=-1))


L = {'oracle': logp(oracle['logits'][:n]), 'today': logp(today['logits'][:n]), 'hybrid': logp(hybrid['logits'][:n])}
top = {k: v.argmax(axis=1) for k, v in L.items()}
print(f'tokens {n}; vocabulary {L["oracle"].shape[1]}')
for a, b in (('today', 'oracle'), ('hybrid', 'oracle'), ('hybrid', 'today')):
    d = kl(L[b], L[a])
    print(f'{a:6s} against {b:6s}: top-1 equal on {int((top[a] == top[b]).sum())} of {n}; KL({b} || {a}) mean {d.mean():.2e}, median {np.median(d):.2e}, max {d.max():.2e} '
          f'(token {int(d.argmax())}); logits rms {np.median(rms(today["logits"][:n] if a == "today" else hybrid["logits"][:n], oracle["logits"][:n] if b == "oracle" else today["logits"][:n])):.2e}')
for key, ref in (('hidden', oracle['hidden'][:n]), ('final', oracle['layer47'][:n])):
    for name, z in (('today', today), ('hybrid', hybrid)):
        p = pcc(z[key][:n], ref)
        print(f'{key:6s} {name:6s} against the oracle: PCC min {p.min():.6f}, median {np.median(p):.6f}; rms median {np.median(rms(z[key][:n], ref)):.2e}, max {rms(z[key][:n], ref).max():.2e}')
    p = pcc(hybrid[key][:n], today[key][:n])
    print(f'{key:6s} hybrid against today: PCC min {p.min():.6f}, median {np.median(p):.6f}; rms median {np.median(rms(hybrid[key][:n], today[key][:n])):.2e}')
if 'layers' in today.files and 'layers' in hybrid.files:
    T, H = today['layers'][:n], hybrid['layers'][:n]
    O = np.stack([oracle[f'layer{i}'][:n] for i in range(T.shape[1])], axis=1)
    et, eh, ed = np.median(rms(T, O), axis=0), np.median(rms(H, O), axis=0), np.median(rms(H, T), axis=0)
    print('layer residual, rms median over the tokens (today / hybrid against the oracle; hybrid against today):')
    for i in list(range(0, T.shape[1], 6)) + [T.shape[1] - 1]:
        print(f'  layer {i:2d}: {et[i]:.2e} / {eh[i]:.2e}; {ed[i]:.2e}')
    print(f'  hybrid closer to the oracle than today on {int((eh < et).sum())} of {T.shape[1]} layers')
