"""Round 7, sceptic: how well does TIMING alone, without any picture, tell the look-alike letters apart in Lombard Grid? (CC BY 4.0, Zenodo 3736465; only its json and alignment files, from the sound.)

Same statistic as eval/r7_alike.py: per person the share of pairs in the right order, mean over people, 95% interval over people. Every single measure is given as it falls (below 50% = the other way round).
"all timing": logistic regression on the letter's measures relative to the person's own mean over all letters, trained on other people (10 folds of people).
  python -I eval/r7_scout_timing.py json.zip alignment.zip
"""
import json, sys, zipfile
import numpy as np
from scipy.optimize import minimize
PAIRS = ('bp', 'dt', 'qu', 'sx', 'bd', 'mn')
def rows(js, al):
    js, al = zipfile.ZipFile(js), zipfile.ZipFile(al); have = {n.split('/')[-1][:-5]: n for n in al.namelist() if n.endswith('.json') and 'MACOSX' not in n}; out = []
    for n in js.namelist():
        if not n.endswith('.json') or 'MACOSX' in n: continue
        for r in json.loads(js.read(n)):
            k = f"{r['SPKR']}_{r['COND']}_{r['UTTERANCE']}"
            if r['STATUS'] != 'CORRECT' or k not in have: continue
            words, w = [], []
            P = json.loads(al.read(have[k]))[k]
            for p in P:
                if p['phone'].startswith('SIL'): continue
                w.append((p['phone'][:-2], p['offset'], p['duration']))
                if p['phone'][-1] in 'ES': words.append(w); w = []
            if len(words) != 6: continue
            L = words[3]; a, b = L[0][1], L[-1][1] + L[-1][2]; end = P[-1]['offset'] + P[-1]['duration']; prev = words[2][-1]; nxt = words[4][0]
            out.append(dict(spk=r['SPKR'], voice=r['COND'], code=r['UTTERANCE'], letter=r['UTTERANCE'][3], x={'letter length': b - a, 'first sound': L[0][2], 'last sound': L[-1][2], 'first / letter': L[0][2] / (b - a), 'gap before': a - prev[1] - prev[2],
                       'gap after': nxt[1] - b, 'letter starts at': a, 'clip length': end, 'clip without letter': end - (b - a), 'speed of the rest': (end - (b - a)), 'order in session': int(r['BLOCK']) * 1000 + int(r['INDEX']) * 10 + int(r['SUBINDEX']),
                       'place in block': int(r['SUBINDEX'])}))
    return out
def order(R, s, pair, voice=None):
    a, b = pair; v = []
    for p in sorted({r['spk'] for r in R}):
        q = [[t for r, t in zip(R, s) if r['spk'] == p and r['letter'] == c and voice in (None, r['voice'])] for c in (a, b)]
        if q[0] and q[1]: v.append(np.mean([(y > x) + .5 * (y == x) for x in q[0] for y in q[1]]))
    v = np.array(v); g = np.random.default_rng(0); m = v[g.integers(len(v), size=(4000, len(v)))].mean(1); return f'{100 * v.mean():4.0f} ({100 * np.quantile(m, .025):.0f}-{100 * np.quantile(m, .975):.0f})'
def learned(R, pair, names):
    ppl = sorted({r['spk'] for r in R}); X = np.array([[r['x'][n] for n in names] for r in R]); X = X.copy(); S = np.array([r['spk'] for r in R])
    for p in ppl: i = S == p; X[i] = (X[i] - X[i].mean(0)) / (X[i].std(0) + 1e-6)
    y = np.array([1. if r['letter'] == pair[1] else 0. if r['letter'] == pair[0] else np.nan for r in R]); X = np.c_[X, np.ones(len(X))]; out = np.zeros(len(R))
    for f in range(10):
        te = np.isin(S, ppl[f::10]); tr = ~te & ~np.isnan(y); sg = 2 * y[tr] - 1
        g = lambda w: (np.logaddexp(0, -sg * (X[tr] @ w)).sum() + (w[:-1] ** 2).sum() / 2, X[tr].T @ (-sg / (1 + np.exp(sg * (X[tr] @ w)))) + np.r_[w[:-1], 0]); out[te] = X[te] @ minimize(g, np.zeros(X.shape[1]), jac=True).x
    return out
if __name__ == '__main__':
    R = rows(*sys.argv[1:3]); print(len(R), 'recordings,', len({r['spk'] for r in R}), 'people'); names = [n for n in R[0]['x'] if n != 'speed of the rest']
    print(f"{'':22}" + ''.join(f'{p[0].upper()}/{p[1].upper()}'.rjust(13) for p in PAIRS))
    for n in names: s = [r['x'][n] for r in R]; print(f'{n:22}' + ''.join(order(R, s, p).rjust(13) for p in PAIRS))
    A = ['letter length', 'first sound', 'last sound', 'gap before', 'gap after']
    for lab, N in (('all timing of letter', A), ('length + gaps only', ['letter length', 'gap before', 'gap after'])): print(f'{lab:22}' + ''.join(order(R, learned(R, p, N), p).rjust(13) for p in PAIRS))
    print('mean seconds, first sound / letter:', '  '.join(f"{c.upper()} {np.mean([r['x']['first sound'] for r in R if r['letter'] == c]):.3f}/{np.mean([r['x']['letter length'] for r in R if r['letter'] == c]):.3f}" for c in 'bpdtqusx'))
