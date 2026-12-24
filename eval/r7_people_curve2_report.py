"""Tables of the second attack on the curve; see eval/r7_people_curve2.py and docs/research/r7_curve_plan.md."""
import os, json
from collections import defaultdict
import numpy as np, torch
from scipy.optimize import curve_fit
from eval.r7_people_curve2 import O, RULER
W = 6; N = 2 * W + 1; T3 = ('S03', 'S04', 'S07'); WEB = ('W01', 'W02', 'W03', 'W04'); BLUR = ('clean', 'blur20', 'blur14', 'blur10', 'blur7', 'blur5')
KINDS = {'contrast': ('con0.3', 'con0.1', 'con0.04'), 'dropped frames': ('hold3', 'hold5', 'hold8'), 'smaller mouth': ('small0.7', 'small0.5', 'small0.35')}
g = lambda x, a, b: 100 / (1 + np.exp(np.clip(a * (x - b), -50, 50))); CACHE = {}
STD = os.environ.get('STD', 'own')   # own: features standardized per person and condition (the registered x); fixed: with the ruler people's mean and spread for everybody; none: raw features


def fixed(p):
    r = os.path.basename(p).split('_'); r = (r[1] if r[0] == 'ruler' else r[0]).rstrip('f')
    if r not in CACHE: X = np.concatenate([o['f'] for q in RULER for o in torch.load(f'{O}/ruler_{r}_{q}.pt', weights_only=False).values()]).astype('f4'); CACHE[r] = X.mean(0), X.std(0) + 1e-3
    return CACHE[r]


def toks(p):
    if p in CACHE: return CACHE[p]
    d = torch.load(p, weights_only=False); X = np.concatenate([o['f'] for o in d.values()]).astype('f4'); mu, sd = (X.mean(0), X.std(0) + 1e-3) if STD == 'own' else fixed(p) if STD == 'fixed' else (0., 1.); F, M = [], []
    for n, o in d.items():
        x = (o['f'].astype('f4') - mu) / sd; ws = o['words']
        for j, (w, a, b) in enumerate(ws):
            c = round((a + b) / 2)
            if len(w) < 3 or c - W - 2 < 0 or c + W + 2 >= len(x): continue
            F.append(x[c - W - 2:c + W + 3]); M.append((w, n, ws[j - 1][0] if j else '', ws[j + 1][0] if j + 1 < len(ws) else '', b - a, len(w)))
    F = np.array(F); F /= np.linalg.norm(F, axis=-1, keepdims=True); M = [np.array(c) for c in zip(*M)]; r = (F, M, d)
    if 'ruler' in p: CACHE[p] = r
    return r


def cell(name, s, how):
    """Per ruler person: (word, clip, ABX score) of every word; and [words, wrong] per clip. All pairs, nothing drawn."""
    F, M, d = toks(f'{O}/{name}_{s}_{how}.pt'); X = F[:, 2:2 + N].reshape(len(F), -1); rows = []
    for r in RULER:
        if r == s: continue
        A, B, _ = toks(f'{O}/ruler_{name.rstrip("f")}_{r}.pt'); S = np.max([X @ A[:, k:k + N].reshape(len(A), -1).T for k in range(5)], 0)
        for i in range(len(F)):
            w, n, p, q, dur, ln = (c[i] for c in M); a = (B[0] == w) & ((B[2] != p) | (p == '')) & ((B[3] != q) | (q == '')); b = (B[0] != w) & (abs(B[5] - ln) <= 1) & (abs(B[4] - dur) <= 3)
            if a.any() and b.sum() >= 5: rows.append((r, w, n, (S[i, a][:, None] > S[i, b][None]).mean()))
    return rows, {n: (o['n'], o['wrong']) for n, o in d.items()}


def xy(c, weight=None):
    rows, cnt = c; ac = defaultdict(lambda: [0., 0.])
    for r, w, n, v in rows:
        k = 1 if weight is None else weight.get(n, 0); ac[r, w][0] += k * v; ac[r, w][1] += k
    per = defaultdict(list); [per[r].append(a / b) for (r, w), (a, b) in ac.items() if b]
    k = (lambda n: 1) if weight is None else (lambda n: weight.get(n, 0)); return 100 * np.mean([np.mean(v) for v in per.values()]), min(100., 100 * sum(k(n) * e for n, (_, e) in cnt.items()) / sum(k(n) * t for n, (t, _) in cnt.items()))


def fit(P): x, y = np.array(P).T; return curve_fit(g, x, y, p0=[.6, np.interp(50, np.sort(y), x[np.argsort(y)])], maxfev=20000)[0]


def report():
    D = {(n, s, h): cell(n, s, h) for n, s, h in [('main', s, h) for s in T3 for h in BLUR + sum(KINDS.values(), ())] + [('second', s, h) for s in T3 for h in ('clean', 'blur14', 'blur10', 'blur7')]
         + [(n, s, 'clean') for s in WEB for n in ('main', 'second', s, s + 'f')]}
    V = {k: xy(c) for k, c in D.items()}; base = [V['main', s, h] for s in T3 for h in BLUR]; p = fit(base); bx, by = np.array(base).T; lin = np.polyfit(bx, by, 1); mean = by.mean()
    show = lambda k: print(f'{k[0]:7}{k[1]:5}{k[2]:10} x {V[k][0]:5.1f}  wrong {V[k][1]:5.1f}  curve {g(V[k][0], *p):5.1f}  off {V[k][1] - g(V[k][0], *p):+6.1f}')
    dist = lambda ks: tuple(np.mean([abs(V[k][1] - f(V[k][0])) for k in ks]) for f in (lambda x: g(x, *p), lambda x: np.polyval(lin, x), lambda x: mean))
    text = lambda ks: 'mean distance: curve %.1f, straight line %.1f, mean of the points %.1f' % dist(ks) + f'; mean signed {np.mean([V[k][1] - g(V[k][0], *p) for k in ks]):+.1f} ({len(ks)} points)'
    print('## the curve: main model, blur'); [show(('main', s, h)) for s in T3 for h in BLUR]; print('slope %.2f, half at x = %.1f; ' % tuple(p) + text([('main', s, h) for s in T3 for h in BLUR]))
    for kind, hs in KINDS.items():
        print(f'## 1. {kind}'); ks = [('main', s, h) for s in T3 for h in hs]; [show(k) for k in ks]; far = [k for k in ks if max(abs(np.subtract(V[k], V['main', k[1], 'clean']))) > 3]; print(f'counted {len(far)}:', text(far) if far else 'none')
    print('## main model, untouched webcam people'); w = [('main', s, 'clean') for s in WEB]; [show(k) for k in w]; print(text(w))
    print('## 2a. second model'); ks = [k for k in D if k[0] == 'second']; [show(k) for k in ks]; print(text(ks)); print('   webcam people only:', text([k for k in ks if k[1] in WEB])); q = fit([V[k] for k in ks if k[1] in T3]); print('   own curve of the second model: slope %.2f, half at x = %.1f' % tuple(q))
    for tag, what in (('', '2b. trained'), ('f', '2c. only the first stage trained')):
        print(f'## {what}'); [show((s + tag, s, 'clean')) for s in WEB]; pred = [g(V['main', s, 'clean'][0], *p) - g(V[s + tag, s, 'clean'][0], *p) for s in WEB]; real = [V['main', s, 'clean'][1] - V[s + tag, s, 'clean'][1] for s in WEB]
        print('fall predicted', np.round(pred, 1), 'real', np.round(real, 1), 'rise in x', np.round([V[s + tag, s, 'clean'][0] - V['main', s, 'clean'][0] for s in WEB], 1), 'share %.2f' % (sum(pred) / sum(real)))
    rng = np.random.default_rng(0); boot, sh = [], []
    for _ in range(300):
        wt = {}
        for s in T3 + WEB: n = list(D['main', s, 'clean'][1]); wt[s] = dict(zip(*map(list, np.unique(rng.choice(n, len(n)), return_counts=True))))
        try: b = fit([xy(D['main', s, h], wt[s]) for s in T3 for h in BLUR])
        except RuntimeError: continue
        boot.append(b[0] * 25); u = [(xy(D['main', s, 'clean'], wt[s]), xy(D[s, s, 'clean'], wt[s])) for s in WEB]; sh.append(sum(g(a[0], *b) - g(c[0], *b) for a, c in u) / sum(a[1] - c[1] for a, c in u))
    print('## 3. words wrong per +1 point of x at 50%% wrong: -%.1f (-%.1f to -%.1f); per person' % (p[0] * 25, *np.percentile(boot, [97.5, 2.5])), {s: round(-25 * fit([V['main', s, h] for h in BLUR])[0], 1) for s in T3}, 'x at 50%:', {s: round(fit([V['main', s, h] for h in BLUR])[1], 1) for s in T3})
    print('share of the training gain that goes through x: 95%% interval %.2f to %.2f' % tuple(np.percentile(sh, [2.5, 97.5])))
    if STD == 'own': json.dump({'_'.join(k): dict(x=round(V[k][0], 2), clips={n: list(v) for n, v in c[1].items()}) for k, c in D.items()}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r7_people_curve2_counts.json'), 'w'), separators=(',', ':'))
