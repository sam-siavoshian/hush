"""Do lips turn pale where they were pressed, and does that tell P from B? (docs/research/r7_idea_signal.md, tests 1 and 2; data: eval/r7_signal_prep.py)"""
import collections, glob, os
import numpy as np
OUT = '/home/user/data/r7sig/lomb'; rng = np.random.default_rng(0)


def load(f):
    z = np.load(f); c = os.path.basename(f)[:-4]; col, gap, fps = z['col'], z['gap'], float(z['fps']); ph, at = z['ph'], z['at']
    starts = [i for i, p in enumerate(ph) if not p.startswith('SIL') and p.endswith(('_B', '_S'))]
    if len(starts) != 6: return None
    t = at[starts[3], 0]; g = gap[:, 0]; a, b = max(0, round((t - .1) * fps)), round((t + .25) * fps)
    m = a + int(np.argmin(g[a:b])); top = g[m:m + round(.32 * fps)].max(); r = m + int(np.argmax(g[m:] > g[m] + .5 * (top - g[m])))       # the lips are half open again
    if r - round(.44 * fps) < 0 or r + round(.6 * fps) >= len(g): return None
    x = np.log(np.maximum(col, 1e-4)); rg, bg = x[:, :, 0] - x[:, :, 1], x[:, :, 2] - x[:, :, 1]
    sample = lambda v: np.array([np.interp((r / fps + s) * fps, np.arange(len(v)), v) for s in T])
    tr = np.stack([sample(rg[:, k] - rg[:, 2]) for k in (0, 1)] + [sample(bg[:, k] - bg[:, 2]) for k in (0, 1)] + [sample(rg[:, 2])] + [sample(gap[:, k]) for k in range(3)])
    e = int(np.argmin(np.abs(z['sel'] - r))); ii = np.clip(np.arange(e - 6, e + 11), 0, len(z['enc']) - 1)
    return None if not np.isfinite(tr).all() else dict(name=c, e=e, spk=c.split('_')[0], cond=c.split('_')[1], let=c.split('_')[2][3], tr=tr, enc=z['enc'][ii].astype(np.float32).ravel(), small=g[m])


T = np.arange(-.44, .601, .04)
D = [x for f in sorted(glob.glob(OUT + '/*.npz')) if (x := load(f))]; S = np.array([d['spk'] for d in D]); L = np.array([d['let'] for d in D]); X = np.stack([d['tr'] for d in D]); us = np.unique(S)
print(len(D), 'clips,', len(us), 'people,', dict(collections.Counter(L)))
pre, post = (T > -.41) & (T < -.15), (T > .07) & (T < .41); change = X[:, :, post].mean(2) - X[:, :, pre].mean(2)


def contrast(v, a, b):
    d = np.array([v[(S == s) & np.isin(L, a)].mean() - v[(S == s) & np.isin(L, b)].mean() for s in us if ((S == s) & np.isin(L, a)).any() and ((S == s) & np.isin(L, b)).any()])
    B = d[rng.integers(0, len(d), (5000, len(d)))].mean(1); return '%+.4f (%+.4f to %+.4f), %d people, %d of them below zero' % (d.mean(), *np.percentile(B, [2.5, 97.5]), len(d), (d < 0).sum())


print('gap at its smallest, by letter:', {l: round(float(np.median([d['small'] for d in D if d['let'] == l])), 3) for l in 'bpmdte'})
both = change[:, :2].mean(1)
print('TEST 1 redness of lips against skin, change across the contact: B,P minus D,T,E', contrast(both, ['b', 'p'], ['d', 't', 'e']))
for n, v in (('upper lip', change[:, 0]), ('lower lip', change[:, 1]), ('skin itself', change[:, 4]), ('gap', change[:, 5])): print('   ', n, contrast(v, ['b', 'p'], ['d', 't', 'e']))
print('    M minus D,T,E', contrast(both, ['m'], ['d', 't', 'e'])); print('    P minus B', contrast(both, ['p'], ['b'])); print('    D minus T,E (should be nothing)', contrast(both, ['d'], ['t', 'e']))
q = X[:, :2].mean(1); q = q - q[:, pre].mean(1, keepdims=True)
print('    course, x1000, time in s:'); print('      time', *('%6.2f' % t for t in T[::2]))
for n, a in (('B P', ['b', 'p']), ('D T E', ['d', 't', 'e']), ('M', ['m'])): print('%10s' % n, *('%6.1f' % (1000 * np.mean([q[(S == s) & np.isin(L, a)].mean(0) for s in us if ((S == s) & np.isin(L, a)).any()], 0)[i]) for i in range(0, len(T), 2)))


def ridge(A, y, B, lam):
    m, s = A.mean(0), A.std(0) + 1e-6; A, B = (A - m) / s, (B - m) / s; K = A @ A.T / A.shape[1]
    return B @ (A.T @ np.linalg.solve(K + lam * np.eye(len(K)), y - y.mean())) / A.shape[1]


def auc(p, y): r = np.argsort(np.argsort(p)); n = y.sum(); return (r[y].sum() - n * (n - 1) / 2) / (n * (~y).sum())


def oof(F, y, s, lams=(.01, .1, 1, 10)):
    out = np.zeros(len(y)); fold = {u: i % 10 for i, u in enumerate(np.random.default_rng(1).permutation(np.unique(s)))}; f = np.array([fold[u] for u in s])
    for k in range(10):
        tr = f != k; inner = {l: np.concatenate([ridge(F[tr & (f % 3 != j)], y[tr & (f % 3 != j)], F[tr & (f % 3 == j)], l) for j in range(3)]) for l in lams}
        yy = np.concatenate([y[tr & (f % 3 == j)] for j in range(3)]).astype(bool); l = max(lams, key=lambda l: auc(inner[l], yy)); p = ridge(F[tr], y[tr], F[~tr], l); out[~tr] = (p - 0) / (inner[l].std() + 1e-9)
    return out


for a, b in (('p', 'b'), ('t', 'd'), ('e', 'd')):
    k = np.isin(L, [a, b]); y = (L[k] == a).astype(float); s = S[k]; x = X[k]; E = np.stack([d['enc'] for d, u in zip(D, k) if u]); yb = y > .5
    colour = (x[:, :4] - x[:, :4][:, :, pre].mean(2, keepdims=True))[:, :, 5:].reshape(len(x), -1); lips = x[:, 5:].reshape(len(x), -1)
    P = dict(encoder=oof(E, y, s), colour=oof(colour, y, s), outline=oof(lips, y, s)); P['encoder + colour'] = P['encoder'] + P['colour']; P['encoder + half colour'] = P['encoder'] + .5 * P['colour']
    u = np.unique(s); ids = [np.flatnonzero(s == v) for v in u]; print(f'\n{"TEST 2 " if a == "p" else ""}{a.upper()} from {b.upper()}: {len(y)} clips, order right (0.5 = chance)')
    W = [np.concatenate([ids[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(1000)]
    for n, p in P.items():
        g = [auc(p[w], yb[w]) - auc(P['encoder'][w], yb[w]) for w in W]; v = [auc(p[w], yb[w]) for w in W]
        print('  %-24s%.3f (%.3f to %.3f)   gain %+.3f (%+.3f to %+.3f)' % (n, auc(p, yb), *np.percentile(v, [2.5, 97.5]), auc(p, yb) - auc(P['encoder'], yb), *np.percentile(g, [2.5, 97.5])))
