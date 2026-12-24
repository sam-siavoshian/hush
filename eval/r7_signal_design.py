"""Does Lombard Grid's own word order give the letter away? The same read-out as r7_signal_blood.py, fed with the other five spoken words instead of the video; and the reader with a foreign person's video.
  python eval/r7_signal_design.py"""
import collections, contextlib, io, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()): import eval.r7_signal_blood as B
rng = np.random.default_rng(0); U = [d['name'].split('_')[2] for d in B.D]
c = collections.defaultdict(set)
for d, u in zip(B.D, U): c[u].add(d['spk'])
print(len(set(U)), 'different sentences in', len(U), 'clips; said by more than one person:', sum(len(v) > 1 for v in c.values()))
for a, b in (('p', 'b'), ('t', 'd'), ('e', 'd')):
    k = np.flatnonzero(np.isin(B.L, [a, b])); y = B.L[k] == a; s = B.S[k]; F = np.array([[u[i] == ch for i, S in ((0, 'blps'), (1, 'bgrw'), (2, 'abiw'), (4, 'z0123456789'), (5, 'anps')) for ch in S] for u in (U[j] for j in k)], float); F = F[:, F.std(0) > 0]
    pairs = np.array([[f[i] * f[j] for i in range(F.shape[1]) for j in range(i)] for f in F]); G = np.hstack([F, pairs[:, pairs.std(0) > 0]])
    e = np.stack([B.D[i]['enc'] for i in k]); pv = B.oof(e, y.astype(float), s); us = np.unique(s); ids = [np.flatnonzero(s == v) for v in us]; Q = [np.concatenate([ids[i] for i in rng.integers(0, len(us), len(us))]) for _ in range(1000)]
    for n, f in (('other words', F), ('other words and pairs of them', G)):
        p = B.oof(f, y.astype(float), s); print('%s from %s, %-30s%.3f (%.3f to %.3f)   video read-out %.3f' % (a.upper(), b.upper(), n, B.auc(p, y), *np.percentile([B.auc(p[w], y[w]) for w in Q], [2.5, 97.5]), B.auc(pv, y)))
    for i, w in ((2, 'preposition'), (1, 'colour'), (4, 'digit'), (0, 'command'), (5, 'adverb')):
        t = collections.Counter((U[j][i], B.L[j]) for j in k); print('   ', w, ' '.join(f'{x}:{t[x, a]}/{t[x, b]}' for x in sorted({q[0] for q in t})))
    if a == 'e': continue
    z = np.load('/home/user/data/r7sig/known.npz'); at = {n: .9 * p + .1 * q for n, p, q in zip(z['n'], z['a'], z['c'])}; m = np.array([at[B.D[i]['name']] for i in k])      # reader: against clips with the same other words nothing but the letter differs
    grp = collections.defaultdict(list)
    for j, i in enumerate(k): grp[U[i][2]].append(j)
    hit = [(m[i] > m[j]) for g in grp.values() for i in g for j in g if y[i] and not y[j]]; print('    reader, only pairs of clips with the same word before the letter: %.3f' % np.mean(hit))
    grp = collections.defaultdict(list)
    for j, i in enumerate(k): grp[U[i][2]].append(j)
    hit = [(pv[i] > pv[j]) for g in grp.values() for i in g for j in g if y[i] and not y[j]]; print('    video read-out, the same pairs: %.3f' % np.mean(hit))
print('\nOnly pairs of clips with the same command word (it gives the letter away); interval over people')
for a, b in (('p', 'b'), ('t', 'd')):
    k = np.flatnonzero(np.isin(B.L, [a, b])); y = B.L[k] == a; s = B.S[k]; cmd = np.array([U[i][0] for i in k]); z = np.load('/home/user/data/r7sig/known.npz'); at = {n: (p, q) for n, p, q in zip(z['n'], z['a'], z['c'])}
    m = np.array([at[B.D[i]['name']] for i in k]); e = np.stack([B.D[i]['enc'] for i in k]); F = np.array([[u[i] == ch for i, S in ((1, 'bgrw'), (2, 'abiw'), (4, 'z0123456789'), (5, 'anps')) for ch in S] for u in (U[j] for j in k)], float); F = F[:, F.std(0) > 0]
    within = lambda A: A - np.stack([A[cmd == q].mean(0) for q in cmd])                 # each command word's mean taken out before fitting; clips weighted so that the letter is balanced within it
    keep = np.zeros(len(k), bool)
    for q in np.unique(cmd):
        i, j = np.flatnonzero((cmd == q) & y), np.flatnonzero((cmd == q) & ~y); n = min(len(i), len(j)); keep[rng.permutation(i)[:n]] = True; keep[rng.permutation(j)[:n]] = True
    pv, pt = np.full(len(k), np.nan), np.full(len(k), np.nan); pv[keep] = B.oof(within(e)[keep], y[keep].astype(float), s[keep]); pt[keep] = B.oof(within(F)[keep], y[keep].astype(float), s[keep])
    def score(p, w, ks):
        h = n = 0
        for q in np.unique(cmd):
            i, j = p[w[(cmd[w] == q) & y[w] & ks[w]]], p[w[(cmd[w] == q) & ~y[w] & ks[w]]]; h += (i[:, None] > j).sum() + .5 * (i[:, None] == j).sum(); n += len(i) * len(j)
        return h / n
    us = np.unique(s); ids = [np.flatnonzero(s == v) for v in us]; Q = [np.concatenate([ids[i] for i in rng.integers(0, len(us), len(us))]) for _ in range(1000)]; al = np.ones(len(k), bool)
    print(f'{a.upper()} from {b.upper()}: {len(k)} clips, {keep.sum()} after balancing')
    for n, p, ks in (('reader (no fitting), all clips', .9 * m[:, 0] + .1 * m[:, 1], al), ('reader, balanced clips', .9 * m[:, 0] + .1 * m[:, 1], keep), ('reader, CTC alone, all clips', m[:, 1], al), ('video read-out, balanced clips', pv, keep), ('other words, balanced clips', pt, keep)):
        print('  %-34s%.3f (%.3f to %.3f)' % (n, score(p, np.arange(len(k)), ks), *np.percentile([score(p, w, ks) for w in Q], [2.5, 97.5])))
