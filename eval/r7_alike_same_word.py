"""The first word of Lombard Grid's sentences tells something about the letter (r6/activity: LAY goes with T, SET with D). Does the result of r7_alike.py hold for pairs with the SAME first word? No new reading; r7_alike_scores.json."""
import json, os, sys; import numpy as np
S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r7_alike_scores.json'))); g = np.random.default_rng(0)


def table(pair, k, places=(0,)):
    """[(person, first word (or the words at `places`), is the second letter, score)]"""
    return [(i.split('_')[0], ''.join(i.split('_')[-1][n] for n in places), i.split('_')[-1][3] == pair[1], v[k][pair][0] - np.mean(v[k][pair][1:])) for i, v in S.items() if i.split('_')[-1][3] in pair]


def rate(rows, own_person):
    """share of pairs of the same first word ordered right; own_person: only pairs within one person, else across people; the interval draws people (a pair needs both)"""
    P = sorted({r[0] for r in rows}); n = {p: j for j, p in enumerate(P)}; A = [r for r in rows if r[2]]; B = [r for r in rows if not r[2]]
    q = np.array([(n[a[0]], n[b[0]], (a[3] > b[3]) + .5 * (a[3] == b[3])) for a in A for b in B if a[1] == b[1] and (a[0] == b[0] or not own_person)])
    i, j, h = q[:, 0].astype(int), q[:, 1].astype(int), q[:, 2]; m = []
    for _ in range(4000):
        w = np.bincount(g.integers(len(P), size=len(P)), minlength=len(P)); u = np.where(i == j, w[i], w[i] * w[j]); m.append((u * h).sum() / u.sum())
    return f'{100 * h.mean():5.1f}% ({100 * np.quantile(m, .025):.1f} to {100 * np.quantile(m, .975):.1f}) {len(h)} pairs'


NEXT = dict(before=(2,), after=(4,), both=(2, 4), sentence=(0, 2))      # word before the letter, digit after it, both, first word and word before
if sys.argv[1:] == ['next']:       # the words that touch the letter (r6/scout)
    for pair in ('bp', 'dt'):
        for n, at in NEXT.items():
            for k in ('flare', 'decoder', 'decoder2'): r = table(pair, k, at); print(f'{pair.upper()} same {n:9s}{k:9s} same person {rate(r, True)}   any two people {rate(r, False)}')
    sys.exit()
for pair in ('bp', 'dt'):
    c = {w: [sum(r[1] == w and r[2] == b for r in table(pair, 'flare')) for b in (False, True)] for w in 'blps'}; print(pair.upper(), 'recordings by first word:', c)
    for k in ('flare', 'decoder', 'decoder2'): print(f'  {k:9s} same person {rate(table(pair, k), True)}   any two people {rate(table(pair, k), False)}')
