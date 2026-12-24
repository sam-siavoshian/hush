"""Badly read first takes: what a second take of the same sentence does there. Counts from the readings of r6_retake_eval.py, nothing is read again.
  python eval/r6_retake_bad.py           # numbers only, no sentences
For r6/activity (docs/research/r7_long.md). Looked at AFTER the study, on its data: descriptive, not a planned test.
Fixed before looking: bad = half the words or more wrong; clearly better = at least 25 points fewer words wrong; intervals = 2,000 draws of people.
Take order is random, so every pair counts in both directions where only two readings are compared (first -> second and second -> first).
sets: cremad = CREMA-D; lombard = Lombard Grid with the app's language model (no English sentences: mostly lost); lombardg = the same with its word pattern."""
from r6_retake_lib import *
from r6_retake_stats import load, rows

def ci(R, f, n=2000):
    P = collections.defaultdict(list); [P[r['person']].append(r) for r in R]; k = sorted(P); rng = np.random.default_rng(0); v = []
    for _ in range(n):
        try: v.append(f([r for i in rng.integers(0, len(k), len(k)) for r in P[k[i]]]))
        except ZeroDivisionError: pass
    lo, hi = np.nanpercentile(v, [2.5, 97.5]); return f'{f(R):.1f} ({lo:.1f} to {hi:.1f})'
def rank(x): x = np.asarray(x, float); u, i, c = np.unique(x, return_inverse=True, return_counts=True); return (np.cumsum(c) - (c - 1) / 2)[i]
def rho(R, a, b): x, y = rank([a(r) for r in R]), rank([b(r) for r in R]); return 100 * np.corrcoef(x, y)[0, 1] if len(R) > 2 and x.std() and y.std() else float('nan')
share = lambda c: lambda R: 100 * sum(map(bool, map(c, R))) / len(R)
wer = lambda k: lambda R: 100 * sum(r[k] for r in R) / sum(r['n'] for r in R)

for s in ('cremad', 'lombard', 'lombardg', 'mead'):     # mead: only where r6_retake_mead.py was run (the coordinator's machine)
    R = rows(load(s))
    if not R: print(s, 'no readings'); continue
    D = [dict(r, x=r[a] / r['n'], y=r[b] / r['n'], ex=r[a], ey=r[b]) for r in R for a, b in (('one0', 'one1'), ('one1', 'one0'))]
    B, G = [r for r in D if r['x'] >= .5], [r for r in D if r['x'] < .5]; F = [r for r in R if r['one0'] / r['n'] >= .5]
    print(f'\n== {s}: {len(R)} pairs, {len({r["person"] for r in R})} people; bad readings, both directions: {len(B)} of {len(D)}, {len({r["person"] for r in B})} people')
    if len(B) < 10: print('too few'); continue
    print('1. second take bad, if the first was bad (%):', ci(B, share(lambda r: r['y'] >= .5)), '; if it was not:', ci(G, share(lambda r: r['y'] >= .5)) if G else '-')
    print('   second clearly better, if the first was bad (%):', ci(B, share(lambda r: r['x'] - r['y'] >= .25)), '; clearly worse:', ci(B, share(lambda r: r['y'] - r['x'] >= .25)), '; words wrong first -> second:', f'{wer("ex")(B):.1f} ->', ci(B, wer('ey')))
    # is it the person or the sentence? other sentences of the same person, the same sentence by other people
    by = lambda key: collections.defaultdict(list)
    P, S = collections.defaultdict(list), collections.defaultdict(list)
    for r in R:
        for k in ('one0', 'one1'): P[r['person']].append((r['sentence'], r[k] / r['n'] >= .5)); S[r['sentence']].append((r['person'], r[k] / r['n'] >= .5))
    p = [np.mean(q) for r in B if (q := [z for t, z in P[r['person']] if t != r['sentence']])]; q = [np.mean(q) for r in B if (q := [z for t, z in S[r['sentence']] if t != r['person']])]
    print(f'   for comparison, bad (%): any reading {100 * np.mean([r["x"] >= .5 for r in D]):.1f}; other sentences of the same person {100 * np.mean(p):.1f} (n {len(p)}); the same sentence by other people', f'{100 * np.mean(q):.1f} (n {len(q)})' if q else '-')
    print('   rank correlation of words wrong, take against take (x100):', ci(R, lambda R: rho(R, lambda r: r['one0'] / r['n'], lambda r: r['one1'] / r['n'])))
    print(f'2. first take bad: {len(F)} pairs, {len({r["person"] for r in F})} people; words wrong: first {wer("one0")(F):.1f}, second alone {wer("one1")(F):.1f}, surer of two {wer("best2")(F):.1f}, both together', f'{wer("joint")([r for r in F if "joint" in r]):.1f}' if any('joint' in r for r in F) else 'not run')
    J = [r for r in F if 'joint' in r]
    for a, b in (('joint', 'one0'), ('joint', 'one1'), ('joint', 'best2'), ('best2', 'one0'), ('best2', 'one1'), ('rover2', 'one1'), ('same', 'one0')):
        K = [r for r in F if a in r]
        if len(K) >= 10: print(f'   {a} against {b}: ', ci(K, lambda R: wer(a)(R) - wer(b)(R)), f'n {len(K)}, {len({r["person"] for r in K})} people')
    gain = lambda r: (r['one0'] - r['one1']) / r['n']
    print('3. rank correlation (x100) of the first take\'s confidence with words saved by a second take: all', ci(R, lambda R: rho(R, lambda r: r['c0'], gain)), '; bad first takes only', ci(F, lambda R: rho(R, lambda r: r['c0'], gain)) if len(F) >= 10 else '-')
    c = np.median([r['c0'] for r in F])
    for name, K in (('surer half', [r for r in F if r['c0'] >= c]), ('less sure half', [r for r in F if r['c0'] < c])):
        if len(K) >= 5: print(f'   bad first takes, {name}: {len(K)}; words wrong first {wer("one0")(K):.1f}, change by the second take alone', ci(K, lambda R: wer('one1')(R) - wer('one0')(R)))
