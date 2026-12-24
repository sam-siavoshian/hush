"""docs/research/r7_lost.md: what today's app marks, and the planned rules. No text is printed.
  python eval/r7_lost_table.py DIR          # today and all rules on half A
  python eval/r7_lost_table.py DIR --b R3,R1   # the one look at half B, for the rules chosen on A (default, with FLARE)"""
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import edits, meta, normalize
from eval.r7_long_force import places, right
from eval.r7_long_measure import LONG, refs
from hush import quality, wordnet
OUT = sys.argv[1]; M = {c['id']: c for c in meta('dev')}; REF = refs(); rng = np.random.default_rng(0); half = lambda i: int(hashlib.md5(M[i]['speaker'].encode()).hexdigest(), 16) % 2


def window(v, f, n=5): v = np.asarray(v, float); return float(f([v[k:k + n].mean() for k in range(max(1, len(v) - n + 1))])) if len(v) else float('nan')


def clip(i, who):
    r = json.load(open(f'{OUT}/{i}.json')); H = r[who]
    if not H or not H[0]['text']: return dict(id=i, h=half(i), p=M[i]['speaker'], bad=True, well=False, empty=True, wer=1.)
    ref, hyp = REF[i].split(), normalize(H[0]['text']).split(); P = places(ref, hyp); S = [s for s in wordnet.build([h['text'] for h in H], [h['score'] for h in H]) if s['top']]; p = np.array([s['p'] for s in S]); fl = np.array([wordnet.flagged(s) for s in S]); W = np.array(r[who + '_words']); m = np.load(f'{LONG}/frames_{i}.npz')['m']
    inlong, good = np.zeros(len(hyp), bool), np.ones(len(hyp), bool)
    for (s, e), (x, y) in P:
        good[x:y] = False
        if max(e - s, y - x) >= 5: inlong[x:y] = True
    lp = W[:, :2] / 1. if len(W) else np.zeros((1, 2)); o = m[:, 2][np.isfinite(m[:, 2])]; wer = edits(REF[i], ' '.join(hyp)) / len(ref); same = len(p) == len(hyp)
    warn = dict(lost=np.mean(m[:, 8]) > .4, turned=np.nanmean(m[:, 1] > .22) > .5, dark=np.median(m[:, 5]) < 45, slow=(M[i].get('live_fps') or 25) < 23.5 or 25 * (1 - m[:, 7].mean()) < 21)
    return dict(id=i, h=half(i), p=M[i]['speaker'], empty=False, bad=bool(inlong.any()) or any(e - s >= 5 for (s, e), _ in P), well=wer <= .1, perfect=wer == 0, wer=wer, words=len(ref), conf=quality.confidence(H[0]), doubt=1 - p if len(p) else np.ones(1), flag=fl, inlong=inlong, good=good, same=same,
                R1=-quality.confidence(H[0]), R2=window(1 - p, max), R3=-window(lp.mean(1), min), R4=window(np.abs(lp[:, 0] - lp[:, 1]), max), R5=-float(np.abs(np.diff(o)).mean() * 25) if len(o) > 2 else 0., R6=float(m[:, 7].mean()), warn=warn)


def boot(C, f, n=4000):
    P = sorted({c['p'] for c in C}); by = {p: [c for c in C if c['p'] == p] for p in P}; v = []
    for q in rng.integers(0, len(P), (n, len(P))):
        x = f([c for k in q for c in by[P[k]]]); v.append(x)
    return tuple(100 * a for a in (f(C), *np.nanquantile(np.array(v, float), [.025, .975])))


def share(mark, want): return lambda C: (np.mean([mark(c) for c in C if want(c)]) if any(want(c) for c in C) else np.nan)
bad, well, mid = (lambda c: c['bad']), (lambda c: c['well'] and not c['bad']), (lambda c: not c['bad'] and not c['well'])
fmt = lambda t: '%3.0f%% (%.0f to %.0f)' % t
def row(name, C, mark): print(f'  {name:34s} bad {fmt(boot(C, share(mark, bad)))} | well read {fmt(boot(C, share(mark, well)))} | in between {100 * share(mark, mid)(C):3.0f}%')


def cut(C, key):
    """most bad clips caught at 5% of the well-read ones"""
    b, w = np.array([key(c) for c in C if bad(c)]), np.array([key(c) for c in C if well(c)]); best = (0, np.inf)
    for t in np.unique(np.r_[b, w]):
        if np.mean(w >= t) <= .05: best = max(best, (float(np.mean(b >= t)), float(t))) if np.isfinite(best[1]) or best[0] else (float(np.mean(b >= t)), float(t))
    return best[1]


def either(C, a, b):
    best = (-1, np.inf, np.inf)
    for s in np.unique([a(c) for c in C] + [np.inf]):
        for t in np.unique([b(c) for c in C] + [np.inf]):
            f = lambda c: a(c) >= s or b(c) >= t
            if share(f, well)(C) <= .05: best = max(best, (share(f, bad)(C), s, t))
    return best[1:]


def fit(C, keys):
    D = [c for c in C if bad(c) or well(c)]; X = np.array([[c[k] for k in keys] for c in D]); mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - mu) / sd]; y = np.array([bad(c) for c in D], float); w = np.zeros(Z.shape[1])
    for _ in range(50): p = 1 / (1 + np.exp(-Z @ w)); w += np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + np.diag([1e-6] + [1.] * len(keys)), Z.T @ (y - p) - np.r_[0, np.ones(len(keys))] * w)
    return lambda c: float(np.r_[1, (np.array([c[k] for k in keys]) - mu) / sd] @ w)


def rules(A):
    R = {}
    for k in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6'): t = cut(A, lambda c, k=k: c[k]); R[k] = (lambda c, k=k, t=t: c[k] >= t), f'{t:.3f}'
    top = max(('R1', 'R2', 'R3', 'R4'), key=lambda k: share(R[k][0], bad)(A))
    for n, o in (('R7', 'R5'), ('R8', 'R6')): s, t = either(A, lambda c: c[top], lambda c, o=o: c[o]); R[n] = (lambda c, s=s, t=t, o=o: c[top] >= s or c[o] >= t), f'{top} {s:.3f} or {o} {t:.3f}'
    g = fit(A, ['R1', 'R2', 'R4', 'R5', 'R6']); t = cut(A, g); R['R9'] = (lambda c: g(c) >= t), f'{t:.3f}'; return R


NAME = dict(R1='sentence confidence', R2='five doubtful words in a row', R3='five improbable words in a row', R4='models disagree over five words', R5='little lip movement', R6='repeated pictures', R7='best of R1-R4 or R5', R8='best of R1-R4 or R6', R9='weighted sum')
today = {'today: "Not sure"': lambda c: c['conf'] < quality.LOW_CONF, 'today: + "low confidence"': lambda c: c['conf'] < quality.MID_CONF, 'today: any picture warning': lambda c: any(c['warn'].values())}
for who, name in (('two', 'DEFAULT: both Hush models'), ('three', 'WITH FLARE')):
    C = [clip(i, who) for i in sorted(REF)]; E = [c for c in C if c['empty']]; C = [c for c in C if not c['empty']]; A, B = [c for c in C if c['h'] == 0], [c for c in C if c['h'] == 1]
    print(f'\n{name}: {len(C)} clips, {len(E)} empty; bad {sum(map(bad, C))} (A {sum(map(bad, A))}, B {sum(map(bad, B))}), well read {sum(map(well, C))} (A {sum(map(well, A))}, B {sum(map(well, B))}), of these without any error {sum(c["perfect"] for c in C)}; {100 * sum(c["wer"] * c["words"] for c in C) / sum(c["words"] for c in C):.1f}% wrong')
    if '--b' not in sys.argv:
        print(' ALL CLIPS, today')
        for n, f in today.items(): row(n, C, f)
        q = [c for c in C if c['same']]; cat = lambda k, C: np.concatenate([c[k] for c in C]); L = lambda C: cat('flag', C)[cat('inlong', C)].mean() if cat('inlong', C).any() else np.nan; G = lambda C: cat('flag', C)[cat('good', C)].mean()
        print(f'  words marked doubtful: read words inside long stretches {fmt(boot(q, L, 1000))}; right words {fmt(boot(q, G, 1000))}; ({len(q)} clips with matching words)'); print('  bad clips with at least one doubtful word inside the stretch: %.0f%%; well-read clips with any doubtful word: %.0f%%' % (100 * np.mean([(c['flag'] & c['inlong']).any() for c in q if bad(c)]), 100 * np.mean([c['flag'].any() for c in q if well(c)])))
        print(' HALF A, today and the rules (cut-offs from A, so flattering)')
        for n, f in today.items(): row(n, A, f)
        for k, (f, t) in rules(A).items(): row(f'{k} {NAME[k]}', A, f); print(' ' * 38 + 'cut-off', t)
        for k in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6'): x, y = np.array([c[k] for c in A if bad(c)]), np.array([c[k] for c in A if well(c)]); print(f'    order right, bad above well read, {k}: {np.mean((x[:, None] > y) + .5 * (x[:, None] == y)):.2f}', end='')
        print()
    else:
        k = sys.argv[sys.argv.index('--b') + 1].split(',')[who == 'three']; f, t = rules(A)[k]; T = today['today: "Not sure"']; print(' HALF B, the one look; rule', k, NAME[k], t); row('today: "Not sure"', B, T); row(k, B, f)
        d = boot(B, lambda C: share(f, bad)(C) - share(T, bad)(C)); e = boot(B, lambda C: share(f, well)(C) - share(T, well)(C)); print('  rule minus today: bad %+.0f points (%+.0f to %+.0f), well read %+.0f (%+.0f to %+.0f)' % (*d, *e)); w = lambda g: (sum(c['words'] * g(c) for c in B if well(c)), sum(c['words'] * c['wer'] * g(c) for c in B) / sum(c['words'] * c['wer'] for c in B))
        print('  share of all wrong words of B in marked clips: today %.0f%%, rule %.0f%%' % (100 * w(T)[1], 100 * w(f)[1]))

if '--after' in sys.argv:            # step 3 of the plan (repeated pictures on both halves), and what the chosen rule means in use (description, nothing chosen)
    C = [clip(i, 'two') for i in sorted(REF)]; A, B = [c for c in C if c['h'] == 0], [c for c in C if c['h'] == 1]; R = rules(A); print('\nAFTER THE CHOICE, default reader')
    for n, f in (('repeated pictures, cut-off from A', R['R6'][0]), ("today's stutter / frame rate warning", lambda c: c['warn']['slow'])):
        for h, X in (('A', A), ('B', B)): row(f'{n}, {h}', X, f)
    f = R['R3'][0]; mark = [c for c in C if f(c)]; w = lambda X: 100 * sum(c['wer'] * c['words'] for c in X) / sum(c['words'] for c in X)
    for h, X in (('A', A), ('B', B)):
        m, u = [c for c in X if f(c)], [c for c in X if not f(c)]; t = [c for c in X if today['today: "Not sure"'](c)]; l = [c for c in X if today['today: + "low confidence"'](c)]
        print(f'  half {h}: rule marks {len(m)} of {len(X)} clips ({100 * len(m) / len(X):.0f}%): {w(m):.0f}% of their words wrong, {w(u):.0f}% in the others; today "Not sure" {len(t)} ({100 * len(t) / len(X):.0f}%), {w(t):.0f}% wrong; "low confidence" or worse {len(l)} ({100 * len(l) / len(X):.0f}%), {w(l):.0f}% wrong, {w([c for c in X if c not in l]):.0f}% in the others')
        print(f'          marked clips by true state: long stretch {sum(map(bad, m))}, in between {sum(map(mid, m))} ({w([c for c in m if mid(c)]):.0f}% wrong), well read {sum(map(well, m))}')
    P = sorted({c['p'] for c in C}); n = sum(np.mean([f(c) for c in C if c['p'] == p]) > .5 for p in P); top = sorted(P, key=lambda p: -sum(bad(c) for c in C if c['p'] == p))[:5]; X = [c for c in C if c['p'] not in top]
    print(f'  people with more than half of their clips marked: {n} of {len(P)}; without the five people with most bad clips: bad caught {100 * share(f, bad)(X):.0f}%, well read marked {100 * share(f, well)(X):.0f}%')
    g = today['today: + "low confidence"']
    for h, X in (('A', A), ('B', B)): print(f'  half {h}, rule minus today\'s "low confidence" or worse: bad %+.0f points (%+.0f to %+.0f), well read %+.0f (%+.0f to %+.0f), in between %+.0f (%+.0f to %+.0f)' % sum((boot(X, lambda C, q=q: share(f, q)(C) - share(g, q)(C)) for q in (bad, well, mid)), ()))
