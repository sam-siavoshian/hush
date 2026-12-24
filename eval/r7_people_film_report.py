"""Tables of the filming test; rules in docs/research/r7_film_plan.md, runs in eval/r7_people_film.py. Writes eval/r7_people_film_counts.json (numbers only).
  python eval/r7_people_film_report.py"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import cohort as C
F = os.path.join(os.path.dirname(C.DATA), 'r7', 'film'); NASA = ('S02', 'S03', 'S04', 'S06', 'S07', 'S08', 'S09', 'S10', 'S12'); T = ('W01', 'W02', 'W03'); ROUTES = ('all', 'soft'); KEYS = ('px', 'mouth', 'light', 'contrast', 'fps', 'noise', 'fine')
L = json.load(open(f'{F}/look.json')); D = {}
for f in sorted(os.listdir(F)):
    if f.split('_')[0] != 'look.json' and not f.startswith(('settings', 'soft', 'look')): D[f[:-5].replace('_', ' ')] = json.load(open(f'{F}/{f}'))
a = lambda k: np.array([(o['wrong'], o['n']) for o in D[k].values()], float)
rate = lambda m: 100 * m[:, 0].sum() / m[:, 1].sum()
seen = lambda k: {q: float(np.median([o['look'][q] for o in D[k].values() if o['look']])) for q in KEYS}
rng = np.random.default_rng(0); draw = lambda m: m[rng.integers(0, len(m), len(m))]


def bad_enough(m, t): return dict(mouth=m['mouth'] <= 1.2 * t['mouth'], contrast=m['contrast'] <= 1.2 * t['contrast'], fine=m['fine'] <= 1.2 * t['fine'], light=abs(m['light'] - t['light']) <= 15, noise=m['noise'] >= t['noise'] - .3)
def not_worse(m, t): return dict(contrast=m['contrast'] >= .8 * t['contrast'], fine=m['fine'] >= .8 * t['fine'])


print('## the match: mean over the nine people of the changed clips, against the target'); V = {}
for t in T:
    print(f"{t} itself   ", {k: round(L[t][k], 2) for k in KEYS})
    for r in ROUTES:
        m = {k: np.mean([seen(f'{s} {t} {r}')[k] for s in NASA]) for k in KEYS}; b, w = bad_enough(m, L[t]), not_worse(m, L[t]); V[t, r] = all(b.values()), all(w.values())
        print(f'   {r:5}', {k: round(float(v), 2) for k, v in m.items()}, '| too mild in:', [k for k, v in b.items() if not v] or 'nothing', '| too harsh in:', [k for k, v in w.items() if not v] or 'nothing')
print('\n## words wrong, first 25 test clips, main model alone (clips without a face, counted as all wrong)')
for s in NASA: print(s, f"clean {rate(a(s + ' clean')):5.1f} |", ' | '.join(f"{t} " + ' '.join(f"{r} {rate(a(f'{s} {t} {r}')):5.1f} ({sum(not o['face'] for o in D[f'{s} {t} {r}'].values())})" for r in ROUTES) for t in T))
print('\n## gap: the badly read person minus the nine filmed like that person'); G = {}
for r in ('clean',) + ROUTES:
    key = lambda s, t: f'{s} clean' if r == 'clean' else f'{s} {t} {r}'
    gap = lambda f, who: [rate(f(a(f'{t} clean'))) - np.mean([rate(f(a(key(s, t)))) for s in who]) for t in T]
    g = gap(lambda m: m, NASA); B = np.array([gap(draw, rng.choice(NASA, len(NASA))) for _ in range(2000)]); med = [rate(a(f'{t} clean')) - np.median([rate(a(key(s, t))) for s in NASA]) for t in T]
    capped = [rate(a(f'{t} clean')) - np.mean([min(100, rate(a(key(s, t)))) for s in NASA]) for t in T]
    for i, t in enumerate(T): G[t, r] = g[i]; print(f'{r:5} {t}: {rate(a(f"{t} clean")):5.1f} - {rate(a(f"{t} clean")) - g[i]:5.1f} = {g[i]:+6.1f} ({np.percentile(B[:, i], 2.5):+.1f} to {np.percentile(B[:, i], 97.5):+.1f}); against the median person {med[i]:+.1f}; capped at 100 {capped[i]:+.1f}')
    G['mean', r] = np.mean(g); print(f'{r:5} mean of the three: {np.mean(g):+6.1f} ({np.percentile(B.mean(1), 2.5):+.1f} to {np.percentile(B.mean(1), 97.5):+.1f}); capped {np.mean(capped):+.1f}')
print('\n## verdicts (both routes must agree)')
for t in T + ('mean',):
    ts = T if t == 'mean' else (t,); say = []
    for r in ROUTES:
        g = G[t, r]; mild, harsh = all(V[u, r][0] for u in ts), all(V[u, r][1] for u in ts); say.append('strange mouth' if g > 20 and mild else 'filming' if g < 10 and harsh else 'open' if 10 <= g <= 20 else 'not decided (match)')
    print(t, dict(zip(ROUTES, say)), '->', say[0] if say[0] == say[1] else 'NOT DECIDED')
print('\n## one condition at a time: words wrong over the untouched clips, S03 S04 S07 (0 = the condition changes nothing)')
for t in T:
    for c in ('size', 'light', 'noise', 'frames', 'compression') + ROUTES: r = [rate(a(f'{s} {t} {c}')) - rate(a(f'{s} clean')) if f'{s} {t} {c}' in D else 0. for s in ('S03', 'S04', 'S07')]; print(t, f'{c:12}', ' '.join(f'{x:+6.1f}' for x in r), f'mean {np.mean(r):+6.1f}')
json.dump({k: dict(words=[o['n'] for o in d.values()], wrong=[o['wrong'] for o in d.values()], no_face=sum(not o['face'] for o in d.values()), **({'look': {q: round(v, 2) for q, v in seen(k).items()}} if any(o['look'] for o in d.values()) else {})) for k, d in D.items()}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r7_people_film_counts.json'), 'w'), separators=(',', ':'))
