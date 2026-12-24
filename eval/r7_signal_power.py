"""How many people and repeats show whether P/B and D/T can still be told apart in silent mouthing? Simulation; the spread between people is
fitted to Lombard Grid (eval/r7_alike_scores.json from main, or the scores of r7_signal_known.py).   python eval/r7_signal_power.py known.npz"""
import sys
import numpy as np
from statistics import NormalDist
rng = np.random.default_rng(0); z = np.load(sys.argv[1]); n, l, m = z['n'], z['l'], .9 * z['a'] + .1 * z['c']; who = np.array([x.split('_')[0] for x in n]); N = NormalDist()
D = lambda a: 2 ** .5 * N.inv_cdf(a)                       # right order -> distance of the two kinds in spreads
def acc(x, y): return (x[..., :, None] > y[..., None, :]).mean((-1, -2))
P = [[acc(m[(who == w) & (l == a)], m[(who == w) & (l == b)]) for a, b in ('pb', 'td') if ((who == w) & (l == a)).any() and ((who == w) & (l == b)).any()] for w in np.unique(who)]; obs = np.array([np.mean(p) for p in P if p])
print(f'main model, pairs within a person: {100 * obs.mean():.1f}% right order, spread between people {100 * obs.std(ddof=1):.1f} points, {len(obs)} people, about 4 recordings per letter')
def sim(people, rep, a, sd, runs=4000):                    # people's true distances spread by sd; each pair B/P, D/T on its own
    d = D(a) + rng.normal(0, sd, (runs, people, 2)); x = rng.normal(0, 1, (runs, people, 2, rep)) + d[..., None]; y = rng.normal(0, 1, (runs, people, 2, rep)); return acc(x, y).mean(-1)
sds = np.arange(0, 1.61, .1); s = [sim(54, 4, obs.mean(), v, 300).std(1, ddof=1).mean() for v in sds]; sd = float(np.interp(obs.std(ddof=1), s, sds)); print('spread of the true distance between people, fitted:', round(sd, 2), '(sampling alone would give', round(100 * s[0], 1), 'points)')
T = {3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 8: 2.365, 10: 2.262, 12: 2.201, 16: 2.131}
print('\npeople  repeats  minutes each | silent interval +- points | shows it is there if truly 72% / 65% | shows it is under 60% if truly 50% | aloud minus silent +- points')
for k in (4, 6, 8, 10, 12, 16):
    for r in (5, 10, 15, 20):
        def ci(a, sd): x = sim(k, r, a, sd); return x.mean(1), T[k] * x.std(1, ddof=1) / k ** .5
        A, B, C = ci(.72, sd), ci(.65, sd), ci(.5, sd / 2); al, si = sim(k, r, .72, sd), sim(k, r, .6, sd); q = al - si
        print(f'{k:6d}{r:9d}{4 * r * 2 * 5.5 / 60:14.0f} |{100 * np.median(B[1]):12.1f} |{100 * (A[0] - A[1] > .5).mean():14.0f}% / {100 * (B[0] - B[1] > .5).mean():.0f}% |{100 * (C[0] + C[1] < .6).mean():14.0f}% |{100 * np.median(T[k] * q.std(1, ddof=1) / k ** .5):12.1f}')
