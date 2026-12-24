"""What interval would one SoniSpeech person give for P/B and T/D in running speech? Words per 1,000 taken from 924 open talk clips (docs/research/r7_silent_voicing.md).
Each word type keeps its own leftover after the foreign videos are subtracted (spread u, in units of the spread between recordings); interval by drawing word types anew."""
import collections, sys
import numpy as np
rng = np.random.default_rng(0)
def draw(rate, share, words):                       # tokens per type: the measured rate, spread over types with the measured commonest shares
    n = rng.poisson(rate * words / 1000); return rng.multinomial(n, share)
def shares(top, types):                             # commonest types' shares as measured, the rest equal
    r = max(0, 1 - sum(top)); k = types - len(top); return np.array(list(top) + [r / k] * k)
SETS = {'partner word also said in talks, first sound': dict(P=(.3, shares([.75], 2)), B=(2.2, shares([.93, .035], 3)), T=(31.1, shares([.93, .06], 4)), D=(4.4, shares([.95, .03], 3))),
        'any dictionary partner, first sound': dict(P=(4.4, shares([.17, .07, .07, .05], 30)), B=(26.2, shares([.31, .26, .08, .06], 35)), T=(40.7, shares([.71, .055, .046, .033], 31)), D=(8.5, shares([.49, .09, .09, .08], 22)))}
def pair(a, b, words, u, d=.82):
    out = []
    for (r, s), m in ((a, d), (b, 0.)):
        n = draw(r, s, words); t = rng.normal(0, u, len(n)); out.append([m + t[i] + rng.normal(0, 1, k) for i, k in enumerate(n) if k])
    return out
def auc(x, y): x, y = np.concatenate(x), np.sort(np.concatenate(y)); return np.searchsorted(y, x).mean() / len(y)
for name, S in SETS.items():
    for words in (1000, 2000, 4000, 8000):
        for u in (0, .5, 1):
            v = {p: [] for p in ('PB', 'TD')}
            for _ in range(1500):
                for p in v:
                    x, y = pair(S[p[0]], S[p[1]], words, u)
                    if x and y: v[p].append(auc(x, y))
            m = [1.96 * 100 * np.std(v[p]) if len(v[p]) > 1200 else float('nan') for p in v]
            print(f'{name:46s}{words:6d} mouthed words, leftover {u}:  P/B +-{m[0]:.0f}  T/D +-{m[1]:.0f}  mean of both +-{np.hypot(*m) / 2:.0f}')
