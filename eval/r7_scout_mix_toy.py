"""Round 7, sceptic: "what would the system say without video?" is estimated from K foreign clips. Does the error favour one system? Invented data, about a minute.

As in r7_scout_bits_toy.py (30 words, outside model knows cue c1). Systems differ in sight (noise) and in language (c1, or c1 and c2). The outside model alone is refitted (weight a) as the baseline, as r6/silent proposed.
  exact:      the system's true belief without video            K: the average of its answers to K foreign videos (other words from other contexts)
  2 weights:  a L + b (own - none)                              3 weights: a L + b own - c none
  python eval/r7_scout_mix_toy.py
"""
import numpy as np
from scipy.optimize import minimize
V, C, D, N = 30, 6, 6, 4000
nl = lambda s: s - np.logaddexp.reduce(s, axis=1, keepdims=True)
def bits(F, w):
    h, i = len(w) // 2, np.arange(len(w)); f = lambda a, G, j: -nl(sum(x * g[j] for x, g in zip(a, G)))[np.arange(len(j)), w[j]].mean() / np.log(2)
    fit = lambda G: f(minimize(f, [1.] + [.5] * (len(G) - 1), args=(G, i[:h]), method='BFGS').x, G, i[h:]); return fit(F[:1]) - fit(F)
def run(noise, seed, Ks):
    r = np.random.default_rng(seed); T = nl(1.5 * r.normal(size=(C, V)))[:, None] + 1.5 * r.normal(size=(C, C, V)); T = nl(T.reshape(-1, V)).reshape(C, C, V)
    c1, c2 = r.integers(C, size=(2, N)); P12 = T[c1, c2]; P1 = np.logaddexp.reduce(T, axis=1)[c1] - np.log(C); w = (P12 + r.gumbel(size=P12.shape)).argmax(1)
    M = r.normal(size=(V, D)); x = M[w] + noise * r.normal(size=(N, D)); E = -((x[:, None] - M[None]) ** 2).sum(2) / 2 / noise ** 2; out = {}
    for name, Q in (('c1', P1), ('c1, c2', P12)):
        own = nl(Q + E); out[name, 'exact'] = bits([P1, own - Q], w), bits([P1, own, Q], w)
        for K in Ks:
            none = np.logaddexp.reduce([nl(Q + E[r.permutation(N)]) for _ in range(K)], axis=0) - np.log(K); out[name, K] = bits([P1, own - none], w), bits([P1, own, none], w)
    return out
if __name__ == '__main__':
    Ks = (4, 16, 64); print('bits a word        ' + ' '.join(f'{k!s:>13}' for k in ('exact',) + Ks) + '     (2 weights / 3 weights)')
    for noise in (.7, 1.5, 3.):
        R = [run(noise, s, Ks) for s in range(5)]
        for n in ('c1', 'c1, c2'): print(f'noise {noise}, {n:7}' + ' '.join('{:7.2f}/{:5.2f}'.format(*np.mean([x[n, k] for x in R], 0)) for k in ('exact',) + Ks))
