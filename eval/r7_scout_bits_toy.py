"""Round 7, sceptic: does "bits seen beyond an outside language model" reward a better built-in language model? Invented data with a known answer, about 80 seconds.

30 words; what comes next depends on two hidden cues c1, c2. The outside language model knows c1 only. The video shows a noisy pattern of the word (same for all systems of a row).
Systems: built-in language model knows c1, or c1 and c2; honest, or over-trusting it (language ^1.8, sight ^0.6).
Measures, all: log2 p(word) of a mix with the outside model minus that of the outside model alone; weights a, b fitted on one half, read on the other.
  A posterior: outside^a x system(word | video, before)^b          A - foreign: A minus the same mix fitted and read with foreign videos
  B evidence:  outside^a x [system(with video) / system(without)]^b    (without = the system's own belief with no video; exact here, only estimated in a real system)
Truth: E log2 p(word | video, c1) / p(word | c1).   python eval/r7_scout_bits_toy.py
"""
import numpy as np
from scipy.optimize import minimize
V, C, D, N = 30, 6, 6, 8000
nl = lambda s: s - np.logaddexp.reduce(s, axis=1, keepdims=True)
def fit_read(L, S, w):
    h = len(w) // 2; f = lambda ab, i: -nl(ab[0] * L[i] + ab[1] * S[i])[np.arange(len(i)), w[i]].mean() / np.log(2)
    tr, te = np.arange(h), np.arange(h, len(w)); ab = minimize(f, [1., .5], args=(tr,), method='Nelder-Mead').x; return f(np.array([1., 0.]), te) - f(ab, te)
def run(noise, seed):
    r = np.random.default_rng(seed); T = nl(1.5 * r.normal(size=(C, V)))[:, None] + 1.5 * r.normal(size=(C, C, V)); T = nl(T.reshape(-1, V)).reshape(C, C, V)
    c1, c2 = r.integers(C, size=(2, N)); P12 = T[c1, c2]; P1 = np.logaddexp.reduce(T, axis=1)[c1] - np.log(C)
    w = (P12 + r.gumbel(size=P12.shape)).argmax(1); M = r.normal(size=(V, D)); x = M[w] + noise * r.normal(size=(N, D))
    see = lambda x: -((x[:, None] - M[None]) ** 2).sum(2) / 2 / noise ** 2; E, F = see(x), see(np.roll(x, 1, 0)); i = np.arange(N); half = i >= N // 2
    out = {'truth': ((nl(P1 + E) - P1)[i, w][half]).mean() / np.log(2)}
    for name, Q in (('knows c1', P1), ('knows c1, c2', P12)):
        for trust, (g, s) in (('honest', (1, 1)), ('over-trusting', (1.8, .6))):
            own, foreign, none = nl(g * Q + s * E), nl(g * Q + s * F), nl(g * Q); A = fit_read(P1, own, w)
            out[name, trust] = A, A - fit_read(P1, foreign, w), fit_read(P1, own - none, w), 100 * np.mean(own.argmax(1) != w)
    return out
if __name__ == '__main__':
    for noise in (.7, 1.5, 3.):
        R = [run(noise, s) for s in range(6)]; print(f"noise {noise}: truth {np.mean([x['truth'] for x in R]):.2f} bits a word\n{'':32}A posterior  A - foreign  B evidence  words wrong %")
        for k in R[0]:
            if k != 'truth': print(f'  {k[0]:13}{k[1]:15}' + ''.join(f'{v:12.2f}' for v in np.mean([x[k] for x in R], 0)))
