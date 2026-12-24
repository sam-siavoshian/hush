"""Round 7, sceptic: is it the generative goal that resists T2b's planted rule, or only a short view? Invented data, no video. About half a minute.

Two words (4 choices each) are said one after the other; each shows as 8 numbers = its word's pattern + noise. In training, word 1 decides word 2 in a share q of the
cases; at test the two are independent. Four readers of word 2, linear in the same numbers, and the true test prior (uniform) for all:
  generative, short:     p(x2 | w2)                         generative, long:     p(x1, x2 | w1, w2), means linear in BOTH words, ridge
  discriminative, short: p(w2 | x2)                         discriminative, long: p(w1, w2 | x1, x2), planted prior divided out (floor 1e-3) or not
  discriminative, long, prior inside: p(w1, w2 | x) = softmax(f(w1; x) + g(w2; x) + log planted prior), f and g linear in x1 AND x2; at test the prior is left out
Error on word 2 where the rule is broken, in %. python eval/r7_scout_toy.py
"""
import numpy as np
from scipy.optimize import minimize
K, D = 4, 8
def onehot(w): return np.eye(K)[w]
def data(r, M, n, q, noise):
    a = r.integers(K, size=n); b = np.where(r.random(n) < q, a, (a + r.integers(1, K, size=n)) % K) if q else r.integers(K, size=n)
    return a, b, M[0][a] + noise * r.normal(size=(n, D)), M[1][b] + noise * r.normal(size=(n, D))
def ridge(X, Y, l): return np.linalg.solve(X.T @ X + l * np.eye(X.shape[1]), X.T @ Y)
def softmax_fit(X, y, C, l=1.0):
    X = np.c_[X, np.ones(len(X))]; Y = np.eye(C)[y]
    def f(w):
        s = X @ w.reshape(-1, C); s -= s.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True); W = w.reshape(-1, C)
        return -np.log((p * Y).sum(1) + 1e-300).sum() + l * (W ** 2).sum() / 2, (X.T @ (p - Y) + l * W).ravel()
    W = minimize(f, np.zeros(X.shape[1] * C), jac=True, method='L-BFGS-B').x.reshape(-1, C); return lambda Z: np.c_[Z, np.ones(len(Z))] @ W
def prior_inside_fit(X, a, b, L, l=1.0):
    X = np.c_[X, np.ones(len(X))]; d = X.shape[1]; Y = np.zeros((len(X), K, K)); Y[np.arange(len(X)), a, b] = 1
    def f(w):
        F, G = w.reshape(2, d, K); s = (X @ F)[:, :, None] + (X @ G)[:, None] + L; s -= s.max((1, 2), keepdims=True); p = np.exp(s); p /= p.sum((1, 2), keepdims=True); E = p - Y
        return -np.log((p * Y).sum((1, 2)) + 1e-300).sum() + l * (w ** 2).sum() / 2, np.stack([X.T @ E.sum(2) + l * F, X.T @ E.sum(1) + l * G]).ravel()
    w = minimize(f, np.zeros(2 * d * K), jac=True, method='L-BFGS-B').x.reshape(2, d, K); return lambda Z: np.c_[Z, np.ones(len(Z))] @ w[1]
def gauss(R, S): P = np.linalg.inv(S + 1e-3 * np.eye(len(S))); return -0.5 * np.einsum('nkd,de,nke->nk', R, P, R)
def run(seed, q, noise, n=400):
    r = np.random.default_rng(seed); M = r.normal(size=(2, K, D)); a, b, x1, x2 = data(r, M, n, q, noise); A, B, y1, y2 = data(r, M, 4000, 0, noise); t = A != B; e = {}
    err = lambda s: 100 * np.mean(s.argmax(1)[t] != B[t])
    m = ridge(onehot(b), x2, 1); e['gen short'] = err(gauss(y2[:, None] - m[None], np.cov((x2 - m[b]).T)))
    H = np.c_[onehot(a), onehot(b)]; X = np.c_[x1, x2]; W = ridge(H, X, 1); S = np.cov((X - H @ W).T); G = np.array([np.r_[np.eye(K)[i], np.eye(K)[j]] for i in range(K) for j in range(K)])
    pair = lambda s: np.logaddexp.reduce(s.reshape(-1, K, K), axis=1); Y = np.c_[y1, y2]
    e['gen long'] = err(pair(gauss(Y[:, None] - (G @ W)[None], S)))
    e['disc short'] = err(softmax_fit(x2, b, K)(y2)); s = softmax_fit(X, a * K + b, K * K)(Y); s -= np.logaddexp.reduce(s, axis=1, keepdims=True)
    e['disc long'] = err(pair(s)); P = np.where(np.eye(K, dtype=bool), q / K, (1 - q) / K / (K - 1)) if q else np.full((K, K), 1 / K ** 2)
    e['disc long, prior out'] = err(pair(s - np.log(np.maximum(P, 1e-3)).ravel()))
    e['disc long, prior inside'] = err(prior_inside_fit(X, a, b, np.log(np.maximum(P, 1e-3)))(Y)); return e
if __name__ == '__main__':
    N = ['gen short', 'disc short', 'gen long', 'disc long', 'disc long, prior out', 'disc long, prior inside']; print('noise rule  ' + ' | '.join(N))
    for noise in (1.0, 2.0):
        for q in (0, .9, 1.0):
            R = [run(s, q, noise) for s in range(20)]; print(f'{noise:4} {q or "none":>5}  ' + ' | '.join(f'{np.mean([x[k] for x in R]):5.1f}'.center(len(k)) for k in N))
