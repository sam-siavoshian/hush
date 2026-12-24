"""Toy on invented data for docs/research/r7_idea_people.md, idea 2 (seconds, no data needed).
A reader who knows the common word shapes meets a person who is one unknown linear map of them. Read word by word he stays bad; read together without any
label he comes close to a reader who was told the map, if the map is not too far off and the recording is long enough. On real people it did not work."""
import numpy as np


def stranger(n, mix, noise=.6, K=60, d=12, seed=0, steps=25):
    """(alone, together, told): share of right names for n words of a person who is a mix of the common shapes and an own linear map."""
    g = np.random.default_rng(seed); p = 1 / np.arange(1, K + 1); p /= p.sum()
    P = g.normal(size=(K, d)); A = np.eye(d) * np.sqrt(1 - mix ** 2) + mix * g.normal(size=(d, d)) / np.sqrt(d); Q = P @ A.T + mix * g.normal(size=d)
    t = g.choice(K, n, p=p); X = Q[t] + noise * g.normal(size=(n, d))

    def post(M, v):
        L = -((X ** 2).sum(1)[:, None] - 2 * X @ M.T + (M ** 2).sum(1)) / (2 * v) + np.log(p); L = np.exp(L - L.max(1, keepdims=True)); return L / L.sum(1, keepdims=True)
    right = lambda M, v: float((post(M, v).argmax(1) == t).mean()); Z = np.c_[P, np.ones(K)]; B0 = np.r_[np.eye(d), np.zeros((1, d))]; M, v = P, noise ** 2 + mix ** 2
    for _ in range(steps):
        G = post(M, v); N = G.sum(0); M = Z @ np.linalg.solve(Z.T @ (N[:, None] * Z) + np.eye(d + 1), Z.T @ (G.T @ X) + B0)
        v = max(noise ** 2 / 2, float((G * ((X ** 2).sum(1)[:, None] - 2 * X @ M.T + (M ** 2).sum(1))).sum() / (n * d)))
    return right(P, noise ** 2 + mix ** 2), right(M, v), right(Q, noise ** 2)


if __name__ == '__main__':
    print('alone / together without labels / told the map')
    for mix in (.5, .8, .95):
        for n in (15, 50, 150, 500): print(f'   distance {mix} words {n:4}: ' + ' / '.join(f'{x:.2f}' for x in np.mean([stranger(n, mix, seed=s) for s in range(20)], 0)))
