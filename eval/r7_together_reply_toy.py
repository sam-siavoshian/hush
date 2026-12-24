"""Invented data: how much does the *change* between a misread take and its repeat add, if people move away from the word they were shown?
25 words as points in 8 dimensions; a person's offset, unknown to the reader; 'known' earlier words of this person pin it down. Replies follow Soltau's count (2005, table 5.8): 51% right way, 34% no change, 15% wrong way."""
import numpy as np
K, d, tau, sig, step = 25, 8, 1.5, 1.0, 1.0; rng = np.random.default_rng(0)


def lse(a, ax=-1): m = a.max(ax, keepdims=True); return (m + np.log(np.exp(a - m).sum(ax, keepdims=True))).squeeze(ax)


def run(known, honest, n=20000):
    M = rng.normal(size=(K, d)) * 1.2; w = rng.integers(0, K, n); b = rng.normal(size=(n, d)) * tau; v = 1 / (1 / tau**2 + known / sig**2)         # what is still unknown of the offset after `known` words
    r = rng.normal(size=(n, d)) * v**.5; x1 = M[w] + r + rng.normal(size=(n, d)) * sig; D = lambda x, m: -((x[:, None] - m) ** 2).sum(-1)
    shown = D(x1, M).argmax(1); k = shown != w; w, r, x1, shown = w[k], r[k], x1[k], shown[k]; n = len(w)
    u = M[None] - M[shown][:, None]; u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-9); a = rng.choice([step, 0, -step], n, p=(.51, .34, .15) if honest else (0, 1, 0))
    x2 = M[w] + a[:, None] * u[np.arange(n), w] + r + rng.normal(size=(n, d)) * sig
    # exact: the two takes' mean and difference are independent given the word; the offset is in the mean only
    def score(shift): m, q = (x1 + x2)[:, None] / 2 - M - shift / 2, (x2 - x1)[:, None] - shift; return -(m**2).sum(-1) / (2 * (v + sig**2 / 2)) - (q**2).sum(-1) / (4 * sig**2)
    ban = np.where(np.arange(K)[None] == shown[:, None], -np.inf, 0)          # the shown word was wrong: every reader knows that
    plain = (score(0 * u) + ban).argmax(1); aware = (lse(np.stack([score(s * u) + np.log(p) for s, p in ((step, .51), (0, .34), (-step, .15))], -1)) + ban).argmax(1)
    only = (lse(np.stack([-(((x2 - x1)[:, None] - s * u) ** 2).sum(-1) / (4 * sig**2) + np.log(p) for s, p in ((step, .51), (0, .34), (-step, .15))], -1)) + ban).argmax(1)
    return [100 * np.mean(q == w) for q in (plain, aware, only)]


if __name__ == '__main__':
    print('right after a misreading and its repeat, %: both takes without the reply | with it | the change alone (chance 4.2)')
    for known in (0, 1, 3, 10, 100): print(f'{known:4d} known words of this person:', ' | '.join('%.1f' % np.mean(x) for x in zip(*[run(known, True, 20000) for _ in range(12)])))
