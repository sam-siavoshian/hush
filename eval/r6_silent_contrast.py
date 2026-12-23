"""Paired contrasts between the arms of r6_silent_modes.py, and the voiced-to-whispered gap itself.
  python eval/r6_silent_contrast.py m20n100 [m5n100 ...] [--all]     (default: phrases only; --all adds the digit and command items)
  python eval/r6_silent_contrast.py --cross m20n100:NW m20long:W     (two arms from different runs, same test clips)
Intervals: 4,000 resamples of speakers, then of items inside each speaker."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, r6_silent_lib as W
PAIRS = [('NW', 'N'), ('NW', 'W'), ('N', 'W'), ('NthenW', 'W'), ('NthenW', 'N'), ('NW', 'NthenW'), ('NWmark', 'NW'), ('NWdtw', 'NW'), ('Wself', 'N'), ('mean', 'base')]


def gap(R, arm, n=4000, seed=0):
    """Whispered minus voiced error rate on the same sentences of the same speakers."""
    k = {(s, i, m): (e[arm], u) for s, i, m, u, e in R}; A = {}
    for s, i, m in k:
        if m == 'whisper' and (s, i, 'normal') in k: A.setdefault(s, []).append((*k[s, i, 'whisper'], *k[s, i, 'normal']))
    A = {s: np.array(v, float) for s, v in A.items()}; S = list(A); rng = np.random.default_rng(seed)
    f = lambda M: 100 * (M[:, 0].sum() / M[:, 1].sum() - M[:, 2].sum() / M[:, 3].sum())
    b = [f(np.concatenate([A[s][rng.integers(0, len(A[s]), len(A[s]))] for s in rng.choice(S, len(S))])) for _ in range(n)]
    return f(np.concatenate(list(A.values()))), *np.percentile(b, [2.5, 97.5]), [f(A[s]) for s in S]


def cross(p, q):
    """Arm p minus arm q, each given as run:arm."""
    (tp, x), (tq, y) = p.split(':'), q.split(':'); L = lambda t: {tuple(r[:3]): r for r in json.load(open(f'/home/user/data/avw_modes_{t}.json')) if r[1] > 103}
    P, Q = L(tp), L(tq)
    for mode in ('whisper', 'normal'):
        rows = [(k[0], k[1], {'x': r[4][x], 'y': Q[k][4][y]}, r[3]) for k, r in P.items() if k[2] == mode]
        d, lo, hi, per = W.boot(rows, 'x', 'y'); print(f'cross {mode:<7} {p} - {q}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  better for {sum(v < 0 for v in per.values())}/{len(per)}')


if __name__ == '__main__':
    if sys.argv[1] == '--cross':
        for i in range(2, len(sys.argv) - 1, 2): cross(sys.argv[i], sys.argv[i + 1])
        sys.exit()
    for t in [x for x in sys.argv[1:] if not x.startswith('--')]:
        R = [r for r in json.load(open(f'/home/user/data/avw_modes_{t}.json')) if '--all' in sys.argv or r[1] > 103]; arms = R[0][4]
        for arm in [x for x in ('base', 'N', 'NW') if x in arms]:
            d, lo, hi, per = gap(R, arm); print(f'{t} gap whispered-voiced, {arm:<5} {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  worse whispered for {sum(x > 0 for x in per)}/{len(per)}, speakers {min(per):+.1f}..{max(per):+.1f}')
        for mode in ('whisper', 'normal'):
            rows = [(s, i, e, u) for s, i, m, u, e in R if m == mode]
            for x, y in PAIRS:
                if x in arms and y in arms:
                    d, lo, hi, per = W.boot(rows, x, y); print(f'{t} {mode:<7} {x:>6} - {y:<6} {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  better for {sum(v < 0 for v in per.values())}/{len(per)}')
