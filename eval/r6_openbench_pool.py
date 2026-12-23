"""Pooled test of the language-model weight, 0.15 against 0.3, as fixed in docs/research/r6_openbench_pool_plan.md.

  python eval/r6_openbench_pool.py        # needs the runs of r6_openbench_fixed.py lm
"""
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, read_run

MEAD = {k: (380, 0, 3.8 * d) for k, d in dict(M005=0, M007=-2, M009=-5, W036=-1, W038=0, W040=-1).items()}   # words, errors at 0.3 (only the change is known: 0), errors at 0.15
SPEED = dict(spk057=(66, 49, 47), spk047=(114, 16, 14), spk048=(53, 8, 8), spk049=(7, 1, 1), spk016=(25, 6, 4), spk017=(25, 8, 10), spk033=(51, 27, 23), spk028=(48, 7, 4))


def change(x): x = np.asarray(x, float); return 100 * (x[:, 2] - x[:, 1]).sum() / x[:, 0].sum()


def main():
    a, b = (read_run(f'{DATA}/runs/report_{k}_32bit.jsonl') for k in ('lm030', 'lm015')); e = {r['id']: r['err'] for r in b}; R = collections.defaultdict(lambda: [0, 0, 0])
    assert len(a) == len(b) and len(a) >= 185, (len(a), len(b))
    for r in a: s = R[r['speaker']]; s[0] += r['words']; s[1] += r['err']; s[2] += e[r['id']]
    S = dict(MEAD=list(MEAD.values()), speed38=list(SPEED.values()), report=list(R.values())); g = np.random.default_rng(0); B = {}
    for k, v in S.items():
        v = np.array(v, float); B[k] = np.array([change(v[g.integers(0, len(v), len(v))]) for _ in range(10000)]); print(f'{k:8s} {len(v):3d} speakers {int(v[:, 0].sum()):5d} words  {change(v):+.2f} ({np.percentile(B[k], 2.5):+.2f} to {np.percentile(B[k], 97.5):+.2f})')
    p = np.mean([B[k] for k in S], 0); m = np.mean([change(v) for v in S.values()]); lo, hi = np.percentile(p, [2.5, 97.5])
    print(f'pooled   mean of the three  {m:+.2f} ({lo:+.2f} to {hi:+.2f})\nrule: report down: {change(S["report"]) < 0}; pooled interval below zero: {hi < 0} -> change the default: {change(S["report"]) < 0 and hi < 0}')


if __name__ == '__main__': main()
