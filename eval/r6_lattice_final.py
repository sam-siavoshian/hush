"""One look at split B with everything frozen on A and C:
  1. re-ranking: today's first 10 sentences, both decoders' weight raised by EXTRA each (the only change that survived)
  2. reading the rest again after a fix: eval/r6_lattice_fix.py --split B (run separately; margin 0, beam 20)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.argv = sys.argv[:1]
import numpy as np
from eval.r6_lattice_judge import load, boot_diff
EXTRA = 0.3155   # weight 0.6 of eval/r6_lattice_small.py on A and C, in plain units: 0.45 -> 0.7655 per decoder
for s in ('A', 'C', 'AC', 'B'):
    C = load(s, 10); n = np.array([c['n'] for c in C], float); base = np.array([c['err'][0] for c in C]); e = []
    for c in C:
        f = lambda k: np.array([v.sum() for v in c['W'][k]]); d = f('d1') + f('d2')
        e.append(c['err'][int(np.argmax((.45 + EXTRA) * d + .3 * f('lm') + .05 * (c['F']['c1'] + c['F']['c2'])))])
    e = np.array(e); d = boot_diff(e, base, n)
    print(f'{s}: today {100 * base.sum() / n.sum():.2f}  re-ranked {100 * e.sum() / n.sum():.2f}  {100 * (e - base).sum() / n.sum():+.2f} [{d[0]:+.2f}, {d[1]:+.2f}]  better/worse {int((e < base).sum())}/{int((e > base).sum())}' + ('   (weight chosen here: optimistic)' if s != 'B' else '   (one look)'))
