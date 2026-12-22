"""Held-out results of the augmentation arms from cached decodes: words wrong per speaker and averaged over
speakers, and the change against a baseline tag with a paired bootstrap over test sentences (resampled within each
speaker, 5000 draws), per speaker and pooled.

  python eval/aug_stats.py --tags sp1,sp3 --base self:sup20 --actors M007,W040,M005 [--log]
"""
import argparse
import numpy as np
from aug_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('--tags', required=True); ap.add_argument('--base', required=True)
ap.add_argument('--actors', default=','.join(TUNE)); ap.add_argument('--log', action='store_true'); ap.add_argument('--note', default='')
a = ap.parse_args()
actors0 = a.actors.split(',')


def w(t, names):
    return sum(t[n][0] for n in names) / sum(t[n][1] for n in names)


for tag in a.tags.split(','):
    base = {ac: read_dec(ac, a.base) for ac in actors0}; t = {ac: read_dec(ac, tag) for ac in actors0}
    actors = [ac for ac in actors0 if t[ac] and len(t[ac]) == len(base[ac])]
    if not actors:
        print(f'{tag:>14}: no complete decodes'); continue
    rng = np.random.default_rng(0)
    names = {ac: sorted(base[ac]) for ac in actors}
    ws, wb = [w(t[ac], names[ac]) for ac in actors], [w(base[ac], names[ac]) for ac in actors]
    draws = np.zeros((5000, len(actors)))
    for i in range(5000):
        for j, ac in enumerate(actors):
            pick = rng.choice(names[ac], len(names[ac]))
            draws[i, j] = w(t[ac], pick) - w(base[ac], pick)
    lo, hi = np.percentile(draws.mean(1), [2.5, 97.5])
    per = {ac: [round(ws[j], 4), round(ws[j] - wb[j], 4)] + [round(float(v), 4) for v in np.percentile(draws[:, j], [2.5, 97.5])]
           for j, ac in enumerate(actors)}
    d = [t[ac][n][0] - base[ac][n][0] for ac in actors for n in names[ac]]
    res = dict(step='result', tag=tag, base=a.base, actors=actors, wer=round(float(np.mean(ws)), 4), base_wer=round(float(np.mean(wb)), 4),
               change=round(float(np.mean(ws) - np.mean(wb)), 4), ci=[round(float(lo), 4), round(float(hi), 4)], per_actor=per,
               sent_better=sum(x < 0 for x in d), sent_worse=sum(x > 0 for x in d), note=a.note)
    print(f'{tag:>14}: {np.mean(ws):.1%} vs {np.mean(wb):.1%} ({a.base}): {100 * (np.mean(ws) - np.mean(wb)):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | '
          + ' '.join(f'{ac} {100 * v[0]:.1f} ({100 * v[1]:+.1f} [{100 * v[2]:+.1f}, {100 * v[3]:+.1f}])' for ac, v in per.items())
          + f' | sentences better/worse {res["sent_better"]}/{res["sent_worse"]}')
    if a.log: log_result(**res)
