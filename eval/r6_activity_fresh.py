"""The fresh test: people nobody looked at while the detector was made. FOSDEM 2021 speakers (CC BY 2.0 Belgium, webcams
at home, mostly the questions after the talk: they talk and they listen), none of them used by the open benchmark. The
detector was frozen before (r6_activity_results.log). Stretches where the call shows somebody else, or a slide, are blank.

  python eval/r6_activity_fresh.py who    # who is in, how voices were told apart (labels only, no detector)
  python eval/r6_activity_fresh.py test
"""
import os, sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import r6_activity_lib as A, r6_activity_events as E
from eval.r6_activity_labels import lip_speed, lag, SR

LAG, CLEAR = 0.2, 5.0   # sound and lips in step: best match within 0.2 s of zero, 5 sd above other shifts; added 2026-12-23 after a hint
#                         from the open benchmark, before any FOSDEM lag was read and before the detector saw any of these people. On 30 NASA
#                         interviews it finds a 3 s shift to 0.08 s or better in 28 (r6_activity_labels.lag). A half of the recording that is clear (4 sd) and off by
#                         more than 0.3 s puts it out too (drift).
RATIO, SPEECH, QUIET = 1.6, 20, 10   # two voices told apart; seconds of speech and of rest or listening at least


def people():
    out = []
    for k in sorted(os.path.basename(f)[:-8] for f in __import__('glob').glob(f'{A.OUT}/fosdem/*.lab.npz')):
        z = A.load('fosdem', k); v = np.load(f'{A.OUT}/fosdem/{k}.lab.npz'); z['lm'] = z['lm'].copy(); z['lm'][~v['view']] = np.nan; z['ratio'] = float(v['ratio'])
        z['bs27'] = np.full((len(z['lm']), 27), np.nan); x = np.fromfile(f'{A.OUT}/fosdem/{k}.s16', np.int16).astype(np.float32) / 32768
        lm = z['lm'].astype(np.float64); h = len(lm) // 2; q = int(h / z['fps'] * SR); z['lag'] = lag(lm, x, z['fps']); halves = [lag(lm[:h], x[:q], z['fps']), lag(lm[h:], x[q:], z['fps'])]
        z['step'] = abs(z['lag'][0]) <= LAG and z['lag'][2] >= CLEAR and not any(c >= 4 and abs(d) > 0.3 for d, _, c in halves)
        z['near'] = abs(z['lag'][0]) <= 0.3 and z['lag'][2] >= 4 and not any(c >= 4 and abs(d) > 0.3 for d, _, c in halves) and z['ratio'] >= RATIO and (z['y'] == 1).sum() > SPEECH * 25 and (z['y'] == 0).sum() > QUIET * 25
        z['ok'] = z['step'] and z['ratio'] >= RATIO and (z['y'] == 1).sum() > SPEECH * 25 and (z['y'] == 0).sum() > QUIET * 25; out.append(z)
    return out


def who():
    for z in people():
        n = len(z['y']); s = lip_speed(z)[np.minimum((np.arange(n) / 25 * z['fps']).astype(int), len(z['lm']) - 1)]; y, q = z['y'], z['sil']; m = lambda k: float(np.nanmedian(s[k])) if k.sum() > 25 else float('nan')
        A.log(f"   {z['key'][:34]:34s} {'in ' if z['ok'] else 'OUT'} lag {z['lag'][0]:+.2f} s ({z['lag'][2]:4.1f} sd){'' if z['step'] else ' X'}  voices {z['ratio']:4.1f}  speaks {(y == 1).sum() / 25:4.0f} s, silent {((y == 0) & (q == 1)).sum() / 25:3.0f} s, listens {((y == 0) & (q == 2)).sum() / 25:3.0f} s   lip speed {m(y == 1):.4f} / {m((y == 0) & (q == 1)):.4f} / {m((y == 0) & (q == 2)):.4f}")


def test():
    """The verdict is about those who meet all conditions. `near`, written down before the run: also those who miss the
    lag condition narrowly (4 sd, 0.3 s); a second look at more people, not part of the verdict."""
    Z = people(); one([z for z in Z if z['ok']], 'all conditions met: THE VERDICT'); one([z for z in Z if z['near']], 'with the near misses: a second look only')


def one(P, what):
    A.log(f'\n== FRESH TEST, frozen version 2, {what}: {len(P)} FOSDEM speakers never seen before'); E._N['fresh'] = P; R = {}
    for name, make in (('rule (today)', E.maker('rule')), ('version 2', E.maker('v2_s1', on=1.0, off=0.0, stop_after_s=.7, rest=0.))):
        o, R[name] = E.nasa_score('fresh', make); A.log(f'   {name:14s} {E.nasa_fmt(o)}')
    a, b = R.values(); I = np.random.default_rng(0).integers(0, len(P), (5000, len(P))); f = lambda rs, k, i: dict(lost=100, false=60, cut=60, merged=100)[k] * sum(rs[j][k] for j in i) / max(1e-9, sum(rs[j][dict(lost='speech', false='quiet', cut='speech', merged='rests')[k]] for j in i))
    for k in ('lost', 'false', 'cut', 'merged'):
        d = [f(b, k, i) - f(a, k, i) for i in I]; A.log(f"   {'ran on' if k == 'merged' else k:8s} {f(b, k, range(len(P))) - f(a, k, range(len(P))):+6.2f}  95% over people [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]")
    for z, x, w in zip(P, a, b): A.log(f"      {z['key'][:34]:34s} false {x['false']:2d} -> {w['false']:2d}  cut {x['cut']:2d} -> {w['cut']:2d}  ran on {x['merged']} -> {w['merged']} of {x['rests']}  lost {x['lost']:.1f} -> {w['lost']:.1f} of {x['speech']:.0f} s")


if __name__ == '__main__': dict(who=who, test=test)[sys.argv[1]]()
