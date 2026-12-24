"""The frozen detector against today's rule on people it never saw: 12 NASA interviews and the 15 CREMA-D speakers of
eval/seg_hf.py. Settings were chosen on validation speakers (eval/r6_activity_events.py).  python eval/r6_activity_test.py"""
import os, sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import r6_activity_lib as A, r6_activity_events as E, r6_activity_train as T
from eval.seg_hf import fmt
TAG = sys.argv[1] if len(sys.argv) > 1 else 'v2_s1'
SETS = [('rule, wait 0.8 (today)', 'rule', {}), ('learned, wait 0.7 (chosen)', TAG, dict(on=1., off=0., stop_after_s=.7, rest=0.)), ('learned, wait 0.6', TAG, dict(on=1., off=0., stop_after_s=.6, rest=0.)), ('learned, wait 0.8', TAG, dict(on=1., off=0., stop_after_s=.8, rest=0.))]


def ci(a, b, group, n=5000):
    """difference b - a of a mean over sentences, resampling speakers"""
    a, b, g = map(np.array, (a, b, group)); u = np.unique(g); r = np.random.default_rng(0); d = np.array([(b - a)[g == s].mean() for s in u])
    q = d[r.integers(0, len(u), (n, len(u)))].mean(1) * 100; return f'{(b - a).mean() * 100:+.1f} points [{np.percentile(q, 2.5):+.1f}, {np.percentile(q, 97.5):+.1f}] (over speakers)'


def rate(rs, k):
    den = dict(lost='speech', false='quiet', cut='speech', merged='rests')[k]; f = dict(lost=100, false=60, cut=60, merged=100)[k]
    return lambda ix: f * sum(rs[i][k] for i in ix) / max(1e-9, sum(rs[i][den] for i in ix))


A.log(f'\n== frozen test, detector {TAG} (these people were looked at with version 1 already: a description, not a fresh test)')
base = None
for name, tag, kw in SETS:
    o, rs = E.nasa_score('test', E.maker(tag, **kw)); A.log(f'   {name:28s} interviews: {E.nasa_fmt(o)}')
    if base is None: base = rs; continue
    r = np.random.default_rng(0); I = r.integers(0, len(rs), (4000, len(rs))); out = []
    for k in ('lost', 'false', 'cut', 'merged'):
        d = [rate(rs, k)(i) - rate(base, k)(i) for i in I]; out.append(f'{k} {rate(rs, k)(range(len(rs))) - rate(base, k)(range(len(rs))):+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]')
    A.log(f'   {"":28s}   against today, 95% over interviews: ' + ', '.join(out))
own = {}
for kind in ('paused', 'still', 'natural'):
    for name, tag, kw in SETS:
        o = E.crema(kind, A.SP15, E.maker(tag, **kw)); own[kind, name] = o['own']; g = [s for s in A.SP15 for _ in range(12)]
        A.log(f'   {kind:8s}{name:28s} {fmt(o)}' + ('' if tag == 'rule' else f'  {ci(own[kind, SETS[0][0]], o["own"], g)}'))
A.log('   own takes of 12 per speaker, paused, today -> chosen: ' + ', '.join(f'{s} {sum(own["paused", SETS[0][0]][12 * i:12 * i + 12])}->{sum(own["paused", SETS[1][0]][12 * i:12 * i + 12])}' for i, s in enumerate(A.SP15)))
