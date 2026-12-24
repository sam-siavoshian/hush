"""What is special about speaker 1005? At rest and in speech, per speaker (CREMA-D, 12 neutral takes): how much the
tracked lips move, how much of that is slow drift, back-and-forth jitter or the whole head, and what the picture shows."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import bound_lib as L, r6_activity_lib as A
rows = []
for sp in A.SP15:
    q = {k: [] for k in ('rest', 'speech', 'jit', 'head', 'pix', 'pixs', 'open', 'opens', 'width', 'rest_s')}
    for k, _ in L.cremad_clips():
        if k[:4] != sp: continue
        z = np.load(f'{A.OUT}/cremad/{k}.npz'); lm = z['lm'].astype(float); fps = float(z['fps']); a = L.align()[k]; c = np.load(f'{A.OUT}/cremad/{k}.npy').astype(float)
        t = np.arange(len(lm)) / fps; rest = (t > a['off'] + 0.45) | (t < a['on'] - 0.35); sp_ = (t > a['on']) & (t < a['off'])
        l = lm[:, 48:68] - lm[:, 48:68].mean(1, keepdims=True); w = np.linalg.norm(lm[:, 54] - lm[:, 48], axis=1)
        d = np.r_[np.zeros((1, 20, 2)), np.diff(l, axis=0)]; m = np.abs(d).mean((1, 2))
        q['rest'] += list(m[rest]); q['speech'] += list(m[sp_]); q['width'] += list(w)
        # jitter turns back at once: correlation of a step with the next one is near -0.5; real movement goes on: above 0
        for i in np.flatnonzero(rest)[1:-1]:
            if rest[i + 1] and rest[i - 1]: q['jit'].append((np.sum(d[i] * d[i + 1]), 0.5 * (np.sum(d[i] ** 2) + np.sum(d[i + 1] ** 2))))
        q['head'] += list(np.r_[0, np.linalg.norm(np.diff(lm[:, 30], axis=0), axis=1)][rest])
        o = np.linalg.norm(lm[:, 66] - lm[:, 62], axis=1) / w; q['open'] += list(o[rest]); q['opens'] += list(o[sp_])
        t2 = np.arange(len(c)) / 25; r2 = (t2 > a['off'] + 0.45) | (t2 < a['on'] - 0.35); s2 = (t2 > a['on']) & (t2 < a['off'])
        p = np.r_[0, np.abs(np.diff(c[:, 30:66, 20:76], axis=0)).mean((1, 2))]; q['pix'] += list(p[r2]); q['pixs'] += list(p[s2]); q['rest_s'].append(rest.mean() * len(t) / fps)
    j = np.array(q['jit']); f = np.median
    rows.append((sp, f(q['width']), f(q['rest']), np.percentile(q['rest'], 90), f(q['speech']), f(q['speech']) / f(q['rest']), j[:, 0].sum() / j[:, 1].sum(), f(q['head']), f(q['pixs']) / f(q['pix']), f(q['open']), np.std(q['open']), f(q['opens'])))
A.log('\n== speakers at rest and in speech (12 neutral takes each): median lip movement in pixels a frame\n'
      '   speaker  mouth px  rest  rest(90%)  speech  speech/rest  step-to-step correlation at rest  head px  picture change speech/rest  mouth opening rest (sd), speech')
for r in sorted(rows, key=lambda r: r[5]):
    A.log('   %s    %5.1f   %5.2f   %5.2f    %5.2f    %5.1f        %+.2f     %.2f     %.1f      %.3f (%.3f) %.3f' % r)
