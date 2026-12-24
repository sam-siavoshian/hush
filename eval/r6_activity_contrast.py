"""Speaker 1005 is not alone: over all CREMA-D speakers, does a dark, low-contrast mouth make the tracked resting lips
move, and does it make speech harder to tell from rest? Rest = ticks with no speech and none within 0.3 s."""
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.stats import spearmanr
from eval import r6_activity_lib as A
from eval.r6_activity_labels import lip_speed
from eval.r6_activity_train import auc
q = collections.defaultdict(lambda: collections.defaultdict(list))
for part in ('train', 'val', 'test'):
    for k in A.keys('cremad', part):
        z = A.load('cremad', k); s = lip_speed(z); w = np.linalg.norm(z['lm'][:, 54] - z['lm'][:, 48], axis=1); n = len(z['y']); g = np.minimum((np.arange(n) / 25 * z['fps']).round().astype(int), len(s) - 1)
        s = np.convolve(np.nan_to_num(s), np.ones(5) / 5, 'same')[g]; d = q[k[:4]]; c = np.asarray(z['crops'][::10, 30:66, 20:76], np.float32)
        d['rest'] += list(s[z['y'] == 0]); d['sp'] += list(s[z['y'] == 1]); d['w'].append(np.nanmedian(w)); d['mean'].append(c.mean()); d['sd'].append(c.std((1, 2)).mean())
R = []
for sp, d in q.items():
    r, s = np.array(d['rest']), np.array(d['sp']); w = np.nanmedian(d['w'])
    R.append((sp, w, np.mean(d['mean']), np.mean(d['sd']), np.median(r) * w, np.median(s) / np.median(r), auc(np.r_[r, s], np.r_[np.zeros(len(r)), np.ones(len(s))]), (r > np.maximum(.005, .4 / w)).mean() * 100))
R = sorted(R, key=lambda r: r[6]); X = np.array([r[1:] for r in R], float)
A.log(f'\n== {len(R)} CREMA-D speakers, all emotions: today\'s movement measure (5-frame mean) at rest against speech, and the picture around the mouth')
A.log('   speaker  mouth px  brightness  contrast(sd)  rest px/frame  speech/rest  AUC speech-rest  % of rest above the stop threshold')
for r in R[:10] + [x for x in R[10:] if x[0] == '1005']: A.log('   %s   %5.1f     %5.0f      %5.1f        %.3f        %.1f        %.3f         %.0f' % r)
A.log('   median   %5.1f     %5.0f      %5.1f        %.3f        %.1f        %.3f         %.0f;  1005 is number %d from the bottom by AUC' % (*np.median(X, 0), 1 + [r[0] for r in R].index('1005')))
for j, name in ((0, 'mouth size'), (1, 'brightness'), (2, 'contrast')):
    A.log(f'   rank correlation over speakers of {name:10s} with resting movement in pixels {spearmanr(X[:, j], X[:, 3])[0]:+.2f} (p {spearmanr(X[:, j], X[:, 3])[1]:.3f}), with AUC {spearmanr(X[:, j], X[:, 5])[0]:+.2f} (p {spearmanr(X[:, j], X[:, 5])[1]:.3f})')
