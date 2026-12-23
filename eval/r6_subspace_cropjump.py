"""Clips saved earlier hold only the 96x96 crops. Does the largest change between neighbouring crops (crop_jump) tell the ones that
do not show the mouth all the time? On cohort clips (S02 S03 S04 S06) and the webcam clips of eval/openbench (dev).

  python eval/openbench.py fetch --split dev ; python eval/r6_subspace_cropjump.py [--bad DIR] [--sheet flagged.png]
--bad: the 12 faulty crops of S03 as the first cohort list built them (eval/r6_cohort_clips.json before 89f1c65); the list of today holds them repaired."""
import argparse, collections, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import cohort as C, openbench as O
from hush import quality as Q


def crop_jump(crops):
    """0 = no change, 1 = nothing in common: one minus the correlation of two neighbouring crops at 24x24."""
    import cv2
    if len(crops) < 2: return 0.0
    s = np.stack([cv2.resize(c, (24, 24), interpolation=cv2.INTER_AREA) for c in crops]).reshape(len(crops), -1).astype(np.float32)
    s = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-3)
    return float((1 - (s[1:] * s[:-1]).mean(1)).max())


ap = argparse.ArgumentParser(); ap.add_argument('--bad', default='/home/user/data/subspace/bad_crops'); ap.add_argument('--sheet', default=''); a = ap.parse_args()
S = collections.defaultdict(dict); crops = {}
for s in ('S02', 'S03', 'S04', 'S06'):
    for c in C.clips(s):
        n = c['name']; old = f'{a.bad}/crops/{n}.npy'; f = f'{a.bad}/faces/{n}.npz'; first = os.path.exists(old)   # the crops of the first list where they were kept
        lm = np.load(f if first else C.face_path(n))['landmarks']; bad = Q.face_jump([None if np.isnan(l).any() else l for l in lm]) > 2 and s == 'S03'
        crops[n] = np.load(old if first else C.crop_path(n)); S['bad' if bad else 'cohort'][n] = crop_jump(crops[n])
for c in O.meta('dev'):
    f = f'{O.DATA}/clips/{c["id"]}.npy'
    if c['kind'] == 'webcam' and os.path.exists(f): crops[c['id']] = np.load(f); S['webcam'][c['id']] = crop_jump(crops[c['id']])
for k, v in S.items(): x = np.array(list(v.values())); print(f'{k:7}{len(x):4d} clips  50/90/99/100%: {np.percentile(x, [50, 90, 99, 100]).round(2)}  lowest {x.min():.2f}')
for lim in (.4, .45, .5, .55, .6, .7): print(f'limit {lim:.2f}: ' + ', '.join(f'{k} {sum(x > lim for x in v.values())} of {len(v)}' for k, v in S.items()))
flag = [(round(x, 2), k, n) for k in ('cohort', 'webcam') for n, x in S[k].items() if x > .4]; print(*sorted(flag, reverse=True), sep='\n')
if a.sheet:
    from PIL import Image
    R = []
    for _, k, n in sorted([f for f in flag if f[1] == 'webcam'], reverse=True)[:14]:
        c = crops[n]; j = int(np.argmax([crop_jump(c[i:i + 2]) for i in range(len(c) - 1)])); R.append(np.hstack([c[min(max(i, 0), len(c) - 1)] for i in range(j - 6, j + 8)]))
    if R: Image.fromarray(np.vstack(R)).save(a.sheet)
