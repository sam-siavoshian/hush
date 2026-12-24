"""After the readings, not registered: does the lost detail of W01 to W03 look like heavy H.264 or like a soft lens? No lip reading.
move: fine detail that changes in the mouth region between pictures 3 frames apart, against coarse change there (heavy H.264 smears what moves and keeps what stands still);
still: the same fine-to-coarse ratio in the picture itself, whole lower face; print = move / still. Six clips a person.
  python eval/r7_people_film_kind.py"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from eval import cohort as C
from eval.r7_people_film import raw, film, gray, OUT, KEYS
L = json.load(open(f'{OUT}/look.json')); NASA = ('S02', 'S03', 'S04', 'S06', 'S07', 'S08', 'S09', 'S10', 'S12')


def kind(fr, lms):
    ok = ~np.isnan(lms[:, 0, 0]); px = np.median((lms[ok].max(1) - lms[ok].min(1)).max(1)); s = px / 12; i = np.flatnonzero(ok); m = lms[i][:, 48:68].mean(1); r = .2 * px; n = int(2 * r); P = []
    for j, (cx, cy) in zip(i, m): P.append(cv2.warpAffine(gray(fr[j]).astype(np.float32), np.array([[1, 0, r - cx], [0, 1, r - cy]]), (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    P = np.stack(P); ratio = lambda X: (lambda b: (X - b).std() / b.std())(np.stack([cv2.GaussianBlur(x, (0, 0), s / 2) for x in X])); return ratio(P[3:] - P[:-3]), ratio(P - P.mean((1, 2), keepdims=True))


def row(who, change=None):
    v = []
    for c in C.clips(who, 'test')[:25:4]:
        fr, ts, lms = raw(c['name']); fr, lms, ts = fr[:120], lms[:120], ts[:120]
        if change: t, q = change; fr = film(fr, lms, L[who], L[t], KEYS, q['crf'], q['soft'], q['grain']); lms = lms[:len(fr)] * min(1, L[t]['px'] / L[who]['px'])
        v.append(kind(fr, lms))
    a, b = np.median(v, 0); return a, b, a / b


for t in ('W01', 'W02', 'W03'):
    print(t, 'itself  move %.2f still %.2f move/still %.2f' % row(t), flush=True)
    for route, name in (('all', 'settings'), ('soft', 'soft')):
        R = np.array([row(s, (t, json.load(open(f'{OUT}/{name}_{s}.json'))[f'{s}>{t}'][route])) for s in NASA]); print(f'   nine as {t}, {route:4}', 'move %.2f still %.2f move/still %.2f' % tuple(R.mean(0)), 'per person', np.round(R[:, 2], 2), flush=True)
