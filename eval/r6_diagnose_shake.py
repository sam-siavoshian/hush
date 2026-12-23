"""Does the link between a jumping crop and errors survive the obvious other explanations?   (caches and crops; a minute)

1. sentences: errors regressed on shake with length, speaking rate, left-right asymmetry (head angle), sharpness, contrast,
   brightness; then the same inside talks (each speaker compared with themself).
2. inside clips: are the words spoken while the crop jumps wrong more often than the other words of the SAME clip?
3. by-eye labels: a second blind pass over 60 of the 220 clips, other frames, other order.

    python eval/r6_diagnose_shake.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from eval.r6_diagnose_lib import *
from eval.r6_diagnose_crops import EYE, shake
from hush.wordnet import align

T = rows(f'{D}/truth.jsonl'); J = shake(); ids = sorted(T); talk = np.array([meta()[i]['talk'] for i in ids]); h = cv2.createHanningWindow((96, 96), cv2.CV_32F)
e = np.array([edits(T[i]['hyp'].split(), T[i]['ref'].split()) for i in ids], float); n = np.array([len(T[i]['ref'].split()) for i in ids], float); F, loc = {}, {}
for i in ids:
    v = np.load(f'/home/user/data/roi/lrs3/{i}.npy').astype(np.float32); m = v.mean(0); lap = -4 * v[:, 1:-1, 1:-1] + v[:, :-2, 1:-1] + v[:, 2:, 1:-1] + v[:, 1:-1, :-2] + v[:, 1:-1, 2:]
    s = np.abs(np.array([cv2.phaseCorrelate(a, b, h)[0] for a, b in zip(v[:-1], v[1:])])).mean(1) if len(v) > 1 else np.zeros(1); loc[i] = np.append(s, s[-1])
    F[i] = dict(shake=J[i], words=len(T[i]['ref'].split()), rate=sum(len(phones(w)[0]) for w in T[i]['ref'].split()) / (len(v) / 25), asymmetry=1 - np.corrcoef(m.ravel(), m[:, ::-1].ravel())[0, 1],
                sharpness=np.log(lap.var() / v.var() + 1e-6), contrast=v.std(), brightness=v.mean())
names_ = list(F[ids[0]]); X = np.array([[F[i][k] for k in names_] for i in ids]); Z = np.argsort(np.argsort(X, 0), 0) / len(ids); y = e / n
top = (Z[:, 0] >= .8).astype(float); C = Z[:, 1:]; C = np.concatenate([C, (C - .5) ** 2], 1)


def fit(x, cov, y, w, groups=None):
    A = np.column_stack([x] + ([cov] if cov is not None else []) + [np.ones(len(x))]); y = y.copy(); A = A.copy()
    if groups is not None:                                        # inside groups: subtract the weighted group mean
        for g in np.unique(groups): q = groups == g; A[q] -= np.average(A[q], 0, w[q]); y[q] -= np.average(y[q], 0, w[q])
        A = A[:, :-1]
    s = np.sqrt(w); return 100 * np.linalg.lstsq(A * s[:, None], y * s, rcond=None)[0][0]


def ci(f):
    u = np.unique(talk); ix = {t: np.flatnonzero(talk == t) for t in u}; rng = np.random.default_rng(0); b = []
    for _ in range(1000):
        p = [ix[t] for t in rng.choice(u, len(u))]; q = np.concatenate(p); g = np.repeat(np.arange(len(p)), [len(a) for a in p]); b.append(f(q, g))
    return np.percentile(b, [2.5, 97.5])


print('rank correlation of shake with: ' + ', '.join(f'{k} {np.corrcoef(Z[:, 0], Z[:, j])[0, 1]:+.2f}' for j, k in enumerate(names_) if j))
for name, x in (('shakiest fifth against the rest', top), ('from lowest to highest rank', Z[:, 0])):
    print(name + ' (WER points, 95% over talks)')
    for lab, f in (('alone', lambda q, g: fit(x[q], None, y[q], n[q])), ('with length, rate, asymmetry, sharpness, contrast, brightness', lambda q, g: fit(x[q], C[q], y[q], n[q])),
                   ('the same, inside talks', lambda q, g: fit(x[q], C[q], y[q], n[q], g))):
        lo, hi = ci(f); print(f'  {lab:64s} {f(np.arange(len(ids)), np.unique(talk, return_inverse=True)[1]):+6.1f} ({lo:+.1f} to {hi:+.1f})')

print('\nINSIDE CLIPS: words of the truth, by whether the crop jumps while they are spoken (CTC alignment, word widened by 2 frames)')
R = []
for k, i in enumerate(ids):
    ref, hyp = T[i]['ref'].split(), T[i]['hyp'].split(); ok = np.zeros(len(ref), bool)
    for a, b in align(ref, hyp):
        if a is not None and b is not None and ref[a] == hyp[b]: ok[a] = True
    w = -1; sp = {}
    for pc, (a, b) in zip(T[i]['T']['pieces'], T[i]['T']['span']): w += pc.startswith('▁') or w < 0; sp.setdefault(w, []).extend([a, b])
    for w, s in sp.items():
        if w < len(ref): z = loc[i][max(0, min(s) - 2):max(s) + 3]; R.append((k, not ok[w], z.max() if len(z) else 0, z.mean() if len(z) else 0, w == 0 or w == len(ref) - 1, len(ref[w])))
R = np.array(R, float)
for th in (3, 5, 10):
    j = (R[:, 2] > th).astype(float); print(f'  jump over {th:2d} px near the word: {int(j.sum())} words, {100 * R[j == 1, 1].mean():.1f}% wrong; other words {100 * R[j == 0, 1].mean():.1f}%', end='; ')
    mixed = [k for k in np.unique(R[:, 0]) if 0 < j[R[:, 0] == k].mean() < 1]; q = np.isin(R[:, 0], mixed); r = R[q]; jj = j[q]
    f = lambda idx, g: fit(jj[idx], np.column_stack([r[idx, 4], r[idx, 5]]), r[idx, 1], np.ones(len(idx)), g); est = f(np.arange(len(r)), r[:, 0]); by = {k: np.flatnonzero(r[:, 0] == k) for k in mixed}; rng = np.random.default_rng(0); b = []
    for _ in range(500): p = [by[k] for k in rng.choice(mixed, len(mixed))]; b.append(f(np.concatenate(p), np.repeat(np.arange(len(p)), [len(a) for a in p])))
    print(f'same clip, {len(mixed)} clips with both kinds, word length and edge held fixed: {est:+.1f} points ({np.percentile(b, 2.5):+.1f} to {np.percentile(b, 97.5):+.1f})')

SECOND = f'{D}/eye2.json'
if os.path.exists(SECOND):
    S = {int(k): v for k, v in json.load(open(SECOND)).items()}; a = np.array([EYE[i] for i in S]); b = np.array(list(S.values())); po = (a == b).mean(); pe = sum((a == c).mean() * (b == c).mean() for c in 'MSLF')
    print(f'\nBY EYE, second pass over {len(S)} clips: same label {100 * po:.0f}%, kappa {(po - pe) / (1 - pe):.2f}; "mouth out" against anything else: {100 * ((a == "M") == (b == "M")).mean():.0f}%; fine against not fine: {100 * ((a == "F") == (b == "F")).mean():.0f}%')
    pos = {i: k for k, i in enumerate(ids)}; both = [i for i in S if EYE[i] == 'M' and S[i] == 'M']; q = [pos[i] for i in both]; print(f'  labelled "mouth out" both times: {len(q)} clips, WER {100 * e[q].sum() / n[q].sum():.0f}%')
