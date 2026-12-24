"""Mouth-activity detector: data, splits, models and training shared by the eval/r6_activity_* scripts."""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

OUT = '/home/user/data/r6act'
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_activity_results.log')
SP15 = '1001 1005 1011 1015 1020 1026 1033 1040 1048 1055 1062 1070 1078 1085 1091'.split()   # as in eval/seg_hf.py
CREMA_VAL = [str(s) for s in range(1003, 1092, 7) if str(s) not in SP15]
# 15 speakers for the final text comparison of version 2 of the detector: drawn once, never in its training or validation
TEXT15 = sorted(np.random.default_rng(20261223).choice([str(s) for s in range(1001, 1092) if str(s) not in SP15 + CREMA_VAL], 15, replace=False).tolist())
# NASA interviews, split by person (some appear in two videos: both go to the same side)
NASA = dict(
    test=['Kimbrough', 'Douglas_H', 'Flight_Eng', 'Jessica_Meir', 'Expedition-63_Live', 'EXP_63_InFlight', 'Christina_Koch', 'Glover', 'MSNBC', 'Kate_Rubins',
          'Frank_Rubio', 'Raja', 'Inflight_with', 'Mogensen', 'Astronaut_Mog'],
    val=['Bresnik', 'Artemis_Interv', 'Wheelock', 'Live_Intervie', 'iss071m262261535', 'Matt_Dom', 'Hoshide', 'Aki_Hosh', 'Lee_Morin'],
    skip=['BARNETT', 'DaleHowell', 'SpaceFoodScientist', 'iss072m263521849', 'Willmo', 'Food', 'Eat', 'Plant', 'PEPPERS', 'EXP_62', 'WFLA', 'Greer', 'Kimbrough_Interview_Reel'])


def log(s):
    print(s, flush=True)
    with open(LOG, 'a') as f:
        f.write(s + '\n')


def nasa_part(key):
    for part in ('skip', 'test', 'val'):
        if any(n in key for n in NASA[part]):
            return part
    return 'train'


def keys(sub, part):
    ks = sorted(os.path.basename(f)[:-8] for f in glob.glob(f'{OUT}/{sub}/*.lab.npz'))
    if sub == 'cremad':
        f = dict(test=lambda s: s in SP15, val=lambda s: s in CREMA_VAL, train=lambda s: s not in SP15 and s not in CREMA_VAL and s not in TEXT15, text=lambda s: s in TEXT15)[part]
        return [k for k in ks if f(k[:4])]
    if sub == 'nasa':
        return [k for k in ks if nasa_part(k) == part and not (SHIFT and part in ('train', 'val') and shift_of(k) is None)]
    return ks if part == 'train' else []


SHIFT = True   # version 2: labels moved by the measured lag between sound and lips; version 1 was trained without this
_LAG = {}


def shift_of(key):
    """Seconds the sound of a NASA recording is late; None: no clear match (under 5 sd, or beyond 1 s), not used."""
    if key not in _LAG:
        f = f'{OUT}/nasa/{key}.lag.json'
        if not os.path.exists(f):
            from eval.r6_activity_labels import lag, SR
            z = np.load(f'{OUT}/nasa/{key}.npz'); x = np.fromfile(f'{OUT}/nasa/{key}.s16', np.int16).astype(np.float32) / 32768; lm = z['lm'].astype(np.float64)
            json.dump(lag(lm, x, float(z['fps'])) if np.isfinite(lm[:, 0, 0]).sum() > 500 else [0, 0, 0], open(f, 'w'))
        _LAG[key] = json.load(open(f))
    d, _, c = _LAG[key]; return d if c >= 5 and abs(d) <= 1 else None


def load(sub, key):
    """-> dict(lm, bs, fps, y, sil, runs, crops (memmap))"""
    z = np.load(f'{OUT}/{sub}/{key}.npz'); l = np.load(f'{OUT}/{sub}/{key}.lab.npz')
    y, sil, runs = l['y'], l['sil'], l['runs']
    if sub == 'nasa' and SHIFT and shift_of(key):
        d = shift_of(key); k = int(round(d * 25)); runs = runs - np.array([[d, d, 0]]) if len(runs) else runs; n = len(y); j = np.arange(n) + k; ok = (j >= 0) & (j < n)
        y, sil = np.where(ok, y[j.clip(0, n - 1)], -1).astype(np.int8), np.where(ok, sil[j.clip(0, n - 1)], 0).astype(np.int8)
    return dict(lm=z['lm'], bs=z['bs'].astype(np.float32), fps=float(z['fps']), y=y, sil=sil, runs=runs,
                crops=np.load(f'{OUT}/{sub}/{key}.npy', mmap_mode='r'), key=key, sub=sub)


def fast_features(lm, bs, ts):
    """hush.activity.tick_features for a whole recording at once (training only; test() checks that they agree)."""
    from hush.activity import BS_NAMES, FPS, N_BS, N_LM, POINTS, SCALE_KEEP
    lm = np.asarray(lm, np.float64); bs = np.nan_to_num(np.asarray(bs, np.float64)); ts = np.asarray(ts, float)
    q = ts[0] + np.arange(int(np.floor((ts[-1] - ts[0] + 1e-9) * FPS)) + 1) / FPS
    j = np.clip(np.searchsorted(ts, q - 1e-9), 1, len(ts) - 1); i = j - 1; a = (q - ts[i]) / np.maximum(ts[j] - ts[i], 1e-9)
    fi, fj = np.isfinite(lm[i, 0, 0]), np.isfinite(lm[j, 0, 0]); both = fi & fj; a = np.where(both, a, (a >= 0.5).astype(float))
    A = a[:, None, None]; x = np.where((A == 0), lm[i], np.where(A == 1, lm[j], lm[i] + A * (lm[j] - lm[i]))); b = bs[i] + a[:, None] * (bs[j] - bs[i])
    ok = np.isfinite(x[:, 0, 0]); n = len(q); x0 = np.nan_to_num(x)
    le, re, nose = x0[:, 36], x0[:, 45], x0[:, 33]; ex = re - le; size = np.hypot(ex[:, 0], ex[:, 1]); up = (le + re) / 2 - nose
    s = np.sqrt(size ** 2 + (up ** 2).sum(1)) + 1e-6; dn = np.r_[0, np.hypot(*(nose[1:] - nose[:-1]).T)]
    S = np.empty(n); cut = np.zeros(n, bool); c = None
    for k in range(n):
        if not ok[k]: S[k] = c or 1.0; cut[k] = True; continue
        if c is None or abs(np.log(s[k] / c)) > 0.3: c = s[k]; cut[k] = True
        c = SCALE_KEEP * c + (1 - SCALE_KEEP) * s[k]; S[k] = c
        if k == 0 or not ok[k - 1] or dn[k] > 0.5 * c: cut[k] = True
    cs, sn = ex[:, 0] / (size + 1e-6), ex[:, 1] / (size + 1e-6); d = x0[:, POINTS] - nose[:, None]
    p = np.stack([d[..., 0] * cs[:, None] + d[..., 1] * sn[:, None], -d[..., 0] * sn[:, None] + d[..., 1] * cs[:, None]], -1) / S[:, None, None]
    p = p.reshape(n, -1); z = ~cut[:, None]; dp = np.r_[np.zeros((1, p.shape[1])), np.diff(p, axis=0)] * z; db = np.r_[np.zeros((1, b.shape[1])), np.diff(b, axis=0)] * z
    w = np.hypot(*(x0[:, 54] - x0[:, 48]).T); inner = np.hypot(*(x0[:, 66] - x0[:, 62]).T); u = nose - (le + re) / 2; turn = (u[:, 0] * cs + u[:, 1] * sn) / S
    head = np.where(cut, 0, dn / S); one = np.ones(n)
    F = np.concatenate([2 * p, 25 * dp, np.stack([np.log(np.maximum(w, 1e-3) / 60), 2 * inner / (w + 1e-6), 2 * turn, 10 * np.minimum(head, 0.3), one, one], 1), 2 * b, 8 * db], 1)
    if not ok.all():
        last = np.maximum.accumulate(np.where(ok, np.arange(n), -1)); m = len(POINTS); bad = ~ok
        F[bad] = np.where(last[bad, None] >= 0, F[np.maximum(last[bad], 0)], 0); F[bad, 2 * m:4 * m] = 0; F[np.ix_(bad, [4 * m + 4, 4 * m + 5])] = 0; F[bad, N_LM + N_BS // 2:] = 0
    return F.astype(np.float32)
