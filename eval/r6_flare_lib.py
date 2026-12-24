"""Shared helpers for the FLARE study (docs/research/r6_flare.md)."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from hush.roi import interpolate, mouth_crops, resample_to_25fps

DATA = '/home/user/data/flare'
from hush.flare_vote import _ending as _suffix, say, year


def norm(t):
    """One spelling for all systems and references: upper case, no punctuation, digits as words. FLARE writes digits
    ('50 of us'), Hush's models write words; both must be scored alike."""
    t = t.lower().replace('\u2019', "'").replace(',', '').replace('%', ' percent ')
    t = re.sub(r'(\d+)(st|nd|rd|th|s)\b', lambda m: _suffix(int(m[1]), m[2]), t)
    t = re.sub(r'\d+', lambda m: ' ' + (year(int(m[0])) if len(m[0]) == 4 else say(int(m[0])) if len(m[0]) < 13 else m[0]) + ' ', t)
    t = re.sub(r"[^a-z0-9' ]+", ' ', t).upper()
    t = re.sub(r"\bTO (MORROW|DAY|NIGHT)\b", r'TO\1', t)
    return ' '.join(t.split())


def errors(ref, hyp):
    from eval.openbench import SAME                  # GONNA = GOING TO, OK = OKAY ...: on both sides
    r, h = (' '.join(SAME.get(w, w) for w in t.split()).split() for t in (ref, hyp))
    d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, b in enumerate(h, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a != b))
    return d[-1]


def boot(ea, eb, n, groups=None, B=10000, seed=0):
    """Paired bootstrap of WER(b) - WER(a) in points: (change, low, high). groups: resample speakers instead."""
    ea, eb, n = (np.asarray(x, float) for x in (ea, eb, n)); rng = np.random.default_rng(seed)
    if groups is not None:
        u, inv = np.unique(groups, return_inverse=True)
        ea, eb, n = (np.bincount(inv, x) for x in (ea, eb, n))
    i = rng.integers(0, len(n), (B, len(n))); d = 100 * (eb[i].sum(1) - ea[i].sum(1)) / n[i].sum(1)
    return 100 * (eb.sum() - ea.sum()) / n.sum(), *np.percentile(d, [2.5, 97.5])


def track(path, height=None):
    """Video file -> (grey frames at 25 fps, their 68 landmarks or None), as the app does it."""
    from hush.landmarks import FaceLandmarks68
    fl = FaceLandmarks68(video_mode=True); cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); g, l = [], []
    while True:
        ok, f = cap.read()
        if not ok: break
        if height and f.shape[0] != height: f = cv2.resize(f, (round(f.shape[1] * height / f.shape[0]), height), interpolation=cv2.INTER_AREA)
        l.append(fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), len(g) / fps * 1000)[0]); g.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    fl.close()
    sel = resample_to_25fps(np.arange(len(g)) / fps)
    return [g[i] for i in sel], [l[i] for i in sel]


def right(ref, hyp):
    """Per word of ref: did hyp get it right (minimum-edit alignment)?"""
    r, h = ref.split(), hyp.split(); D = np.zeros((len(r) + 1, len(h) + 1), int); D[:, 0] = range(len(r) + 1); D[0] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    ok, i, j = [False] * len(r), len(r), len(h)
    while i and j:
        if D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]): ok[i - 1] = r[i - 1] == h[j - 1]; i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + 1: i -= 1
        else: j -= 1
    return ok
