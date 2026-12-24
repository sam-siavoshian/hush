"""Mouth-activity detector, step 2: labels from sound. For each video of eval/r6_activity_prep.py, at 25 ticks a second:
  y    1 = the person in view is speaking, 0 = they are not, -1 = unknown, left out of training and scoring
  sil  1 = nobody speaks, 2 = somebody else speaks (the person in view listens), 0 = the person in view speaks

Voice activity: Silero VAD (MIT, shipped with faster-whisper). In the NASA interviews the reporter is heard too, so the
voices are told apart: every stretch of voice is described by its average spectrum (the reporter comes over a phone line
or the control room's loop), the stretches of one video are put into two groups, and the group during which the mouth in
view moves more is the person in view. Groups, not single stretches, are compared with the picture, so a stretch in
which the listener smiles or chews stays "listening". Stretches that sit between the groups are left out.

  python eval/r6_activity_labels.py cremad|nasa|lombard
Output: /home/user/data/r6act/<set>/<key>.lab.npz  y, sil (int8 per tick), runs [(t0, t1, who)]
"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
OUT = '/home/user/data/r6act'; SR = 16000; _VAD = None


def vad(x):
    """Voice probability per 32 ms."""
    global _VAD
    from faster_whisper.vad import get_vad_model
    _VAD = _VAD or get_vad_model()
    n = len(x) // 512 * 512
    if n == 0:
        return np.zeros(0)
    return np.asarray(_VAD(x[None, :n])).reshape(-1)[:n // 512]


def runs_of(p, on=0.5, off=0.35, hop=0.032, join=0.12, least=0.1):
    out, a = [], None
    for i, v in enumerate(p):
        if a is None and v >= on: a = i
        elif a is not None and v < off: out.append([a * hop, i * hop]); a = None
    if a is not None: out.append([a * hop, len(p) * hop])
    m = []
    for r in out:
        if m and r[0] - m[-1][1] < join: m[-1][1] = r[1]
        else: m.append(r)
    return [r for r in m if r[1] - r[0] >= least]


def logmel(x, n=40, win=400, hop=160):
    import torch, torchaudio
    m = torchaudio.functional.melscale_fbanks(257, 60, 7600, n, SR).numpy()
    f = np.lib.stride_tricks.sliding_window_view(x, win)[::hop] * np.hanning(win).astype(np.float32)
    s = np.abs(np.fft.rfft(f, 512)).astype(np.float32) ** 2
    return np.log(s @ m + 1e-8)


def lip_speed(z):
    """Per camera frame: lip movement as a share of the mouth's width (hush.quality.lip_motion, vectorised)."""
    lm = z['lm']; l = lm[:, 48:68] - lm[:, 48:68].mean(1, keepdims=True); w = np.linalg.norm(lm[:, 54] - lm[:, 48], axis=1) + 1e-6
    return np.r_[0, np.abs(np.diff(l, axis=0)).mean((1, 2)) / w[1:]]


def who(x, runs, speed, fps):
    """-> per run: 1 person in view, 2 someone else, -1 unclear; and how far apart the two groups are."""
    if len(runs) < 6:
        return [1] * len(runs), 0.0
    from scipy.cluster.vq import kmeans2
    M = logmel(x); D = []; mo = []; dur = np.array([b - a for a, b in runs])
    for a, b in runs:
        s = M[int(a * 100):max(int(a * 100) + 5, int(b * 100))]
        loud = s[s.mean(1) >= np.median(s.mean(1))]
        v = loud.mean(0); D.append(np.r_[v - v.mean(), 0.5 * v.mean()])
        q = speed[int(a * fps):int(b * fps) + 1]; mo.append(np.nanmean(q) if np.isfinite(q).any() else np.nan)
    D = np.array(D); mo = np.array(mo); D = (D - D.mean(0))
    best = None
    for seed in range(8):
        c, lab = kmeans2(D[dur > 0.6] if (dur > 0.6).sum() > 5 else D, 2, minit='++', seed=seed)
        d = ((D[:, None] - c[None]) ** 2).sum(-1); inert = (d.min(1) * dur).sum()
        if best is None or inert < best[0]: best = (inert, d)
    d = best[1]; lab = d.argmin(1); margin = np.abs(np.sqrt(d[:, 0]) - np.sqrt(d[:, 1])) / (np.sqrt(d).sum(1) + 1e-9)
    ok = np.isfinite(mo)
    m = [np.average(mo[(lab == k) & ok], weights=dur[(lab == k) & ok]) if ((lab == k) & ok).any() else 0 for k in (0, 1)]
    seen = int(np.argmax(m)); ratio = max(m) / (min(m) + 1e-9)
    if ratio < 1.6:   # one voice, or two that cannot be told apart
        return None, ratio
    return [(-1 if g < 0.08 else 1 if l == seen else 2) for l, g in zip(lab, margin)], ratio


def ticks(n, runs, lead=(0.28, 0.04), tail=(0.04, 0.32)):
    """y per tick. Lips lead and trail the sound: the ticks just outside a stretch are unknown."""
    t = np.arange(n) / 25; y = np.zeros(n, np.int8); sil = np.ones(n, np.int8)
    for a, b, w in runs:
        k = (t >= a) & (t <= b)
        if w == 1:
            y[(t >= a - lead[0]) & (t <= b + tail[1]) & (y == 0)] = -1
        if w == -1: y[k] = -1
        sil[k] = 2 if w == 2 else 0
    for a, b, w in runs:
        if w == 1: y[(t >= a - lead[1]) & (t <= b + tail[0])] = 1
    return y, sil


def same_view(z):
    """Video calls switch to whoever talks. Per camera frame: does it show the person seen longest (their room)?"""
    b = z['bg'][:, :, :27].reshape(len(z['bg']), -1).astype(np.float32); b = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + 1e-3)
    face = np.isfinite(z['lm'][:, 0, 0]); k = np.arange(0, len(b), 25); C = b[k] @ b[k].T / b.shape[1]; best = k[np.argmax((C > 0.85)[:, face[k]].sum(1) * face[k])]
    return b @ np.median(b[k][C[np.searchsorted(k, best)] > 0.85], 0) / b.shape[1] > 0.7


def lag(lm, x, fps, longest=6.0):
    """Is the sound in step with the lips? Lip opening and movement against loudness, slow changes taken out, for every
    shift up to `longest` seconds -> (shift with the best match in seconds, >0: sound late; its correlation; by how many
    standard deviations of the other shifts it stands out)."""
    n = int(min(len(lm) / fps, len(x) / SR) * 25); i = np.minimum((np.arange(n) / 25 * fps).round().astype(int), len(lm) - 1)
    w = np.linalg.norm(lm[:, 54] - lm[:, 48], axis=1) + 1e-6; o = (np.linalg.norm(lm[:, 66] - lm[:, 62], axis=1) / w)[i]; v = lip_speed(dict(lm=lm))[i]
    e = np.log(np.array([np.mean(x[k * 640:k * 640 + 640] ** 2) for k in range(n)]) + 1e-7)
    def clean(a):
        ok = np.isfinite(a); a = np.where(ok, a, 0.0); k = np.ones(50); m = np.convolve(a, k, 'same') / np.maximum(np.convolve(ok, k, 'same'), 1)
        a = np.where(ok, a - m, 0); a = np.convolve(a, np.ones(3) / 3, 'same'); return np.clip(a / (a.std() + 1e-9), -3, 3)
    m = clean(o) + clean(v); m /= m.std() + 1e-9; e = clean(e); L = int(longest * 25)
    c = np.array([np.mean(m[max(0, -d):n - max(0, d)] * e[max(0, d):n - max(0, -d)]) for d in range(-L, L + 1)]); b = int(c.argmax()); far = np.abs(np.arange(len(c)) - b) > 12
    return (b - L) / 25, float(c[b]), float((c[b] - c[far].mean()) / (c[far].std() + 1e-9))


def one(job):
    sub, f = job; key = f[:-4]
    if os.path.exists(key + '.lab.npz') or not os.path.exists(key + '.s16') or not os.path.exists(key + '.npy'):
        return
    z = dict(np.load(f)); x = np.fromfile(key + '.s16', np.int16).astype(np.float32) / 32768
    if sub == 'fosdem':
        v = same_view(z); z['lm'][~v] = np.nan; print(f'   {os.path.basename(key)[:30]}: person in view {v.mean():.2f} of the time')
    n = len(np.load(key + '.npy', mmap_mode='r')); fps = float(z['fps'])
    rs = runs_of(vad(x)) if len(x) else []; ratio = 0
    if sub in ('nasa', 'fosdem'):
        w, ratio = who(x, rs, lip_speed(z), fps)
    else:
        w = [1] * len(rs)
    if w is None:
        w = [1] * len(rs); print('ONE VOICE?', os.path.basename(key), round(ratio, 2), flush=True)
    rr = [(a, b, k) for (a, b), k in zip(rs, w)]
    y, sil = ticks(n, rr)
    face = np.isfinite(z['lm'][:, 0, 0])
    y[~face[np.minimum((np.arange(n) / 25 * fps).round().astype(int), len(face) - 1)]] = -1
    if sub in ('nasa', 'fosdem'):   # a title slide with a photo of the person is not a resting face: leave it out
        # in 6 s neither the nose nor the eyelids move by more than the tracker's own jitter (a photo: 0.3 and 0.17 pixels)
        lm = z['lm']; W = int(6 * fps); st = np.zeros(len(lm), bool)
        for i in range(0, len(lm) - W, W // 6):
            q = lm[i:i + W]
            if np.isfinite(q).all() and q[:, 30].std(0).max() < 0.6 and np.linalg.norm(q[:, 37] - q[:, 41], axis=1).std() < 0.35: st[i:i + W] = True
        still = st[np.minimum((np.arange(n) / 25 * fps).round().astype(int), len(lm) - 1)]
        y[still] = -1; sil[still] = 0; print(f'   title slides: {still.mean():.2f}')
    np.savez(key + '.lab.npz', y=y, sil=sil, runs=np.array(rr).reshape(-1, 3), ratio=ratio, **(dict(view=v) if sub == 'fosdem' else {}))
    if sub in ('nasa', 'fosdem'):
        print(f'{os.path.basename(key)[:50]:50s} ratio {ratio:4.1f}  in view speaks {(y == 1).mean():.2f}  silent {((y == 0) & (sil == 1)).mean():.2f}  '
              f'listens {((y == 0) & (sil == 2)).mean():.2f}  left out {(y < 0).mean():.2f}', flush=True)


if __name__ == '__main__':
    import multiprocessing as mp
    sub = sys.argv[1]; js = [(sub, f) for f in sorted(glob.glob(f'{OUT}/{sub}/*.npz')) if '.lab.' not in f and '.tmp.' not in f and '.fe.' not in f]
    with mp.get_context('spawn').Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p:
        list(p.imap_unordered(one, js, chunksize=1 if sub in ('nasa', 'fosdem') else 32))
    print('done', len(js))
