"""Silent mouthing versus speaking aloud: label-free measurements and corrections on the 96x96 mouth clip.

The model was trained on people speaking aloud. This module holds what was built to study the gap to silent mouthing
(eval/silent_*.py, docs/research/silent_gap.md). hush/study.py uses it to measure, on a person's own paired
recordings (same sentences aloud and silently), how their silent mouthing differs and whether any correction helps.
Nothing here is used by the app unless asked for: on voiced public data every pixel-level correction made
recognition worse, so none is on by default.

  motion_stats(clip)            how far and how fast the mouth moves (no landmarks or labels needed)
  magnify(clip, factor)         scale the mouth's movement about the clip's own average mouth shape (optical flow)
  speed(clip, r)                play r times faster
  fit_mode_map / apply_mode_map a map from a person's silent front-end features to their voiced ones, fitted on
                                sentences they recorded both ways (no transcripts)
"""
import math
import numpy as np
import cv2

# People speaking aloud in the model's training domain (LRS3 test, 200 clips; eval/silent_ref.py).
VOICED = dict(words_per_s=3.32, tokens_per_s=3.74)

_DIS = None
_CACHE = {}


def _dis():
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        _DIS.setFinestScale(0)
    return _DIS


def _grid(H, W):
    k = ('grid', H, W)
    if k not in _CACHE:
        _CACHE[k] = np.stack(np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)), -1)
    return _CACHE[k]


def mouth_window(H, W):
    """1 over the lips and jaw, falling smoothly to 0 toward the crop border."""
    k = ('win', H, W)
    if k not in _CACHE:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        _CACHE[k] = np.exp(-(((xx - W / 2) / (0.31 * W)) ** 4 + ((yy - 0.54 * H) / (0.30 * H)) ** 4))[..., None]
    return _CACHE[k]


def _head_fit(H, W):
    """Pixels that move with the head but not with the lips or jaw (nose, upper cheeks), and an affine basis there."""
    k = ('fit', H, W)
    if k not in _CACHE:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        mask = ((yy < 0.30 * H) | ((yy < 0.60 * H) & ((xx < 0.14 * W) | (xx > 0.86 * W)))).reshape(-1)
        full = np.stack([np.ones_like(xx), xx / W - 0.5, yy / H - 0.5], -1).reshape(-1, 3)
        _CACHE[k] = (mask, np.linalg.pinv(full[mask]), full)
    return _CACHE[k]


def reference_frame(clip):
    """The real frame closest to the clip's median image: a sharp 'average mouth'."""
    med = np.median(clip[::max(1, len(clip) // 40)], axis=0)
    return clip[int(np.argmin(((clip.astype(np.float32) - med) ** 2).mean((1, 2))))]


def flows_to_reference(clip):
    """h[t] (H,W,2) with clip[t](z) ~ reference(z + h[t](z)), after removing the head's own motion (an affine fit on
    nose and upper cheeks), so that what is left is articulation."""
    ref = reference_frame(clip)
    H, W = clip.shape[1:]
    mask, pinv, full = _head_fit(H, W)
    out = np.empty(clip.shape + (2,), np.float32)
    for t, f in enumerate(clip):
        flat = _dis().calc(f, ref, None).reshape(-1, 2)
        out[t] = (flat - full @ (pinv @ flat[mask])).reshape(H, W, 2)
    return out


def motion_stats(clip, flows=None):
    """amp: RMS displacement (pixels) of the mouth region about its mean position in the clip.
    speed: RMS frame-to-frame displacement (pixels per frame at 25 fps) - what the model's first layers see.
    Validated against tracked lip landmarks on 480 Lombard Grid clips: r = 0.91 for amp (eval/silent_lombard.py)."""
    h = flows_to_reference(clip) if flows is None else flows
    H, W = clip.shape[1:]
    m = h[:, int(0.29 * H):int(0.875 * H), int(0.17 * W):int(0.83 * W)]
    m = m - m.mean(0, keepdims=True)
    amp = float(np.sqrt((m ** 2).sum(-1).mean()))
    speed = float(np.sqrt((np.diff(m, axis=0) ** 2).sum(-1).mean())) if len(m) > 1 else 0.0
    return dict(amp=amp, speed=speed, rate_hz=speed / max(amp, 1e-6) * 25 / (2 * math.pi))


def magnify(clip, factor, smooth=1.5, iters=3):
    """Scale the mouth's displacement from the clip's reference frame by `factor` (>1 exaggerates, <1 reduces).
    Only the mouth region is touched (mouth_window), and head motion is not scaled."""
    if abs(factor - 1.0) < 1e-6 or len(clip) < 2:
        return clip
    H, W = clip.shape[1:]
    g = _grid(H, W); win = mouth_window(H, W)
    h = flows_to_reference(clip)
    out = np.empty_like(clip)
    for t in range(len(clip)):
        ht = (cv2.GaussianBlur(h[t], (0, 0), smooth) if smooth else h[t]) * win
        z = g
        for _ in range(iters):   # a point at z moves to z - (factor-1) h(z); invert by fixed-point iteration
            hz = cv2.remap(ht, z[..., 0], z[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            z = g + (factor - 1.0) * hz
        out[t] = cv2.remap(clip[t], z[..., 0], z[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def speed(clip, r):
    """Play r times faster (r < 1: slower) by picking the nearest frame. (Cross-fading or motion-compensated
    in-between frames were no better: eval/silent_results.log.)"""
    if abs(r - 1.0) < 1e-6:
        return clip
    n = max(8, int(round(len(clip) / r)))
    return clip[np.round(np.linspace(0, len(clip) - 1, n)).astype(int)]


# ---------------------------------------------------------------- paired mode calibration (feature space)
def _znorm(f):
    return (f - f.mean(0)) / (f.std(0) + 1e-5)


def dtw(a, b):
    """Dynamic time warping path between feature sequences a (Ta,D) and b (Tb,D), cosine distance on per-clip
    standardised features (so a constant offset between the two recordings does not matter). -> (ia, ib) indices."""
    a, b = _znorm(a), _znorm(b)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8); b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    C = 1.0 - a @ b.T
    Ta, Tb = C.shape
    D = np.full((Ta + 1, Tb + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, Ta + 1):
        row, prev = D[i], D[i - 1]
        for j in range(1, Tb + 1):
            row[j] = C[i - 1, j - 1] + min(prev[j - 1], prev[j], row[j - 1])
    i, j, ia, ib = Ta, Tb, [], []
    while i > 0 and j > 0:
        ia.append(i - 1); ib.append(j - 1)
        k = int(np.argmin((D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])))
        if k == 0: i, j = i - 1, j - 1
        elif k == 1: i -= 1
        else: j -= 1
    return np.array(ia[::-1]), np.array(ib[::-1])


def _context(f, k):
    """Each frame with its k neighbours on both sides, concatenated (edges repeated)."""
    T = len(f); idx = np.clip(np.arange(T)[:, None] + np.arange(-k, k + 1)[None], 0, T - 1)
    return f[idx].reshape(T, -1)


def fit_mode_map(silent, voiced, kind='linear', ridge=3.0, context=0):
    """silent, voiced: lists of (T,D) front-end feature arrays, the same sentences in the same order.
    kind 'mean' and 'affine' use only overall statistics; 'linear' aligns each pair in time and fits a ridge
    regression of the voiced frame on the silent frame (ridge is relative to the feature variance: larger = closer
    to the plain offset; 3 was best in simulation). context=k also feeds k neighbouring frames each side."""
    S = np.concatenate(silent).astype(np.float64); V = np.concatenate(voiced).astype(np.float64)
    mu_s, mu_v = S.mean(0), V.mean(0)
    m = dict(kind=kind, mu_s=mu_s.astype(np.float32), delta=(mu_v - mu_s).astype(np.float32))
    if kind == 'affine':
        m['scale'] = np.clip(V.std(0) / (S.std(0) + 1e-6), 0.5, 2.0).astype(np.float32)
        m['mu_v'] = mu_v.astype(np.float32)
    elif kind == 'linear':
        xs, ys = [], []
        for s, v in zip(silent, voiced):
            ia, ib = dtw(np.asarray(s, np.float64), np.asarray(v, np.float64))
            s64 = np.asarray(s, np.float64)
            xs.append(_context(s64, context)[ia]); ys.append(np.asarray(v, np.float64)[ib] - s64[ia])
        X = np.concatenate(xs); R = np.concatenate(ys)
        mx = X.mean(0); d = R.mean(0)
        Xc = X - mx; R = R - d
        lam = ridge * len(Xc) * float(Xc.var())
        W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ R)
        m.update(mu_s=mx.astype(np.float32), delta=d.astype(np.float32), W=W.astype(np.float32), context=context)
    return m


def apply_mode_map(m, f):
    """f: (T,D) numpy features of a silent clip -> features moved toward the person's voiced speech."""
    f = np.asarray(f, np.float32)
    if m['kind'] == 'affine':
        return (f - m['mu_s']) * m['scale'] + m['mu_v']
    if m['kind'] == 'linear':
        return f + m['delta'] + (_context(f, m.get('context', 0)) - m['mu_s']) @ m['W']
    return f + m['delta']


# ---------------------------------------------------------------- using a mode map with the recognizer
def _models(rec):
    return rec.models() if rec.voting else [rec.model]


def frontend_features(rec, crops):
    """Front-end (ResNet) features of a clip for each model in use: [(T,512) numpy array, ...]."""
    import torch
    x = rec.normalize(crops)
    with torch.no_grad():
        return [m.encoder.frontend(x.to(rec.enc_device).unsqueeze(0))[0].cpu().numpy() for m in _models(rec)]


def encode_mapped(rec, feats, maps=None):
    """Encoder output(s) from front-end features, with an optional mode map per model applied first.
    The result goes to rec.decode() like rec.encode()'s."""
    import torch
    outs = []
    with torch.no_grad():
        for k, (m, f) in enumerate(zip(_models(rec), feats)):
            if maps is not None and maps[k] is not None:
                f = apply_mode_map(maps[k], f)
            enc = m.encoder
            x = enc.embed(torch.as_tensor(f, dtype=torch.float32, device=rec.enc_device)[None])
            x, _ = enc.encoders(x, None)
            if isinstance(x, tuple): x = x[0]
            if enc.normalize_before: x = enc.after_norm(x)
            outs.append(x[0].to(rec.device))
    return tuple(outs) if len(outs) > 1 else outs[0]
