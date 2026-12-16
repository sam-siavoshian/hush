"""Checks that catch the situations where lip-reading output would be garbage, and fixes for some of them."""
import numpy as np

# Average decoder log-probability per token of the best hypothesis. On LRS3 test clips (eval/nbest_lrs3.jsonl)
# it predicts errors well (Spearman -0.69 vs. word error rate). Below LOW_CONF are the ~10% least confident
# results, whose word error rate is ~70% (vs ~23% for the rest); below MID_CONF the ~30% least confident.
LOW_CONF = -0.87
MID_CONF = -0.48


def confidence(hyp):
    """Average log-probability per word piece from the decoder; with two models voting, the mean of both decoders
    (on 200 hard sentences it held back 11% of results with 79% of words wrong vs 17% for the rest; the main
    decoder alone: 12%, 72% vs 18%)."""
    sc = hyp['scores']
    d = 0.5 * (sc['decoder'] + sc['decoder2']) if 'decoder2' in sc else sc['decoder']
    return d / max(1, hyp['ntok'] + 1)


def face_coverage(landmarks):
    return float(np.mean([l is not None for l in landmarks])) if landmarks else 0.0


def yaw(lm):
    """0 = facing the camera; about +/-0.5 = head turned to the side (nose over one eye)."""
    le, re = lm[36:42].mean(0), lm[42:48].mean(0)
    span = re[0] - le[0]
    if abs(span) < 1e-3:
        return 1.0
    return float((lm[30][0] - le[0]) / span - 0.5)


def mostly_turned(landmarks, limit=0.22):
    ys = [abs(yaw(l)) for l in landmarks if l is not None]
    return bool(ys) and float(np.mean(np.array(ys) > limit)) > 0.5


def mouth_brightness(gray, lm):
    x0, y0 = lm[48:68].min(0).astype(int); x1, y1 = lm[48:68].max(0).astype(int)
    pad = int(0.3 * max(1, x1 - x0))
    patch = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    return float(patch.mean()) if patch.size else 0.0


def fix_brightness(crops, target_mean=107.0, target_std=42.0, low=75.0, high=165.0, min_std=22.0):
    """The model was trained on well-lit faces (mean ~107/255). Dark, washed-out or flat clips are rescaled to
    that range; normal clips are left untouched. Not used by the app: on darkened CREMA-D clips it did not lower the
    error rate (eval/edge_cases.py), the model already normalizes its input."""
    c = crops.astype(np.float32)
    m, s = float(c.mean()), float(c.std())
    if low <= m <= high and s >= min_std:
        return crops
    c = (c - m) / max(s, 1.0) * target_std + target_mean
    return np.clip(c, 0, 255).astype(np.uint8)


def lip_motion(landmarks):
    """Per-frame lip movement (normalized by mouth width); used to find pauses."""
    out = [0.0]
    for a, b in zip(landmarks[:-1], landmarks[1:]):
        if a is None or b is None:
            out.append(0.0); continue
        w = np.linalg.norm(b[54] - b[48]) + 1e-6
        la, lb = a[48:68] - a[48:68].mean(0), b[48:68] - b[48:68].mean(0)
        out.append(float(np.abs(lb - la).mean() / w))
    return np.array(out)


def split_points(landmarks, fps=25.0, split_s=6.0, max_s=9.0, min_s=1.5, pause_s=0.32):
    """Indices where a long recording should be cut. The model was trained on single sentences of a few
    seconds and garbles long multi-sentence takes, so a take longer than split_s is cut in the middle of every
    clear pause (lips still for pause_s or more), keeping pieces at least min_s long. A piece still longer
    than max_s is then cut at its stillest moment."""
    n = len(landmarks)
    if n <= split_s * fps:
        return []
    motion = np.convolve(lip_motion(landmarks), np.ones(7) / 7, mode='same')
    thr = 0.3 * np.percentile(motion, 75)
    still = np.r_[False, motion < thr, False]
    edges = np.flatnonzero(np.diff(still.astype(np.int8)))
    cuts = []
    for a, b in zip(edges[::2], edges[1::2]):  # runs of still frames [a, b)
        c = (a + b) // 2
        if b - a >= pause_s * fps and c - (cuts[-1] if cuts else 0) >= min_s * fps and n - c >= min_s * fps:
            cuts.append(int(c))
    out, bounds = [], [0] + cuts + [n]
    for s, e in zip(bounds[:-1], bounds[1:]):
        while e - s > max_s * fps:
            lo, hi = s + int(min_s * fps), s + int(max_s * fps)
            s = lo + int(np.argmin(motion[lo:hi])); out.append(s)
        if e < n: out.append(e)
    return out
