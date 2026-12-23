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


MAX_JUMP = 1.0   # mouth widths between two frames. 738 good clips: 99% stay under 0.25, the highest is 0.44 (docs/research/r6_face_jump.md)


def face_jump(landmarks):
    """The largest step of the mouth's centre between neighbouring frames, in mouth widths. Above MAX_JUMP, part of the take shows
    something other than the mouth: the tracker went to another face or to an object it took for one."""
    v = [l for l in landmarks if l is not None]
    if len(v) < 2: return 0.0
    width = max(1.0, float(np.median([np.linalg.norm(l[54] - l[48]) for l in v])))
    return float(np.linalg.norm(np.diff([l[48:68].mean(0) for l in v], axis=0), axis=1).max()) / width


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


def _still_runs(landmarks, fps, pause_s):
    """Smoothed lip movement, and the runs [a, b) of at least pause_s where the lips are still."""
    motion = np.convolve(lip_motion(landmarks), np.ones(7) / 7, mode='same')
    thr = 0.3 * np.percentile(motion, 75)
    still = np.r_[False, motion < thr, False]
    edges = np.flatnonzero(np.diff(still.astype(np.int8)))
    return motion, thr, [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= pause_s * fps]


def split_points(landmarks, fps=25.0, split_s=6.0, max_s=9.0, min_s=1.5, pause_s=0.32):
    """Indices where a long recording should be cut. The model was trained on single sentences of a few
    seconds and garbles long multi-sentence takes, so a take longer than split_s is cut in the middle of every
    clear pause (lips still for pause_s or more), keeping pieces at least min_s long. A piece still longer
    than max_s is then cut at its stillest moment.
    The app reads read_spans() instead, which makes the same cuts but leaves the still video of a pause out."""
    n = len(landmarks)
    if n <= split_s * fps:
        return []
    motion, _, runs = _still_runs(landmarks, fps, pause_s)
    cuts = []
    for a, b in runs:
        c = (a + b) // 2
        if c - (cuts[-1] if cuts else 0) >= min_s * fps and n - c >= min_s * fps:
            cuts.append(int(c))
    out, bounds = [], [0] + cuts + [n]
    for s, e in zip(bounds[:-1], bounds[1:]):
        while e - s > max_s * fps:
            lo, hi = s + int(min_s * fps), s + int(max_s * fps)
            s = lo + int(np.argmin(motion[lo:hi])); out.append(s)
        if e < n: out.append(e)
    return out


def read_spans(landmarks, fps=25.0, split_s=6.0, max_s=9.0, min_s=1.5, pause_s=0.32, margin_s=0.32, min_moving_s=0.4):
    """[(start, end)] frame spans of a recording to read, each on its own. A take up to split_s is one span, whole.
    A longer one is cut at its pauses like split_points(), with three differences (eval/seg_pause.py):
      * still stretches with less than min_moving_s of movement between them (a swallow, a twitch) are one pause.
        A pause of about 3 s used to get two cuts, one on each side of such a blip, and the still piece between
        them was read as invented words ("What's going on."), which also made the whole take "Not sure".
      * of a pause, only margin_s is kept on each side. The lips need about 0.3 s around the sound and more still
        video does not help (docs/research/boundaries.md); it only costs reading time.
      * a span in which the lips move for less than min_moving_s is not read at all (a long rest at either end)."""
    n = len(landmarks)
    if n <= split_s * fps:
        return [(0, n)]
    motion, thr, runs = _still_runs(landmarks, fps, pause_s)
    pauses = []
    for a, b in runs:
        if pauses and (motion[pauses[-1][1]:a] >= thr).sum() < min_moving_s * fps:
            pauses[-1] = (pauses[-1][0], b)
        else:
            pauses.append((a, b))
    m = int(round(margin_s * fps))
    spans, s = [], 0
    for a, b in pauses:
        c = (a + b) // 2
        if c - s >= min_s * fps and n - c >= min_s * fps:   # the same rule as split_points: no piece under min_s
            spans.append((s, min(c, a + m))); s = max(c, b - m)   # (a pause under two margins is cut in its middle)
    spans.append((s, n))
    out = []
    for s, e in spans:
        if (motion[s:e] >= thr).sum() < min_moving_s * fps:
            continue
        while e - s > max_s * fps:   # no pause for a long time: cut at the stillest moment
            lo, hi = s + int(min_s * fps), s + int(max_s * fps)
            c = lo + int(np.argmin(motion[lo:hi])); out.append((s, c)); s = c
        out.append((s, e))
    return out or [(0, n)]
