"""Both inputs of FLARE from a full-frame video: Hush's own mouth crop, and an LRS3-style whole-face crop.

LRS3/VoxCeleb clips are a square around a face detector's box (Chung and Zisserman's SyncNet pipeline: half side b,
from b above the centre to b * (1 + 2 * cs) below, and b * (1 + cs) to each side, cs = 0.4), smoothed over time, never
rotated. We have 68 landmarks, not a detector box, so the box is estimated: brows to chin, extended upward by `forehead`.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from hush.roi import interpolate, mouth_crops, resample_to_25fps


def face_crops(grays, lms, cs=0.4, forehead=0.35, size=96, smooth=13):
    lm = np.stack(interpolate(lms)); top, bot = lm[:, 17:27, 1].min(1), lm[:, 5:12, 1].max(1)
    top = top - forehead * (bot - top); cx = (lm[:, :17, 0].min(1) + lm[:, :17, 0].max(1)) / 2; cy = (top + bot) / 2
    b = np.maximum(bot - top, lm[:, :17, 0].max(1) - lm[:, :17, 0].min(1)) / 2
    med = lambda v: np.array([np.median(v[max(0, i - smooth // 2):i + smooth // 2 + 1]) for i in range(len(v))])
    out = []
    for g, x, y, h in zip(grays, med(cx), med(cy), med(b)):
        s = size / (2 * h * (1 + cs)); M = np.float32([[s, 0, -(x - h * (1 + cs)) * s], [0, s, -(y - h) * s]])
        if s < 1: g = cv2.GaussianBlur(g, (0, 0), 0.5 * (1 / s - 1) + 1e-3)
        out.append(cv2.warpAffine(g, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=110))
    return np.stack(out)


def landmarks(path):
    """(25 fps grey frames, 68 landmarks or None for each)."""
    from hush.landmarks import FaceLandmarks68
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25; fl = FaceLandmarks68(video_mode=True); g, l = [], []
    while True:
        ok, f = cap.read()
        if not ok: break
        l.append(fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), len(g) / fps * 1000)[0]); g.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    fl.close(); sel = resample_to_25fps(np.arange(len(g)) / fps)
    return [g[i] for i in sel], [l[i] for i in sel]


def both(path, **k):
    g, l = landmarks(path)
    if all(x is None for x in l): return None
    return mouth_crops(g, l), face_crops(g, l, **k)
