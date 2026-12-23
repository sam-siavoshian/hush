"""Mouth ROI extraction matched to Auto-AVSR's training preprocessing
(8 stable points similarity alignment to the mean face, temporal smoothing, 96x96 crop centred on lips)."""
import os
import cv2
import numpy as np

REF = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           'pipelines', 'detectors', 'retinaface', '20words_mean_face.npy'))
STABLE = (28, 33, 36, 39, 42, 45, 48, 54)
STABLE_REF = np.vstack([REF[i] for i in STABLE]).astype(np.float64)


def interpolate(landmarks):
    lm = list(landmarks)
    valid = [i for i, l in enumerate(lm) if l is not None]
    if not valid:
        return None
    for a, b in zip(valid[:-1], valid[1:]):
        for k in range(1, b - a):
            lm[a + k] = lm[a] + (lm[b] - lm[a]) * k / (b - a)
    for i in range(valid[0]):
        lm[i] = lm[valid[0]]
    for i in range(valid[-1] + 1, len(lm)):
        lm[i] = lm[valid[-1]]
    return lm


def mouth_crops(frames_gray, landmarks, window_margin=12, crop=96, steady=False):
    """frames_gray: list of HxW uint8; landmarks: list of 68x2 or None. Returns (T,96,96) uint8 or None.
    steady: cut every crop a second time, moved against the fast jumps of the picture (steady_offset)."""
    lm = interpolate(landmarks)
    if lm is None:
        return None
    lm = np.stack(lm)
    T = len(frames_gray)
    sm = [smoothed_landmarks(lm, i, window_margin, T) for i in range(T)]
    crops = np.stack([crop_mouth(frame, s, crop) for frame, s in zip(frames_gray, sm)])
    if not steady:
        return crops
    steps = steady_steps(crops)
    return np.stack([crop_mouth(frame, s, crop, steady_offset(steps, i)) for i, (frame, s) in enumerate(zip(frames_gray, sm))])


# Steady crops (docs/research/r6_diagnose.md). The crop follows the centre of frame i's landmarks, so when they jump the
# picture jumps, and jumps cost words. The jumps are measured on the crops themselves (how far the picture moved since the
# crop before), which leaves real head movement that the landmarks followed alone: only what still moves in the crop counts.
STEADY_SIGMA = 10    # crops (0.4 s): slower movement is kept
STEADY_REACH = 20    # crops (0.8 s) on each side that the slow path is averaged over
STEADY_LIMIT = 30.0  # pixels: the most a crop is moved
_HANN = cv2.createHanningWindow((96, 96), cv2.CV_32F)


def steady_step(before, now):
    """(dx, dy): how far the picture moved from one 96x96 crop to the next (phase correlation)."""
    return cv2.phaseCorrelate(before.astype(np.float32), now.astype(np.float32), _HANN)[0]


def steady_steps(crops):
    """(T, 2): the step into every crop; the first is zero."""
    return np.array([(0.0, 0.0)] + [steady_step(a, b) for a, b in zip(crops[:-1], crops[1:])], dtype=np.float64)


def steady_offset(steps, i, reach=None):
    """(dx, dy) that crop i sits away from the slow path of the picture: its position minus a Gaussian average of the
    positions around it. Needs steps[i - reach + 1 : i + reach + 1] only (fewer near the ends), so hush/stream.py can
    call it once crop i + reach is final."""
    r = STEADY_REACH if reach is None else reach
    a = max(0, i - r); s = np.array(steps[a:i + r + 1], dtype=np.float64); s[0] = 0
    pos = np.cumsum(s, 0); w = np.exp(-0.5 * ((np.arange(len(pos)) + a - i) / STEADY_SIGMA) ** 2)
    return np.clip(pos[i - a] - w @ pos / w.sum(), -STEADY_LIMIT, STEADY_LIMIT)


def smoothed_landmarks(lm, i, window_margin=12, T=None):
    """Landmarks of frame i averaged over up to window_margin // 2 frames on each side (fewer near the ends of
    the take, which has T frames; default len(lm)), re-centred on frame i. lm: (n, 68, 2) after interpolate().
    Frame i needs lm[i - 6 : i + 7] only, so hush/stream.py can call it on the take so far with the final T."""
    T = len(lm) if T is None else T
    m = min(window_margin // 2, i, T - 1 - i)
    smoothed = lm[i - m:i + m + 1].mean(0)
    smoothed += lm[i].mean(0) - smoothed.mean(0)
    return smoothed


def crop_mouth(frame, smoothed, crop=96, offset=None):
    """One frame: align the face to the mean face by its stable points and cut the crop x crop square on the lips.
    Depends only on the frame, its smoothed landmarks (OpenCV's LMEDS is seeded the same on every call) and offset:
    (dx, dy), how far the picture is moved back before the square is cut (steady_offset). It is taken from the camera
    frame, so nothing is lost at the edge of the square."""
    M = cv2.estimateAffinePartial2D(smoothed[list(STABLE)], STABLE_REF, method=cv2.LMEDS)[0]
    if M is None:
        M = cv2.estimateAffinePartial2D(smoothed[list(STABLE)], STABLE_REF)[0]
    shifted = M if offset is None else M - np.array([[0, 0, offset[0]], [0, 0, offset[1]]])
    warped = cv2.warpAffine(frame, shifted, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    tl = smoothed @ M[:, :2].T + M[:, 2]
    cx, cy = tl[48:68].mean(0)
    h = crop // 2
    x0 = int(round(np.clip(cx - h, 0, 256 - crop))); y0 = int(round(np.clip(cy - h, 0, 256 - crop)))
    return warped[y0:y0 + crop, x0:x0 + crop]


def resample_to_25fps(timestamps, n_out=None, fps=25.0):
    """Given frame timestamps in seconds, return indices of the nearest source frame for each 25 fps tick."""
    ts = np.asarray(timestamps, dtype=np.float64)
    ts = ts - ts[0]
    if n_out is None:
        n_out = int(np.floor(ts[-1] * fps)) + 1
    ticks = np.arange(n_out) / fps
    idx = np.searchsorted(ts, ticks)
    idx = np.clip(idx, 1, len(ts) - 1)
    left = ts[idx - 1]; right = ts[idx]
    idx = np.where(np.abs(ticks - left) <= np.abs(right - ticks), idx - 1, idx)
    return idx


def capture_fps(timestamps):
    """Frames per second the camera really delivered during a take (from the median gap between frames, so a
    few dropped frames do not count). Webcams quietly fall to 15-20 fps in dim light; see eval/roi_results.log
    for what that costs."""
    ts = np.asarray(timestamps, dtype=np.float64)
    if len(ts) < 3:
        return 0.0
    gap = float(np.median(np.diff(ts)))
    return 1.0 / gap if gap > 0 else 0.0
