"""Cache what the boundary experiments need from the raw videos, once: for every take the grey image patch around
the mouth for every camera frame, with MediaPipe landmarks (hush.landmarks, from /home/user/data/roi/mp where
cached), in /home/user/data/bound/takes/<key>.npz. The patch is large enough that hush.roi.mouth_crops gives the
same crops from it as from the full frame (checked for every take: at most one grey level of difference in under
0.1% of the pixels, from float rounding of the shifted landmarks; the count of takes that fail is printed).

  python eval/bound_prep.py cremad     # 180 takes; one patch position per speaker, so takes can be joined
  python eval/bound_prep.py mead       # 300 takes + the last second of the take recorded before each
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from eval.roi_common import read_frames, mp_cache, mp_to_68
from eval.bound_lib import TAKES, cremad_clips, mead_clips, prev_key
from hush.roi import mouth_crops, STABLE, STABLE_REF, interpolate

PAD = 24


def crop_box(lm68):
    """Bounding box in the image of everything mouth_crops reads for these frames (whole-take smoothing)."""
    lm = interpolate([None if np.isnan(l).any() else l.astype(np.float64) for l in lm68])
    if lm is None:
        return None
    lm = np.stack(lm); T = len(lm); lo, hi = np.array([1e9, 1e9]), np.array([-1e9, -1e9])
    for i in range(T):
        m = min(6, i, T - 1 - i)
        s = lm[i - m:i + m + 1].mean(0); s += lm[i].mean(0) - s.mean(0)
        M = cv2.estimateAffinePartial2D(s[list(STABLE)], STABLE_REF, method=cv2.LMEDS)[0]
        if M is None:
            continue
        tl = s @ M[:, :2].T + M[:, 2]; cx, cy = tl[48:68].mean(0)
        x0 = np.clip(cx - 48, 0, 160); y0 = np.clip(cy - 48, 0, 160)
        corners = np.array([[x0, y0], [x0 + 96, y0], [x0, y0 + 96], [x0 + 96, y0 + 96]])
        Mi = cv2.invertAffineTransform(M); src = corners @ Mi[:, :2].T + Mi[:, 2]
        lo = np.minimum(lo, src.min(0)); hi = np.maximum(hi, src.max(0))
    return lo, hi


def union(boxes, w, h):
    boxes = [b for b in boxes if b is not None]
    lo = np.min([b[0] for b in boxes], 0) - PAD; hi = np.max([b[1] for b in boxes], 0) + PAD
    x0, y0 = np.maximum(np.floor(lo).astype(int), 0); x1, y1 = np.minimum(np.ceil(hi).astype(int), [w, h])
    return int(x0), int(y0), int(x1), int(y1)


def patches(gray, box):
    x0, y0, x1, y1 = box
    return np.stack([g[y0:y1, x0:x1] for g in gray])


def shift(lm68, box):
    return (lm68 - np.array(box[:2], np.float32)).astype(np.float32)


def same(gray, lm68, patch, lmp):
    f = lambda L: [None if np.isnan(l).any() else l.astype(np.float64) for l in L]
    a = mouth_crops(gray, f(lm68)); b = mouth_crops(list(patch), f(lmp))
    if a is None or b is None or a.shape != b.shape:
        return False
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))   # landmark coordinates are shifted in float32: rounding only
    return d.max() <= 1 and (d > 0).mean() < 1e-3


def track(frames_bgr, fps):
    """MediaPipe in video mode over these frames, as eval/roi_mp_cache.py does -> (T,68,2) float32, nan = no face"""
    from hush.landmarks import FaceLandmarks68
    fl = FaceLandmarks68(video_mode=True); out = np.full((len(frames_bgr), 68, 2), np.nan, np.float32)
    for i, f in enumerate(frames_bgr):
        xy, _ = fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), i / fps * 1000 + i)
        if xy is not None:
            out[i] = xy
    fl.close()
    return out


def cremad():
    idx = mp_to_68(); bad = 0
    clips = cremad_clips()
    for sp in sorted({k[:4] for k, _ in clips}):
        keys = [k for k, _ in clips if k[:4] == sp]
        if all(os.path.exists(f'{TAKES}/{k}.npz') for k in keys):
            continue
        lms = {k: mp_cache(k)['lm'][:, idx] for k in keys}
        c0 = mp_cache(keys[0]); w, h = [int(x) for x in c0['size']]
        box = union([crop_box(lms[k]) for k in keys], w, h)
        for k in keys:
            fr, fps = read_frames(f'/home/user/data/cremad/{k}.flv', gray=True)
            n = min(len(fr), len(lms[k])); fr, lm = fr[:n], lms[k][:n]
            p, lp = patches(fr, box), shift(lm, box)
            ok = same(fr, lm, p, lp); bad += not ok
            np.savez_compressed(f'{TAKES}/{k}.npz', patch=p, lm=lp, fps=fps, box=np.array(box))
            print(k, p.shape, 'same' if ok else 'DIFFERENT', flush=True)
    print('cremad done, takes whose crops differ from the full frame:', bad)


def mead():
    idx = mp_to_68(); bad = 0
    for part in ('test', 'tune'):
        for k, _ in mead_clips(part):
            out = f'{TAKES}/{k}.npz'
            if os.path.exists(out):
                continue
            a = k[:4]; c = mp_cache(k)
            fr, fps = read_frames(f'/home/user/data/mead/{a}/{k}.mp4', gray=True)
            lm = c['lm'][:, idx]; n = min(len(fr), len(lm)); fr, lm = fr[:n], lm[:n]
            h, w = fr[0].shape
            pk = prev_key(k); pp = f'/home/user/data/mead/{a}/{pk}.mp4'
            pre_fr, pre_lm, pre_n = [], np.zeros((0, 68, 2), np.float32), 0
            if os.path.exists(pp):
                pf, pfps = read_frames(pp)   # colour: MediaPipe runs on the last 45 frames, the last 30 are kept
                pre_n = len(pf); tail = pf[-45:]
                tl = track(tail, pfps)
                keep = min(30, len(tail))
                pre_fr = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in tail[-keep:]]; pre_lm = tl[-keep:]
                del pf
            boxes = [crop_box(lm)] + ([crop_box(pre_lm)] if len(pre_fr) else [])
            box = union(boxes, w, h)
            p, lp = patches(fr, box), shift(lm, box)
            ok = same(fr, lm, p, lp); bad += not ok
            np.savez_compressed(out, patch=p, lm=lp, fps=fps, box=np.array(box), pre_n=pre_n,
                                pre_patch=patches(pre_fr, box) if len(pre_fr) else np.zeros((0, 1, 1), np.uint8),
                                pre_lm=shift(pre_lm, box) if len(pre_fr) else pre_lm)
            print(k, p.shape, len(pre_fr), 'same' if ok else 'DIFFERENT', flush=True)
    print('mead done, takes whose crops differ from the full frame:', bad)


if __name__ == '__main__':
    os.makedirs(TAKES, exist_ok=True)
    for w in sys.argv[1:]:
        {'cremad': cremad, 'mead': mead}[w]()
