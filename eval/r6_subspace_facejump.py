"""Where the crop left the mouth (12 clips of cohort speaker S03): what the tracker saw, whether staying with one face mends it, and which
sign separates such clips from good ones. Fetches the 12 clips again from NASA; needs S02 S03 S04 S06 of eval/cohort.py.

  python eval/r6_subspace_facejump.py        # about 3 minutes, 1 GB
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from eval import cohort as C
from hush import landmarks as L, quality
from hush.roi import STABLE, STABLE_REF

eye = lambda l: np.linalg.norm(l[36:42].mean(0) - l[42:48].mean(0))


def misfit(l):
    """Distance from the mean face after the best similarity transform, in eye distances."""
    x, y = l[list(STABLE)], STABLE_REF; x, y = x - x.mean(0), y - y.mean(0); u, s, vt = np.linalg.svd(x.T @ y); f = np.array([1, np.sign(np.linalg.det(u @ vt))])
    return float(np.sqrt((((s * f).sum() / (x ** 2).sum() * x @ (u * f @ vt) - y) ** 2).sum(1).mean()) / np.linalg.norm(STABLE_REF[2:4].mean(0) - STABLE_REF[4:6].mean(0)))


def signs(lms):
    v = [l for l in lms if l is not None]
    return dict(jump=quality.face_jump(lms), size=float(np.abs(np.diff(np.log([eye(l) for l in v]))).max()), turn=max(abs(quality.yaw(l)) for l in v), misfit=max(misfit(l) for l in v))


if __name__ == '__main__':
    cv2.setNumThreads(1); good, bad, vids = {}, {}, {}
    for s in ('S02', 'S03', 'S04', 'S06'):
        for c in C.clips(s):
            x = signs([None if np.isnan(l).any() else l for l in np.load(C.face_path(c['name']))['landmarks']]); (bad if s == 'S03' and x['jump'] > 2 else good)[c['name']] = x
    cl = [c for c in C.clips('S03') if c['name'] in bad]; url = C.addresses(sorted({c['rec'] for c in cl}))
    print(f'{len(bad)} clips left the mouth. Largest jump of the mouth in mouth widths, as the tracker was | staying with one face:')
    for c in cl:
        v = vids.setdefault(c['rec'], C.Video(url[c['rec']])); fr, ts = v.frames(c['start'], c['end'], box=c['box']); out = []
        for stay in (False, True):
            fl = L.FaceLandmarks68(); lms = []
            for f, t in zip(fr, ts): fl.stay = stay and any(l is not None for l in lms); lms.append(fl.track(f[:, :, ::-1], (t - ts[0]) * 1000)[0])
            fl.close(); out.append(quality.face_jump(lms))
        print(f'  {c["name"]}  {out[0]:.2f} | {out[1]:.2f}')
    print(f'\n{len(good)} other clips; a limit that catches all {len(bad)} also stops:')
    for k in ('jump', 'size', 'turn', 'misfit'):
        g = np.array([x[k] for x in good.values()]); print(f'  {k:7} {(g >= min(x[k] for x in bad.values())).sum():4d} of them (99% of them are under {np.percentile(g, 99):.2f}, highest {np.sort(g)[-4:].round(2)}; the {len(bad)}: from {min(x[k] for x in bad.values()):.2f})')
    print(f'jump over {quality.MAX_JUMP}:', {k: round(x['jump'], 2) for k, x in good.items() if x['jump'] > quality.MAX_JUMP})
