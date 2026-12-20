"""Where do Hush's MediaPipe-derived 68 points differ from FAN's (the landmark family of the training crops)?
Per-point offsets, and what they do to the crop: scale, rotation and centre of the aligned 96x96 mouth window."""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from eval.roi_common import *
from hush.roi import STABLE, STABLE_REF


def sim(p):
    M = cv2.estimateAffinePartial2D(p[list(STABLE)], STABLE_REF, method=cv2.LMEDS)[0]
    s = np.hypot(M[0, 0], M[1, 0]); rot = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    c = (p @ M[:, :2].T + M[:, 2])[48:68].mean(0)
    return M, s, rot, c


def compare(key, get_lm=None):
    """Rows per FAN frame: scale ratio (mp/fan), rotation difference (deg), crop-centre difference in aligned pixels
    (where the FAN crop centre lands in the MediaPipe-aligned image, minus the MediaPipe crop centre)."""
    f, c = fan_cache(key), mp_cache(key)
    if f is None or c is None:
        return None
    lm = (get_lm(c) if get_lm else lm68_mp(c)).astype(np.float64)
    rows, offs = [], []
    for j, i in enumerate(f['sel']):
        a, b = lm[i], f['lm'][j].astype(np.float64)
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        Ma, sa, ra, ca = sim(a); Mb, sb, rb, cb = sim(b)
        # the image point FAN would centre the crop on, seen in the MediaPipe-aligned frame
        cb_img = np.linalg.solve(Mb[:, :2], cb - Mb[:, 2])
        d = Ma[:, :2] @ cb_img + Ma[:, 2] - ca
        iod = np.linalg.norm(b[36:42].mean(0) - b[42:48].mean(0))
        rows.append((sa / sb, ra - rb, d[0], d[1], iod, np.linalg.norm(b[54] - b[48])))
        offs.append((a - b) / iod)
    return (np.array(rows), np.array(offs)) if rows else None


if __name__ == '__main__':
    R, O, per = [], [], {}
    for p in sorted(glob.glob(f'{CACHE}/fan/*.npz')):
        key = os.path.basename(p)[:-4]
        r = compare(key)
        if r is None:
            continue
        R.append(r[0]); O.append(r[1])
        spk = key.split('_')[0]
        per.setdefault(spk, []).append(r[0].mean(0))
    A = np.concatenate(R); Of = np.concatenate(O)
    log(dict(exp='geom_mp_vs_fan', clips=len(R), frames=len(A), scale_ratio_mean=round(float(A[:, 0].mean()), 4),
             scale_ratio_sd=round(float(A[:, 0].std()), 4), rot_deg_mean=round(float(A[:, 1].mean()), 3), rot_deg_sd=round(float(A[:, 1].std()), 3),
             dx_mean=round(float(A[:, 2].mean()), 2), dx_sd=round(float(A[:, 2].std()), 2), dy_mean=round(float(A[:, 3].mean()), 2),
             dy_sd=round(float(A[:, 3].std()), 2), iod_px=round(float(A[:, 4].mean()), 1), mouth_w_px=round(float(A[:, 5].mean()), 1)))
    for spk, v in sorted(per.items()):
        v = np.mean(v, 0)
        print(f'{spk}: scale {v[0]:.3f} rot {v[1]:+.2f} dx {v[2]:+.2f} dy {v[3]:+.2f}  iod {v[4]:.0f}px mouth {v[5]:.0f}px')
    m, s = Of.mean(0) * 100, Of.std(0) * 100
    print('per-point mean offset MediaPipe-FAN, % of inter-ocular distance (x, y) and sd:')
    for name, idx in (('stable', STABLE), ('outer lips', range(48, 60)), ('inner lips', range(60, 68)), ('jaw', range(0, 17)), ('brows', range(17, 27)), ('nose', range(27, 36)), ('eyes', range(36, 48))):
        print(f'  {name}: ' + ' '.join(f'{i}:({m[i, 0]:+.1f},{m[i, 1]:+.1f})±({s[i, 0]:.1f},{s[i, 1]:.1f})' for i in idx))
