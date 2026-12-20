"""Raw face video -> mouth crops WITH the lip landmarks in crop coordinates, and a landmark-driven attenuation of
articulation (thin-plate-spline warp of the lips and jaw toward the clip's own mean shape).

The attenuation here is the *simulation* of reduced articulation. It shares nothing with the dense-optical-flow
magnification in silent_lib (different motion estimate: 68 tracked landmarks instead of image flow; different warp),
so "attenuate with this, correct with that" is not an identity by construction.

  python eval/silent_raw.py mead            # canonical 3 x 50 MEAD test clips -> mead30.npz (30 fps) and mead.npz (25 fps)
  python eval/silent_raw.py lombard [n_spk] # Lombard Grid front videos -> lombard_plain.npz / lombard_lombard.npz
  python eval/silent_raw.py att mead 0.5    # -> mead_att0.5.npz (landmark-attenuated crops, same labels)
"""
import os, sys, glob, json, zipfile, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from hush.roi import interpolate, STABLE, STABLE_REF, resample_to_25fps

OUT = '/home/user/data/silent'


def crops_and_landmarks(frames_gray, landmarks, window_margin=12, crop=96):
    """hush.roi.mouth_crops, also returning every frame's 68 landmarks in the crop's coordinates (unsmoothed)."""
    lm = interpolate(landmarks)
    if lm is None:
        return None, None
    lm = np.stack(lm); T = len(frames_gray); out, pts = [], []
    for i, frame in enumerate(frames_gray):
        m = min(window_margin // 2, i, T - 1 - i)
        sm = lm[i - m:i + m + 1].mean(0); sm += lm[i].mean(0) - sm.mean(0)
        M = cv2.estimateAffinePartial2D(sm[list(STABLE)], STABLE_REF, method=cv2.LMEDS)[0]
        if M is None:
            M = cv2.estimateAffinePartial2D(sm[list(STABLE)], STABLE_REF)[0]
        warped = cv2.warpAffine(frame, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        tl = sm @ M[:, :2].T + M[:, 2]
        cx, cy = tl[48:68].mean(0); h = crop // 2
        x0 = int(round(np.clip(cx - h, 0, 256 - crop))); y0 = int(round(np.clip(cy - h, 0, 256 - crop)))
        out.append(warped[y0:y0 + crop, x0:x0 + crop])
        pts.append(lm[i] @ M[:, :2].T + M[:, 2] - [x0, y0])
    return np.stack(out), np.stack(pts).astype(np.float32)


def video_to_crops(path, height=720, native=False):
    from hush.landmarks import FaceLandmarks68
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fl = FaceLandmarks68(video_mode=True); grays, lms, ts = [], [], []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if height and f.shape[0] != height:
            f = cv2.resize(f, (round(f.shape[1] * height / f.shape[0]), height), interpolation=cv2.INTER_AREA)
        t = i / fps; i += 1
        xy, _ = fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), t * 1000)
        grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)); lms.append(xy); ts.append(t)
    fl.close()
    if len(grays) < 10 or sum(l is not None for l in lms) < 0.8 * len(lms):
        return None, None
    if native:                                   # every camera frame, at the camera's own frame rate
        c, p = crops_and_landmarks(grays, lms)
        return c, p, fps
    sel = resample_to_25fps(ts)
    return crops_and_landmarks([grays[k] for k in sel], [lms[k] for k in sel])


# ---------------------------------------------------------------- landmark-driven attenuation (simulation)
MOVING = list(range(48, 68)) + list(range(4, 13))            # lips, and the jaw line below the mouth
FIXED = list(range(27, 36))                                   # nose
_BORDER = np.array([[x, y] for x in (0, 48, 95) for y in (0, 30)] + [[0, 60], [95, 60]], np.float32)


def lm_attenuate(crops, pts, beta):
    """Scale lip and jaw landmark displacement from the clip's mean shape by beta, with a TPS image warp.
    Head pose is already removed by the crop alignment, so the mean shape is the clip's average mouth."""
    from scipy.interpolate import RBFInterpolator
    H, W = crops.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); grid = np.stack([xx.ravel(), yy.ravel()], 1)
    mean = pts.mean(0)
    out = np.empty_like(crops)
    for t in range(len(crops)):
        src = pts[t]
        dst = src.copy()
        dst[MOVING] = mean[MOVING] + beta * (src[MOVING] - mean[MOVING])
        keep = [k for k in MOVING + FIXED if -20 <= dst[k, 0] < W + 20 and -20 <= dst[k, 1] < H + 20]
        d = np.vstack([dst[keep], _BORDER]); s = np.vstack([src[keep], _BORDER])
        back = RBFInterpolator(d, s - d, kernel='thin_plate_spline', smoothing=0.5)(grid)   # output pixel -> source offset
        m = (grid + back).astype(np.float32)
        out[t] = cv2.remap(crops[t], m[:, 0].reshape(H, W), m[:, 1].reshape(H, W), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def lip_stats(pts):
    """Landmark truth for the amplitude estimator: RMS lip displacement from the mean shape (crop pixels), and
    mean mouth opening (inner lips)."""
    d = pts[:, 48:68] - pts[:, 48:68].mean(0)
    return float(np.sqrt((d ** 2).sum(-1).mean())), float(np.linalg.norm(pts[:, 62] - pts[:, 66], axis=1).mean())


def save_set(name, items):
    """items: list of (crops, pts, label, meta)"""
    d = {}
    for i, (c, p, _, _) in enumerate(items):
        d[f'v{i}'] = c; d[f'lm{i}'] = p
    np.savez(f'{OUT}/{name}.npz', labels=np.array([x[2] for x in items]), meta=np.array([json.dumps(x[3]) for x in items]), **d)
    print('saved', name, len(items))


SPLITS = '/home/user/data/selfadapt/splits'      # frozen canonical MEAD splits (keys pool, test, text)


def build_mead_native():
    """The 150 canonical MEAD test clips with every 30 fps camera frame kept (mead30), and the same clips at 25 fps
    by nearest-frame picking as the app does (mead), both with landmarks."""
    items, items25 = [], []
    for actor in ('M007', 'W040', 'M005'):
        sp = json.load(open(f'{SPLITS}/{actor}.json'))
        for k in sp['test']:
            c, p, fps = (video_to_crops(f'/home/user/data/mead/{actor}/{k}.mp4', native=True) + (None,))[:3]
            if c is not None:
                items.append((c, p, sp['text'][k], dict(actor=actor, clip=k, fps=fps)))
                sel = resample_to_25fps([i / fps for i in range(len(c))])
                items25.append((c[sel], p[sel], sp['text'][k], dict(actor=actor, clip=k)))
            print(actor, k, None if c is None else (len(c), fps), flush=True)
        save_set('mead30', items); save_set('mead', items25)


GRID = dict(verb=dict(b='BIN', l='LAY', p='PLACE', s='SET'), color=dict(b='BLUE', g='GREEN', r='RED', w='WHITE'),
            prep=dict(a='AT', b='BY', i='IN', w='WITH'), digit=dict(zip('z123456789', 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split())),
            adv=dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON'))


def grid_text(code):
    v, c, p, l, d, a = code
    return ' '.join([GRID['verb'][v], GRID['color'][c], GRID['prep'][p], l.upper(), GRID['digit'][d], GRID['adv'][a]])


def build_lombard(n_spk=12, per=20, src='/home/user/data/lombardgrid/front.zip'):
    """Per speaker, `per` plain and `per` Lombard utterances (front camera). Files: s2_l_bbim3a.mov etc."""
    z = zipfile.ZipFile(src)
    names = sorted(n for n in z.namelist() if re.search(r's\d+_[lp]_\w{6}\.(mov|mp4|avi)$', n))
    by = {}
    for n in names:
        s, cond, code = re.search(r'(s\d+)_([lp])_(\w{6})\.', n).groups()
        by.setdefault(s, {}).setdefault(cond, []).append((n, code))
    spk = sorted(by, key=lambda s: int(s[1:]))[:n_spk]
    tmp = '/home/user/data/lombardgrid/tmp'; os.makedirs(tmp, exist_ok=True)
    sets = dict(p=[], l=[])
    for s in spk:
        for cond in 'pl':
            for n, code in by[s].get(cond, [])[:per]:
                f = os.path.join(tmp, 'clip' + os.path.splitext(n)[1])
                open(f, 'wb').write(z.read(n))
                c, p = video_to_crops(f, height=None)
                if c is not None:
                    sets[cond].append((c, p, grid_text(code), dict(spk=s, code=code)))
                print(s, cond, code, None if c is None else len(c), flush=True)
        save_set('lombard_plain', sets['p']); save_set('lombard_lombard', sets['l'])


def build_att(name, beta):
    z = np.load(f'{OUT}/{name}.npz', allow_pickle=True)
    items = []
    for i in range(len(z['labels'])):
        items.append((lm_attenuate(z[f'v{i}'], z[f'lm{i}'], beta), z[f'lm{i}'], str(z['labels'][i]), json.loads(str(z['meta'][i]))))
    save_set(f'{name}_att{beta:g}', items)


if __name__ == '__main__':
    if sys.argv[1] in ('mead', 'mead30'): build_mead_native()
    elif sys.argv[1] == 'lombard': build_lombard(*(int(x) for x in sys.argv[2:]))
    elif sys.argv[1] == 'att': build_att(sys.argv[2], float(sys.argv[3]))
