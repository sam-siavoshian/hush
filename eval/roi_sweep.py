"""Run named input-pipeline variants over raw-video clips and record, per (clip, variant), the reference's loss under
the main model (fast proxy) and optionally the beam-search result. Resumable (jsonl).

  python eval/roi_sweep.py --set mead_tune --n 60 --group crop --decode 0
A variant is a dict: src ('mp' | 'fan' | 'fanfix' | 'reg'), crop kwargs for roi_common.crops_from, fps options
(cam_fps, resample), res (image downscale factor), post (intensity normalisation)."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from eval.roi_common import *
from hush.roi import resample_to_25fps

V = {'base': {}}
G = {'base': ['base']}


def group(name, variants):
    V.update(variants); G[name] = ['base'] + list(variants)


group('crop', {**{f'zoom{z}': dict(zoom=z) for z in (0.85, 0.92, 1.08, 1.16)},
               **{f'dy{d}': dict(dy=d) for d in (-8, -4, 4, 8)},
               **{f'dx{d}': dict(dx=d) for d in (-4, 4)},
               **{f'win{w}': dict(window=w) for w in (0, 4, 24, 50)},
               'subpixel': dict(subpixel=True), 'cubic': dict(subpixel=True, interp=cv2.INTER_CUBIC),
               'area': dict(subpixel=True, interp=cv2.INTER_AREA),
               'nosmooth_recentre': dict(smooth='mean'), 'lsq': dict(robust=False),
               'norm': dict(post='norm'), 'eq': dict(post='clahe'), 'aa': dict(aa=0.8)})
group('hi', {'hi': dict(height=1080), 'hi_aa': dict(height=1080, aa=0.8), 'lo540': dict(res=0.75), 'lo540_aa': dict(res=0.75, aa=0.8, lmfix=True)})
group('pose', {'sy0.87': dict(zy=0.87), 'sy0.94': dict(zy=0.94), 'sx0.87': dict(zx=0.87), 'sy1.1': dict(zy=1.1), 'tsharp': dict(tsharp=0.3), 'sharp': dict(post='sharp'), 'sharp0.3': dict(post='sharp', amount=0.3), 'sharp1.2': dict(post='sharp', amount=1.2), 'sharp_s2': dict(post='sharp', sigma=2.0),
               'soft': dict(post='sharp', amount=-0.4)})
group('fan', {'fanfix': dict(src='fanfix'), 'reg': dict(src='reg')})
group('fps', {'blend': dict(resample='blend'),
              **{f'cam{f}_{r}': dict(cam_fps=f, resample=r) for f in (20, 15, 10) for r in ('nearest', 'blend')},
              'cam30jit_nearest': dict(cam_fps=30, jitter=0.35, resample='nearest'),
              'cam30jit_blend': dict(cam_fps=30, jitter=0.35, resample='blend'),
              'blur2': dict(blur=2), 'asis30': dict(resample='asis'), 'cam20_asis': dict(cam_fps=20, resample='asis'), 'flow': dict(resample='flow'), 'cropblend': dict(resample='cropblend'),
              **{f'cam{f}_flow': dict(cam_fps=f, resample='flow') for f in (24, 20, 15, 10)}, 'cam24_nearest': dict(cam_fps=24, resample='nearest'), 'cam15_asis': dict(cam_fps=15, resample='asis')})
group('res', {**{f'res{s}': dict(res=s) for s in (0.75, 0.5, 0.375, 0.25, 0.1875, 0.125)},
              **{f'res{s}_lmfix': dict(res=s, lmfix=True) for s in (0.5, 0.25)}})


def landmarks68(key, cfg, n_frames):
    """(n_frames,68,2) in read_frames() pixels for the chosen source."""
    c = mp_cache(key); lm = lm68_mp(c).astype(np.float64)
    src = cfg.get('src', 'mp')
    if src == 'mp':
        return lm
    if src == 'reg':
        from eval.roi_reg import apply_reg
        return apply_reg(c['lm'].astype(np.float64))
    f = fan_cache(key)
    if f is None:
        return None
    ok = ~np.isnan(f['lm']).any((1, 2)); sel = f['sel'][ok]
    if ok.sum() < 2:
        return None
    if src == 'fanfix':  # MediaPipe + the (slowly varying) FAN-minus-MediaPipe offset, interpolated between FAN frames
        d = f['lm'][ok] - lm[sel]
        out = lm.copy(); x = np.arange(n_frames)
        for p in range(68):
            for a in range(2):
                out[:, p, a] += np.interp(x, sel, d[:, p, a])
        return out
    raise ValueError(src)


def load_roi(key, path, height=720):
    """Gray frames cut down to the region around the mouth (memory: the machine is shared), the offset of that
    region, fps. Landmarks come from the 720p MediaPipe cache and are scaled when height differs."""
    c = mp_cache(key); lm = lm68_mp(c).astype(np.float64) * (height / 720 if c['size'][1] >= 720 else 1.0)
    ok = ~np.isnan(lm).any((1, 2))
    if not ok.any():
        return None
    iod = np.nanmedian(np.linalg.norm(lm[ok, 36:42].mean(1) - lm[ok, 42:48].mean(1), axis=1))
    m = lm[ok, 48:68].mean(1)
    x0, y0 = np.floor(m.min(0) - 1.7 * iod).astype(int); x1, y1 = np.ceil(m.max(0) + 1.7 * iod).astype(int)
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); out = []
    while True:
        ok_, f = cap.read()
        if not ok_:
            break
        if f.shape[0] > height:
            f = cv2.resize(f, (round(f.shape[1] * height / f.shape[0]), height), interpolation=cv2.INTER_AREA)
        if not out:
            x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, f.shape[1]), min(y1, f.shape[0])
        out.append(cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
    return dict(gray=out, off=np.array([x0, y0], np.float64), fps=fps, scale=height / 720 if c['size'][1] >= 720 else 1.0)


def make_crops(key, path, cfg, roi=None):
    R = load_roi(key, path, cfg['height']) if cfg.get('height') else (roi or load_roi(key, path))
    if R is None:
        return None
    fr, fps = R['gray'], R['fps']
    lm = landmarks68(key, cfg, len(fr))
    if lm is None:
        return None
    lm = lm * R['scale'] - R['off']
    ts = np.arange(len(fr)) / fps
    idx = np.arange(len(fr))
    cam = cfg.get('cam_fps')
    import zlib; rng = np.random.default_rng(zlib.crc32(key.encode()))
    if cam:  # a camera that delivers `cam` fps (e.g. dim light halves the rate): keep the nearest native frames
        t_cam = np.arange(0, ts[-1] + 1e-9, 1 / cam)
        if cfg.get('jitter'):  # dropped frames
            t_cam = t_cam[rng.random(len(t_cam)) > cfg['jitter']]
            t_cam = np.union1d(t_cam, [0.0])
        idx = np.unique(np.abs(ts[None] - t_cam[:, None]).argmin(1))
    ts, lm = ts[idx], lm[idx]
    gray = [fr[i] if fr[i].ndim == 2 else cv2.cvtColor(fr[i], cv2.COLOR_BGR2GRAY) for i in idx]
    if cfg.get('blur'):  # longer exposure: average each frame with the previous one
        gray = [gray[0]] + [((gray[i].astype(np.uint16) + gray[i - 1]) // 2).astype(np.uint8) for i in range(1, len(gray))]
    if cfg.get('tsharp'):  # temporal unsharp mask: undo some exposure blur
        a = cfg['tsharp']; g = [x.astype(np.float32) for x in gray]
        gray = [g[0].astype(np.uint8)] + [np.clip(g[i] + a * (g[i] - 0.5 * (g[i - 1] + g[i + 1])), 0, 255).astype(np.uint8) for i in range(1, len(g) - 1)] + [g[-1].astype(np.uint8)]
    res = cfg.get('res')
    if res:
        if cfg.get('lmfix'):  # landmarks from the full-size image, only the pixels are low resolution
            lm = lm * res
        else:
            lm = mp_lowres(key, path, res)[idx] - R['off'] * res
        gray = [cv2.resize(g, None, fx=res, fy=res, interpolation=cv2.INTER_AREA) for g in gray]
    mode = cfg.get('resample', 'nearest')
    if mode == 'asis':
        g2, l2 = gray, lm
    elif mode == 'nearest':
        sel = resample_to_25fps(ts); g2 = [gray[i] for i in sel]; l2 = lm[sel]
    elif mode == 'blend':  # linear interpolation in time of pixels and landmarks at each 25 fps tick
        ticks = np.arange(int(np.floor((ts[-1] - ts[0]) * 25)) + 1) / 25 + ts[0]
        j = np.clip(np.searchsorted(ts, ticks, side='right') - 1, 0, len(ts) - 2)
        w = np.clip((ticks - ts[j]) / (ts[j + 1] - ts[j]), 0, 1)
        g2 = [cv2.addWeighted(gray[a], 1 - b, gray[a + 1], b, 0) if 0.02 < b < 0.98 else gray[a + int(b >= 0.5)] for a, b in zip(j, w)]
        l2 = lm[j] * (1 - w)[:, None, None] + lm[j + 1] * w[:, None, None]
    if mode in ('flow', 'cropblend'):
        # crop every camera frame first (smoothing window kept at ~0.5 s), then synthesise the 25 fps ticks in crop
        # space: 'flow' moves pixels along the optical flow between the two neighbouring crops (no ghosting)
        src_fps = (len(ts) - 1) / (ts[-1] - ts[0])
        kw = {k: v for k, v in cfg.items() if k in ('zoom', 'dx', 'dy', 'aa')}
        c0 = crops_from(gray, lm, window=max(2, int(round(12 * src_fps / 25))), **kw)
        if c0 is None:
            return None
        return time_interp(c0, ts, flow=(mode == 'flow'))
    kw = {k: v for k, v in cfg.items() if k in ('window', 'zoom', 'dx', 'dy', 'stable', 'smooth', 'interp', 'subpixel', 'robust', 'aa', 'zx', 'zy')}
    c = crops_from(g2, l2, **kw)
    if c is None:
        return None
    post = cfg.get('post')
    if post == 'norm':  # per-clip gain/offset to the training set's mean and spread (0.421, 0.165)
        x = c[:, 4:92, 4:92].astype(np.float32)
        c = np.clip((c.astype(np.float32) - x.mean()) / (x.std() + 1e-6) * (0.165 * 255) + 0.421 * 255, 0, 255).astype(np.uint8)
    elif post == 'sharp':
        a_ = cfg.get('amount', 0.6); sg = cfg.get('sigma', 1.0)
        c = np.stack([np.clip((1 + a_) * f.astype(np.float32) - a_ * cv2.GaussianBlur(f, (0, 0), sg), 0, 255).astype(np.uint8) for f in c])
    elif post == 'clahe':
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)); c = np.stack([cl.apply(f) for f in c])
    return c


def time_interp(crops, ts, fps=25.0, flow=True):
    """(N,96,96) crops at times ts -> crops at the 25 fps ticks. A tick within 15% of a frame takes that frame."""
    ts = np.asarray(ts, np.float64) - ts[0]
    ticks = np.arange(int(np.floor(ts[-1] * fps)) + 1) / fps
    j = np.clip(np.searchsorted(ts, ticks, side='right') - 1, 0, len(ts) - 2)
    w = np.clip((ticks - ts[j]) / (ts[j + 1] - ts[j]), 0, 1)
    gx, gy = np.meshgrid(np.arange(96, dtype=np.float32), np.arange(96, dtype=np.float32))
    cache, out = {}, []
    for a, b in zip(j, w):
        b = np.float32(b)
        if b < 0.15 or b > 0.85:
            out.append(crops[a + int(b > 0.5)]); continue
        if not flow:
            out.append(cv2.addWeighted(crops[a], float(1 - b), crops[a + 1], float(b), 0)); continue
        if a not in cache:
            cache = {a: (cv2.calcOpticalFlowFarneback(crops[a], crops[a + 1], None, 0.5, 3, 13, 3, 5, 1.1, 0),
                         cv2.calcOpticalFlowFarneback(crops[a + 1], crops[a], None, 0.5, 3, 13, 3, 5, 1.1, 0))}
        f01, f10 = cache[a]
        # backward warping with the flow taken at the target pixel (small-motion approximation)
        A = cv2.remap(crops[a], gx - b * f01[..., 0], gy - b * f01[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        B = cv2.remap(crops[a + 1], gx - (1 - b) * f10[..., 0], gy - (1 - b) * f10[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(cv2.addWeighted(A, float(1 - b), B, float(b), 0))
    return np.stack(out)


def mp_lowres(key, path, res):
    """MediaPipe 478->68 landmarks tracked on the downscaled frames themselves (cached), in downscaled pixels."""
    p = f'{CACHE}/mp/{key}_res{res}.npy'
    if os.path.exists(p):
        return np.load(p)
    import mediapipe as mp
    from hush.landmarks import FaceLandmarks68, MP_TO_68
    fr, _ = read_frames(path)
    fl = FaceLandmarks68(video_mode=True); out = np.full((len(fr), 68, 2), np.nan)
    for i, f in enumerate(fr):
        f = cv2.resize(f, None, fx=res, fy=res, interpolation=cv2.INTER_AREA)
        xy, _ = fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), i * 34)
        if xy is not None:
            out[i] = xy
    fl.close(); np.save(p, out)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--set', default='mead_tune'); ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--offset', type=int, default=0); ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--group', default='crop'); ap.add_argument('--variants', default=''); ap.add_argument('--decode', type=int, default=0)
    ap.add_argument('--beam', type=int, default=10); ap.add_argument('--out', default='')
    a = ap.parse_args()
    names = a.variants.split(',') if a.variants else G[a.group]
    out = a.out or f'{CACHE}/sweep_{a.set}.jsonl'
    done = {}
    if os.path.exists(out):
        for r in map(json.loads, open(out)):
            if not a.decode or 'hyp' in r or r.get('fail'):
                done[(r['key'], r['v'])] = 1
    S = Scorer(beam=a.beam)
    for key, path, ref in clip_list(a.set)[a.offset::a.stride][:a.n]:
        todo = [v for v in names if (key, v) not in done]
        if not todo:
            continue
        frames = load_roi(key, path)
        for v in todo:
            if V[v].get('src') in ('fan', 'fanfix') and fan_cache(key) is None:
                continue  # not cached yet: try again on a later run
            c = make_crops(key, path, V[v], frames)
            r = dict(key=key, v=v)
            if c is None or len(c) < 8:
                r['fail'] = 1
            else:
                r.update(S.run(c, ref, decode=bool(a.decode)), T=len(c))
            with open(out, 'a') as f:
                f.write(json.dumps(r) + '\n')
        del frames; trim()
        print(key, flush=True)
