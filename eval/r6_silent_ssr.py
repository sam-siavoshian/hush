"""SSR7000 (Kimura et al., LREC 2022): one native English speaker, 7,484 sentences, all SILENT, lip camera on a helmet.
Small copies published by the author: Zenodo 16934924 (deposit says CC BY 4.0, the corpus page CC BY-NC 4.0: treat as
non-commercial, nothing derived from it goes in this repository). Each frame of proxies/lip is a composite: ultrasound
on top, the lip camera (640x480 squeezed to 128x64) below. No transcripts are in the deposit."""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
ROOT = '/home/user/data/ssr7000/proxies_dataset_v1/proxies/lip'


def frames(path):
    cap = cv2.VideoCapture(path); out = []
    while True:
        ok, f = cap.read()
        if not ok: return np.stack(out) if out else None
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[64:])


def mouth_centre(fr):
    """Mouth centre (x, y in 128x64) from the darkest horizontal line of the clip's median frame: the lip seam."""
    m = cv2.GaussianBlur(np.median(fr[::4], 0).astype(np.float32), (0, 0), 1.5); m = m[14:54, 20:108]
    bg = cv2.GaussianBlur(m, (0, 0), 9); d = np.clip(bg - m, 0, None); d[d < np.percentile(d, 92)] = 0
    ys, xs = np.mgrid[14:54, 20:108]; w = d / d.sum()
    return float((xs * w).sum()), float((ys * w).sum())


def active(fr, pad=9):
    """First and last frame with lip movement (idle lead-in and tail are part of the recordings), plus 0.15 s."""
    m = np.abs(np.diff(fr[:, 14:60, 16:112].astype(np.float32), axis=0)).mean((1, 2)); m[:4] = m[4:].min() if len(m) > 8 else 0
    m = np.convolve(m, np.ones(9) / 9, 'same'); lo, hi = np.percentile(m, 5), np.percentile(m, 90); k = np.nonzero(m > lo + 0.25 * (hi - lo))[0]
    return max(0, k[0] - pad), min(len(fr), k[-1] + 1 + pad)


def crops(path, mouth=0.31, speed=1.0, border=cv2.BORDER_REPLICATE, trim=0, norm=0):
    """mouth: pixels of the 96x96 crop per source pixel in x is `mouth`*2 (0.31 -> a 65 px mouth becomes 40 px, as in training).
    speed: frames of the file played per 1/25 s, times 30 / 25."""
    fr = frames(path)
    if fr is None: return None
    if trim: a, b = active(fr); fr = fr[a:b]
    if norm:                                                          # grey level and contrast of ordinary webcam crops
        x = fr[:, 14:60, 16:112].astype(np.float32); fr = np.clip((fr - x.mean()) / (x.std() + 1e-3) * 38 + 115, 0, 255).astype(np.uint8)
    cx, cy = mouth_centre(fr); sx = 2 * mouth; sy = sx * 1.5          # 640->128 is 1/5, 480->64 is 1/7.5
    M = np.array([[sx, 0, 48 - sx * cx], [0, sy, 48 - sy * cy]], np.float32)
    n = int(len(fr) / 30 / speed * 25); idx = np.clip(np.round(np.arange(n) * 30 * speed / 25).astype(int), 0, len(fr) - 1)
    return np.stack([cv2.warpAffine(f, M, (96, 96), flags=cv2.INTER_AREA if sx < 1 else cv2.INTER_LINEAR, borderMode=border) for f in fr[idx]])


if __name__ == '__main__':
    import torch, time
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from hush.quality import confidence
    torch.set_num_threads(3); rec = Recognizer(device='cpu', beam=10, second_model=SECOND_MODEL, quantize=True)
    for i in sys.argv[1].split(','):
        for sp in (1.0, 2.0):
            for mo in (0.31, 0.40):
                c = crops(f'{ROOT}/wsj-test/wsj-test-{i}.mp4', mo, sp); t = time.time(); h = rec(c, nbest=1)[0]
                print(i, f'speed {sp} mouth {mo} frames {len(c)} conf {confidence(h):.2f} {time.time()-t:.0f}s', h['text'], flush=True)
                if i == sys.argv[1].split(',')[0]: cv2.imwrite(f'/tmp/look/ssr_{sp}_{mo}.png', np.concatenate(list(c[::len(c) // 10][:10]), 1))
