"""Lip colour, lip gap and Hush's encoder features around one spelled letter (Lombard Grid), for eval/r7_signal_blood.py.

  python eval/r7_signal_prep.py --procs 4       # clips with the letters B P D T E M; resumable; writes /home/user/data/r7sig/lomb/<clip>.npz
"""
import argparse, glob, json, os, subprocess, sys, time, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
SRC, OUT = '/home/user/data/lombard', '/home/user/data/r7sig/lomb'
OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
SKIN = [[205, 50, 187], [425, 280, 411], [199, 208, 428], [83, 18, 313, 200]]          # cheeks, chin, below the lip


def clips():
    ok = set(); z = zipfile.ZipFile(f'{SRC}/lombardgrid_json.zip')
    for n in z.namelist():
        if n.endswith('.json'):
            ok |= {f"{x['SPKR']}_{x['COND']}_{x['UTTERANCE']}" for x in json.loads(z.read(n)) if x['STATUS'] == 'CORRECT'}
    return sorted(c for c in ok if c.split('_')[2][3] in 'bpdtem')


def linear(rgb):
    x = rgb.astype(np.float32) / 255; return np.where(x <= .081, x / 4.5, ((x + .099) / 1.099) ** (1 / .45))       # BT.709 back to light


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--part', type=int, default=-1); a = ap.parse_args()
    if a.part < 0:
        ps = [subprocess.Popen([sys.executable, __file__, '--procs', str(a.procs), '--part', str(i)]) for i in range(a.procs)]
        sys.exit(max(p.wait() for p in ps))
    import cv2, mediapipe as mp, torch
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    from eval.e2e_cremad import read_video
    from hush.landmarks import DEFAULT_MODEL, MP_TO_68
    from hush.roi import mouth_crops, resample_to_25fps
    from hush.recognizer import Recognizer
    from eval.selfadapt_lib import _mmap_load
    _mmap_load(); torch.set_num_threads(1); cv2.setNumThreads(1); rec = Recognizer(beam=5); os.makedirs(OUT, exist_ok=True)
    al = zipfile.ZipFile(f'{SRC}/lombardgrid_alignment.zip'); have = set(al.namelist()); t0 = time.time(); n = 0
    for c in clips()[a.part::a.procs]:
        f, an = f'{OUT}/{c}.npz', f'lombardgrid/alignment/{c}.json'
        if os.path.exists(f) or an not in have: continue
        fr, fps = read_video(f'{SRC}/front/lombardgrid/front/{c}.mov')
        if len(fr) < 20: continue
        lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=DEFAULT_MODEL), running_mode=vision.RunningMode.VIDEO))
        pts = []
        for i, x in enumerate(fr):
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(x[:, :, ::-1])), int(i * 1000 / fps))
            pts.append(np.array([[p.x * x.shape[1], p.y * x.shape[0]] for p in r.face_landmarks[0]][:478]) if r.face_landmarks else None)
        lm.close()
        if any(p is None for p in pts): continue
        col = np.zeros((len(fr), 3, 3), np.float32); gap = np.zeros((len(fr), 3), np.float32)       # upper lip, lower lip, skin: mean linear R G B
        for i, (x, p) in enumerate(zip(fr, pts)):
            q = np.round(p * 8).astype(np.int32); h, w = x.shape[:2]; L = linear(x[:, :, ::-1])
            def mask(ids): m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [q[ids]], 1, shift=3); return m
            ring = cv2.erode(mask(OUTER) * (1 - mask(INNER)), np.ones((3, 3), np.uint8)); mid = (p[78, 1] + p[308, 1]) / 2; yy = np.arange(h)[:, None]
            sk = np.clip(sum(mask(s) for s in SKIN), 0, 1)
            for k, m in enumerate((ring * (yy < mid), ring * (yy >= mid), sk)):
                s = L[m > 0]; lum = s.sum(1); s = s[(lum > np.percentile(lum, 10)) & (lum < np.percentile(lum, 90))] if len(s) > 10 else s     # without shine and shadow
                col[i, k] = s.mean(0) if len(s) else np.nan
            eye = np.linalg.norm(p[[33, 133]].mean(0) - p[[362, 263]].mean(0)); gap[i] = np.linalg.norm(p[13] - p[14]) / eye, np.linalg.norm(p[61] - p[291]) / eye, np.linalg.norm(p[0] - p[17]) / eye
        ts = np.arange(len(fr)) / fps; sel = resample_to_25fps(ts); gr = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in fr]
        crop = mouth_crops([gr[i] for i in sel], [pts[i][MP_TO_68] for i in sel])
        if crop is None or len(crop) != len(sel): continue
        with torch.no_grad(): e = rec.encode(crop)
        ph = json.loads(al.read(an))[c]
        np.savez(f, col=col, gap=gap, fps=fps, sel=np.array(sel), enc=(e[0] if isinstance(e, tuple) else e).numpy().astype(np.float16), ph=np.array([x['phone'] for x in ph]), at=np.array([[x['offset'], x['duration']] for x in ph]))
        n += 1
        if n % 25 == 0: print(a.part, n, f'{(time.time() - t0) / n:.2f} s each', flush=True)


if __name__ == '__main__': main()
