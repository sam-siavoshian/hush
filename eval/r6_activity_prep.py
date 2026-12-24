"""Mouth-activity detector, step 1: per video, everything a live detector could see, and the sound that labels it.

For every camera frame: 68 landmarks and 52 blendshapes (hush.landmarks, exactly the tracker the app runs). For every
25 fps tick: the 96x96 mouth crop the lip model reads (hush.roi). From the sound track: 16 kHz mono, for labels only.
No sound ever reaches a detector input.

  python eval/r6_activity_prep.py cremad15|cremad|nasa|lombard [workers]     (resumable)
Output: /home/user/data/r6act/<set>/<key>.npz  lm (T,68,2) f32 px, nan = no face; bs (T,52) f16; fps; size
        /home/user/data/r6act/<set>/<key>.npy  crops (T25,96,96) u8 (zeros where no face)
        /home/user/data/r6act/<set>/<key>.s16  sound
"""
import os, sys, glob, random, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('GLOG_minloglevel', '3')
import numpy as np, cv2

D = '/home/user/data'; OUT = f'{D}/r6act'
SP15 = '1001 1005 1011 1015 1020 1026 1033 1040 1048 1055 1062 1070 1078 1085 1091'.split()
CHUNK = 300   # camera frames held at once


def items(which):
    if which.startswith('cremad'):
        fs = sorted(glob.glob(f'{D}/cremad_all/*.flv'))
        test = [f for f in fs if os.path.basename(f)[:4] in SP15 and 'NEU_XX' in f]
        rest = [f for f in fs if f not in set(test)]
        random.Random(0).shuffle(rest)
        return test if which == 'cremad15' else rest
    if which == 'nasa':
        return sorted(glob.glob(f'{D}/nasa/*.mp4'))
    if which == 'fosdem':   # the frozen detector's fresh test (r6_activity_fresh.py)
        return sorted(glob.glob(f'{D}/fosdem/v/*.mp4'))
    return sorted(glob.glob(f'{D}/lombard/front/**/*.mov', recursive=True))




def one(job):
    which, f = job; cv2.setNumThreads(1)
    from hush.landmarks import FaceLandmarks68
    from hush.roi import crop_mouth, smoothed_landmarks, interpolate
    sub = 'cremad' if which.startswith('cremad') else which
    key = os.path.splitext(os.path.basename(f))[0]; out = f'{OUT}/{sub}/{key}'
    if os.path.exists(out + '.npz'):
        return
    cap = cv2.VideoCapture(f); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fl = FaceLandmarks68(); names = None; lms, bss, crops, bg = [], [], [], []; size = None
    buf = {}; done = 0; i = 0; end = False

    def flush(last):
        """Crops of the ticks whose +-6 tick neighbourhood is known. Same arithmetic as hush.roi.mouth_crops, on a
        window; a stretch without a face for more than a second gives zeros."""
        nonlocal done
        total = int(np.floor((len(lms) - 1) / fps * 25)) + 1 if lms else 0
        ready = total if last else total - 8
        while done < ready:
            lo, hi = max(0, done - 25), min(total, done + 25 + 1)
            idx = [min(len(lms) - 1, int(round(k / 25 * fps))) for k in range(lo, hi)]
            w = [lms[j] for j in idx]; c = done - lo
            near = [k for k, l in enumerate(w) if l is not None and abs(k - c) <= 12]
            crop = np.zeros((96, 96), np.uint8)
            if near:
                L = np.stack(interpolate(w))
                try:
                    crop = crop_mouth(buf[idx[c]], smoothed_landmarks(L, c, 12, len(w)))
                except Exception:
                    pass
            crops.append(crop); done += 1
        keep = int((done - 2) / 25 * fps) - 1
        for j in [j for j in buf if j < keep]:
            del buf[j]

    while True:
        ok, x = cap.read()
        if not ok:
            break
        if x.shape[0] > 720:
            x = cv2.resize(x, (round(x.shape[1] * 720 / x.shape[0]), 720), interpolation=cv2.INTER_AREA)
        size = x.shape[1], x.shape[0]
        lm, bs = fl.track(cv2.cvtColor(x, cv2.COLOR_BGR2RGB), i / fps * 1000)
        if bs and names is None:
            names = sorted(bs)
        lms.append(lm); bss.append([bs[n] for n in names] if bs else [np.nan] * 52)
        buf[i] = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY); bg.append(cv2.resize(buf[i], (32, 18), interpolation=cv2.INTER_AREA)); i += 1
        if i % CHUNK == 0:
            flush(False)
    fl.close()
    if not lms:
        print('EMPTY', key, flush=True); return
    flush(True)
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', f, '-ac', '1', '-ar', '16000', '-f', 's16le', out + '.s16'])
    np.save(out + '.npy', np.stack(crops))
    lm = np.stack([np.full((68, 2), np.nan) if l is None else l for l in lms]).astype(np.float32)
    np.savez(out + '.tmp.npz', lm=lm, bs=np.array([b if len(b) == 52 else [np.nan] * 52 for b in bss], np.float16), fps=fps,
             size=np.array(size), **(dict(bg=np.stack(bg)) if which == 'fosdem' else {}), names=np.array(names or []))
    os.replace(out + '.tmp.npz', out + '.npz')
    return key


if __name__ == '__main__':
    import multiprocessing as mp
    which = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    os.makedirs(f"{OUT}/{'cremad' if which.startswith('cremad') else which}", exist_ok=True)
    js = [(which, f) for f in items(which)]
    if len(sys.argv) > 3:
        js = js[:int(sys.argv[3])]
    with mp.get_context('spawn').Pool(nw) as p:
        for n, k in enumerate(p.imap_unordered(one, js)):
            if n % 100 == 0:
                print(n, len(js), k, flush=True)
    print('done', len(js))
