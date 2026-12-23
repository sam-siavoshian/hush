"""Around every good probe (one face, mouth >= 25 px, truly distinct frames) fetch 32 s of the original file, track the
face on every frame and keep: full-rate 96x96 mouth crops, landmarks, and the sound (16 kHz). No video is stored.
  python eval/r6_frames_windows.py --procs 5            (resumes; run again while the probe goes on)
"""
import argparse, json, os, sys, subprocess, hashlib, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
cv2.setNumThreads(1)
D = '/home/user/data/fps'; W, H = 1280, 720; HALF = 16.0
RATE = 60000 / 1001


def good_points(path=f'{D}/meta/probe.jsonl'):
    seen = set()
    for l in open(path):
        r = json.loads(l)
        for p in r['p']:
            if p.get('faces') == 1 and p['mouth'] >= 25 and (p.get('distinct') or 0) >= .5:
                k = hashlib.md5(f"{r['id']}@{p['t']}".encode()).hexdigest()[:12]
                if k not in seen:
                    seen.add(k); yield dict(k=k, id=r['id'], url=r['url'], t=p['t'], secs=r['secs'], distinct=p['distinct'], mouth=p['mouth'])


def full_rate_crops(frames, lm, half):
    """hush.roi.mouth_crops with the landmark window given in frames (+-0.24 s at any rate)."""
    from hush.roi import crop_mouth, smoothed_landmarks
    return np.stack([crop_mouth(f, smoothed_landmarks(lm, i, 2 * half, len(frames))) for i, f in enumerate(frames)])


def work(p):
    out = f"{D}/win/{p['k']}"
    if os.path.exists(out + '.json'): return p['k'], 'done'
    try:
        from hush.landmarks import FaceLandmarks68
        from hush.roi import mouth_crops, resample_to_25fps
        s = max(0.0, p['t'] + .5 - HALF); dur = 2 * HALF
        wav = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{s:.3f}', '-t', str(dur), '-i', p['url'], '-vn', '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True, timeout=180).stdout
        P = subprocess.Popen(['ffmpeg', '-v', 'error', '-threads', '2', '-ss', f'{s:.3f}', '-t', str(dur), '-i', p['url'], '-an', '-fps_mode', 'passthrough', '-vf', f'scale={W}:{H}:flags=area',
                              '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE, bufsize=W * H * 3)
        fl = FaceLandmarks68(); gray, lms, n = [], [], 0; box = (0, 0, W, H); segs = []; cur0 = 0; prev = None

        def close(a, b):
            """frames a..b-1 are one unbroken look at one face; the last two may lie after an unseen cut"""
            b -= 2
            if b - a >= 1.5 * RATE:
                L = np.stack(lms[a:b]) - np.array(box[:2], float); odd = [i for i in range(b - a) if (a + i) % 2 and 0 < i < b - a - 1]
                for i in odd: L[i] = .5 * (L[i - 1] + L[i + 1])
                G = gray[a:b]
                full = full_rate_crops(G, L, 14)
                rel = np.arange(b - a) / RATE
                app = {}
                for name, st in (('60', 1), ('30', 2)):   # what the app makes today of a 60 and a 30 fps camera
                    ix = np.arange(0, b - a, st); sel = ix[resample_to_25fps(rel[ix])]
                    app[name] = mouth_crops([G[i] for i in sel], [L[i] for i in sel])
                segs.append((a, b)); np.savez(f'{out}_{len(segs) - 1}.npz', full=full, box=np.array(box), app60=app['60'], app30=app['30'], lm=L.astype(np.float32), a=a, b=b)

        while True:
            buf = P.stdout.read(W * H * 3)
            if len(buf) < W * H * 3: break
            f = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            if n % 2 == 0:   # the tracker looks at every second frame; the others get the mean of their neighbours
                xy, _ = fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), int(n * 1000 / RATE))
            else: xy = lms[-1]
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            eye = None if xy is None else np.linalg.norm(xy[36:42].mean(0) - xy[42:48].mean(0))
            cut = xy is None or (prev is not None and (np.linalg.norm(xy.mean(0) - prev[0].mean(0)) > .35 * prev[1] or not .8 < eye / prev[1] < 1.25)
                                 or xy[:, 0].min() < box[0] or xy[:, 1].min() < box[1] or xy[:, 0].max() > box[2] or xy[:, 1].max() > box[3])
            if cut:
                close(cur0, n); cur0 = n if xy is not None else n + 1
                for i in range(len(gray)): gray[i] = None
                if xy is not None:   # keep only the surroundings of the face: half a face of margin on every side
                    (x0, y0), (x1, y1) = xy.min(0), xy.max(0); m = .5 * max(x1 - x0, y1 - y0)
                    box = tuple(int(v) for v in (max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)))
            lms.append(xy); gray.append(g[box[1]:box[3], box[0]:box[2]].copy()); prev = None if xy is None else (xy, eye); n += 1
        P.wait(); close(cur0, n); fl.close()
        np.save(out + '.wav.npy', np.frombuffer(wav, np.int16))
        json.dump(dict(p, start=s, frames=n, segs=segs, audio=len(wav) / 32000), open(out + '.json', 'w'))
        return p['k'], [round((b - a) / RATE, 1) for a, b in segs]
    except Exception as e:
        return p['k'], f'ERR {type(e).__name__} {str(e)[:100]}'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--n', type=int, default=0); a = ap.parse_args()
    os.makedirs(f'{D}/win', exist_ok=True)
    P = [p for p in good_points() if not os.path.exists(f"{D}/win/{p['k']}.json")]
    M = json.load(open(f'{D}/meta/nasa_meta.json')); P.sort(key=lambda p: '3840' in str(M[p['id']].get('Composite:ImageSize')))   # 4K is slow to decode: last
    if a.n: P = P[:a.n]
    print(len(P), 'windows', flush=True)
    with mp.get_context('spawn').Pool(a.procs, maxtasksperchild=6) as pool:
        for r in pool.imap_unordered(work, P): print(*r, flush=True)
