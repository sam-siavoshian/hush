"""Look into public-domain NASA videos labelled 50-60 fps: is one face visible, how wide is the mouth, and are the 60
frames a second truly distinct (not 30 doubled, 24 or 25 pulled up)? Reads 1 s at a few places over HTTPS.
  python eval/r6_frames_probe.py --out /home/user/data/fps/meta/probe.jsonl     (resumes)
"""
import argparse, json, os, re, subprocess, sys, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
D = '/home/user/data/fps'
SKIP = re.compile(r'time.?lapse|b-?roll|launch camera|engine test|hot fire|stacking|rollout$|docking|undocking|spacewalk$|ISO |lift ops|highlights', re.I)


def rate(meta):
    for k, v in (meta or {}).items():
        if 'VideoFrameRate' in k:
            try: return float(v)
            except Exception: pass
    return 0.0


def secs(meta):
    for k in ('QuickTime:Duration', 'Composite:Duration', 'QuickTime:TrackDuration'):
        v = str((meta or {}).get(k, ''))
        if ':' in v:
            s = 0
            for x in v.split(':'): s = s * 60 + float(x)
            return s
        if v.endswith(' s'): return float(v[:-2])
    return 0.0


def read(url, start, dur, size=(1280, 720)):
    """Grey frames at the file's own timing (-fps_mode passthrough: nothing doubled or dropped by ffmpeg)."""
    c = ['ffmpeg', '-v', 'error', '-ss', f'{start:.3f}', '-t', f'{dur}', '-i', url, '-an', '-fps_mode', 'passthrough',
         '-vf', f'scale={size[0]}:{size[1]}:flags=area', '-pix_fmt', 'gray', '-f', 'rawvideo', '-']
    r = subprocess.run(c, capture_output=True, timeout=120)
    n = len(r.stdout) // (size[0] * size[1])
    return np.frombuffer(r.stdout[:n * size[0] * size[1]], np.uint8).reshape(n, size[1], size[0])


def distinct(box):
    """box: (T, h, w) face region. Mean absolute difference between neighbours, in windows of 10 frames: the lower
    half against the top. Doubled 30p, 24p or 25p in 60 leave at least 4 of 10 near zero; true 60 has none."""
    x = np.stack([cv2.GaussianBlur(f, (5, 5), 0) for f in box]).astype(np.float32)
    d = np.abs(np.diff(x, axis=0)).mean((1, 2))
    w = [(np.sort(d[i:i + 10])[3], np.sort(d[i:i + 10])[7]) for i in range(0, len(d) - 9, 5)]
    w = [(a, b) for a, b in w if b > 0.25]
    return float(np.median([a / b for a, b in w])) if w else None


FL = None
def job(a):
    global FL
    from hush.landmarks import FaceLandmarks68
    if FL is None: FL = FaceLandmarks68(video_mode=False)
    i, url, T = a; out = dict(id=i, url=url, secs=T, p=[])
    for q in (0.2, 0.4, 0.6, 0.8):
        try:
            f = read(url, T * q, 1.0)
            if len(f) < 40: out['p'].append(dict(t=T * q, n=len(f))); continue
            res = FL.lm.detect(__import__('mediapipe').Image(image_format=__import__('mediapipe').ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(f[30], cv2.COLOR_GRAY2RGB))))
            xy, _ = FL.track(cv2.cvtColor(f[30], cv2.COLOR_GRAY2RGB))
            r = dict(t=round(T * q, 1), n=len(f), faces=len(res.face_landmarks))
            if xy is not None:
                x0, y0 = np.maximum(xy.min(0).astype(int), 0); x1, y1 = xy.max(0).astype(int)
                r.update(mouth=round(float(np.linalg.norm(xy[48] - xy[54])), 1), eyes=round(float(np.linalg.norm(xy[36:42].mean(0) - xy[42:48].mean(0))), 1),
                         distinct=distinct(f[:, y0:y1 + 1, x0:x1 + 1]))
            out['p'].append(r)
        except Exception as e:
            out['p'].append(dict(t=T * q, err=str(e)[:80]))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=f'{D}/meta/probe.jsonl'); ap.add_argument('--procs', type=int, default=8); ap.add_argument('--n', type=int, default=0); ap.add_argument('--shard', type=int, nargs=2, default=(0, 1)); a = ap.parse_args()
    import requests, urllib.parse, random
    I = json.load(open(f'{D}/meta/nasa_items.json')); M = json.load(open(f'{D}/meta/nasa_meta.json'))
    done = {json.loads(l)['id'] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [i for i in I if rate(M.get(i)) > 45 and secs(M[i]) > 30 and not SKIP.search(I[i]['title'] or '') and i not in done]
    random.Random(0).shuffle(todo)
    late = re.compile(r'in-?flight|talks? with|discuss(es)? life|life (in|aboard)|answers? .*question|student|space to ground|artemis i+ flight|this week', re.I)
    todo.sort(key=lambda i: bool(late.search((I[i]['title'] or '') + ' ' + i)))   # station events show faces too small to track
    todo = todo[a.shard[0]::a.shard[1]]
    if a.n: todo = todo[:a.n]
    print(len(todo), 'to probe', flush=True)
    jobs = [(i, 'https://images-assets.nasa.gov/video/' + urllib.parse.quote(f'{i}/{i}~orig.mp4'), secs(M[i])) for i in todo]
    with mp.get_context('spawn').Pool(a.procs) as p, open(a.out, 'a') as fo:
        for k, r in enumerate(p.imap_unordered(job, jobs)):
            fo.write(json.dumps(r) + '\n'); fo.flush()
