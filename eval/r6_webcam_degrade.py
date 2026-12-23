"""Make studio video look like a webcam in a video call, one step at a time, and read it again.

    python eval/r6_webcam_degrade.py make CONDITION ... [--shard 0/3]     # degraded frames -> landmarks -> mouth crops, as the app
    python eval/r6_webcam_degrade.py read CONDITION ... [--shard 0/3]     # both models, 8-bit, beam 20 -> hypotheses
    python eval/r6_webcam_degrade.py table [--base clean]

Clips: the NASA part of the open benchmark's dev split (never report or sealed). Everything happens on the full picture
before face tracking, so tracking suffers too. A condition is a chain of steps joined by '+', done in the order written:
  size:F     scale so the face is F pixels wide (as on the webcams), then a 1280x720 window around the face
  blur:S     out of focus: Gaussian of S pixels
  smear:K    long exposure: each picture is the mean of K moments spread over the time to the next picture
  dim:G      dim room: light times G, sensor noise as at that light, then the camera's gain back up. White is 2,000 G electrons a pixel:
             0.3 about a lit office, 0.1 an evening room, 0.05 a dim one, 0.03 one lit by the screen (rough guesses, no camera was measured)
  nr:K       the camera's noise removal: up to K parts of the picture before, where little seems to move, and a slight blur
  drop:P     each picture is lost with probability P and the one before is shown again
  freeze:N   once a second the picture stands still for N pictures (30 a second)
  vp8:R[@H]  VP8 as in a call (real time, no look-ahead, key picture only every 10 s) at R kbit/s, sent H lines high (default 720)
  h264:R[@H] the same with H.264; x264:R = the publisher's second pass (normal H.264, 720 lines)
Loss of a picture is hidden from the reader as in real recordings: the repeated picture keeps its own time.
"""
import argparse, glob, json, os, subprocess, sys, tempfile, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
D = '/home/user/data/webcam'; OBD = '/home/user/data/openbench'; OB = os.environ.get('OPENBENCH_REPO', '/home/user/ob')


def clips():
    return [c for c in map(json.loads, open(f'{OB}/eval/openbench/dev.jsonl')) if c['kind'] != 'webcam']


def ffmpeg(frames, fps, args, h):
    """Encode and decode again; coded h lines high, returned at the size that went in."""
    H, W = frames.shape[1:3]; w = 2 * round(W * h / H / 2)
    raw = ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', f'{fps:.4f}', '-i', 'pipe:0']
    with tempfile.NamedTemporaryFile(suffix='.mkv') as t:
        p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', *raw, '-vf', f'scale={w}:{h}:flags=area,format=yuv420p', '-threads', '1', *args, t.name], stdin=subprocess.PIPE)
        for f in frames: p.stdin.write(f.data)
        p.stdin.close(); assert p.wait() == 0
        size = os.path.getsize(t.name)
        p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-i', t.name, '-vf', f'scale={W}:{H}:flags=bicubic', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1'], stdout=subprocess.PIPE)
        x = np.empty_like(frames); n = 0
        while n < len(x) and p.stdout.readinto(x[n].data.cast('B')) == H * W * 3: n += 1
        p.stdout.close(); p.wait()
    assert n > 0.5 * len(x), (n, len(x))
    x[n:] = x[n - 1]                # an encoder in real-time mode may skip pictures: the last one stands
    return x, 8 * size / 1000 / (len(frames) / fps)


def degrade(frames, fps, cond, seed, face):
    """frames (n, H, W, 3) uint8 -> the same number of degraded frames. face: (centre x, centre y, width) in pixels."""
    import cv2
    rng = np.random.default_rng(seed); kbit = []; x = frames
    for step in cond.split('+'):
        name, _, v = step.partition(':')
        if name == 'clean': continue
        if name == 'size':
            s = float(v) / face[2]; W, H = 1280, 720; cx, cy = face[0], face[1]
            M = np.float32([[s, 0, W / 2 - s * cx], [0, s, H * .45 - s * cy]])
            x = np.stack([cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for f in x])
        elif name == 'blur': x = np.stack([cv2.GaussianBlur(f, (0, 0), float(v)) for f in x])
        elif name == 'smear':
            a = 1 - (int(v) - 1) / (2 * int(v)); y = np.empty_like(x)      # K moments between two pictures: their mean is this mix
            for j in range(len(x)): y[j] = cv2.addWeighted(x[j], a, x[min(j + 1, len(x) - 1)], 1 - a, 0)
            x = y
        elif name == 'dim':           # noise of the light itself grows with its root, plus the sensor's own; then gain
            g = float(v); full = 2000.0                              # electrons at white in good light
            y = np.empty_like(x)
            for j, f in enumerate(x):
                e = (f / 255.0).astype(np.float32) ** 2.2 * full * g; e += rng.standard_normal(e.shape, np.float32) * np.sqrt(e + 6.0 ** 2)
                y[j] = (np.clip(e / (full * g), 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)
            x = y
        elif name == 'nr':            # the camera's own noise removal: mix with the picture before wherever little seems to move
            y = np.empty_like(x); last = x[0].astype(np.float32); y[0] = x[0]; s = np.median(np.abs(x[1:9].astype(np.float32) - x[:8])) * 1.05 + .5
            for j in range(1, len(x)):
                f = x[j].astype(np.float32); d = cv2.GaussianBlur(np.abs(f - last).mean(2), (0, 0), 2.0); k = float(v) * np.clip(2 - d / (1.2 * s), 0, 1)[..., None]
                last = f * (1 - k) + last * k; y[j] = np.clip(cv2.GaussianBlur(last, (0, 0), .7) + .5, 0, 255).astype(np.uint8)
            x = y
        elif name in ('drop', 'freeze'):
            n = len(x)
            if name == 'drop': new = rng.random(n) >= float(v)
            else: new = (np.arange(n) + rng.integers(30)) % 30 >= int(v)
            new[0] = True; x = x[np.maximum.accumulate(np.where(new, np.arange(n), 0))]
        elif name in ('vp8', 'h264', 'x264'):
            r, _, h = v.partition('@'); h = int(h or 720); rate = ['-b:v', f'{r}k', '-maxrate', f'{r}k', '-bufsize', f'{r}k']; gop = str(int(10 * fps))
            a = {'vp8': ['-c:v', 'libvpx', '-deadline', 'realtime', '-cpu-used', '6', '-lag-in-frames', '0', '-error-resilient', '1', '-qmin', '2', '-qmax', '56', '-g', gop],
                 'h264': ['-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency', '-profile:v', 'baseline', '-g', gop],
                 'x264': ['-c:v', 'libx264', '-preset', 'medium', '-g', '250']}[name]
            x, k = ffmpeg(x, fps, a + rate, h); kbit.append(round(k))
        else: raise ValueError(step)
    return x, kbit


def flicker(x):
    """How much the picture changes between neighbours in its finest detail, over how much detail there is: compression that is
    redone from picture to picture shows here and not in the sharpness."""
    import cv2
    x = x[:, 16:80, 16:80].astype(np.float32); h = np.stack([f - cv2.GaussianBlur(f, (0, 0), 1.5) for f in x])
    return float(np.abs(np.diff(h, axis=0)).mean() / (np.abs(h).mean() + 1e-6))


def folder(c): return f'{D}/{c.replace(":", "").replace("+", "_").replace("@", "x")}'


def _make(job):
    c, conds = job
    import cv2; cv2.setNumThreads(1)
    from eval.e2e_cremad import HushPipeline
    from hush.landmarks import FaceLandmarks68
    todo = [k for k in conds if not os.path.exists(f'{folder(k)}/{c["id"]}.npy')]
    if not todo: return
    v = cv2.VideoCapture(f'{OBD}/clips/{c["id"]}.mp4'); fps = v.get(cv2.CAP_PROP_FPS); F = []
    while True:
        ok, f = v.read()
        if not ok: break
        F.append(f)
    k = max(1, round(fps / 30)); F = np.stack(F[::k]); fps /= k        # as eval/openbench.py: as_camera
    lm = FaceLandmarks68(video_mode=False); L = [lm.track(cv2.cvtColor(F[int(len(F) * q)], cv2.COLOR_BGR2RGB))[0] for q in (.3, .5, .7)]; L = [l for l in L if l is not None]
    face = np.median([[*l[27:36].mean(0), np.linalg.norm(l[0] - l[16])] for l in L], 0)
    for k in todo:
        x, kbit = degrade(F, fps, k, zlib.crc32(c['id'].encode()), face); y = HushPipeline().crops(list(x), fps)
        os.makedirs(folder(k), exist_ok=True); np.save(f'{folder(k)}/{c["id"]}.npy', y if y is not None else np.zeros((12, 96, 96), np.uint8))
        with open(f'{folder(k)}/info.jsonl', 'a') as f: f.write(json.dumps(dict(id=c['id'], kbit=kbit, lost=y is None, face=round(float(face[2]), 1))) + '\n')


def sharp(x):
    """As r6_openbench_why.py: share of the crop's detail in the upper half of the spatial frequencies."""
    x = x[::5, 16:80, 16:80].astype(np.float32); h = np.hanning(64)[:, None] * np.hanning(64)[None]
    P = np.mean([np.abs(np.fft.fftshift(np.fft.fft2((q - q.mean()) * h))) ** 2 for q in x], 0); r = np.hypot(*np.mgrid[-32:32, -32:32]); s = np.sqrt(P)
    return float(100 * s[(r > 16) & (r <= 32)].sum() / s[(r > 1) & (r <= 32)].sum())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('step'); ap.add_argument('conds', nargs='*')
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--base', default='clean'); ap.add_argument('--stride', type=int, default=1); a = ap.parse_args()
    i, n = map(int, a.shard.split('/')); C = clips()[::a.stride]
    if a.step == 'make':
        for c in C[i::n]: _make((c, a.conds))
    if a.step == 'read':
        import torch; torch.set_num_threads(1)
        from hush.ensemble import SECOND_MODEL
        from hush.recognizer import Recognizer
        rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True)
        for k in a.conds:
            for c in C[i::n]:
                o = f'{folder(k)}/{c["id"]}.json'
                if os.path.exists(o): continue
                h = rec(np.load(f'{folder(k)}/{c["id"]}.npy')); json.dump([(x['text'], x['score']) for x in h], open(o, 'w'))
    if a.step == 'table':
        import importlib.util as u
        q = u.spec_from_file_location('ob', f'{OB}/eval/openbench.py'); N = u.module_from_spec(q); q.loader.exec_module(N)

        def rows(k):
            out = []
            for c in C:
                h = json.load(open(f'{folder(k)}/{c["id"]}.json')); ref = N.normalize(c['text'])
                out.append(dict(c, words=len(ref.split()), err=N.edits(ref, N.normalize(h[0][0]) if h else '')))
            return out
        base = {r['id']: r['err'] for r in rows(a.base)}
        done = [k for k in a.conds or [a.base] if len(glob.glob(f'{folder(k)}/*.json')) >= len(C)]
        print(f'{len(C)} clips, {len({c["speaker"] for c in C})} speakers')
        for k in done:
            R = [dict(r, base=base[r['id']]) for r in rows(k)]; f = lambda x: N.wer(x) - N.wer(x, 'base'); lo, hi = N.boot(R, f); w = N.boot(R, N.wer)
            I = [json.loads(l) for l in open(f'{folder(k)}/info.jsonl')]; kb = [np.mean([x['kbit'][j] for x in I]) for j in range(len(I[0]['kbit']))]
            s = np.percentile([sharp(np.load(f'{folder(k)}/{c["id"]}.npy')) for c in C], [25, 50, 75])
            fl = np.median([flicker(np.load(f'{folder(k)}/{c["id"]}.npy')) for c in C])
            print(f'{k:52s} WER {N.wer(R):5.1f} ({w[0]:.0f} to {w[1]:.0f})  change {f(R):+5.1f} ({lo:+.1f} to {hi:+.1f})  sharpness {s[1]:.1f} ({s[0]:.1f}, {s[2]:.1f})  flicker {fl:.2f}  kbit/s {[round(x) for x in kb]}  no face {sum(x["lost"] for x in I)}')
