"""Does the app itself lose or delay camera pictures? The real hush.capture.Camera thread, over a make-believe driver that
films at 30 fps and, like a webcam with a buffer of one, forgets pictures nobody fetched; the real face tracking, reading
while mouthing, and both models. Every picture carries its number, so losses and wrong time stamps are counted exactly.
  python eval/r6_frames_camera.py VIDEO.mp4 --load 0 2 4 [--takes 6] [--ways stream,plain]     (one face, 6 s or more)
Takes follow each other with 0.5 s between, so sentence n is being read while n+1 is filmed (--spaced: wait for the text)."""
import os, sys, tempfile
os.environ['HOME'] = _home = tempfile.mkdtemp(prefix='hush_cam_'); os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, multiprocessing as mp, threading, time
import cv2, numpy as np


def busy():
    while True: sum(range(10000))


class Driver:
    """stands in for cv2.VideoCapture(0)"""
    frames = []; fps = 30.0; log = {}
    def __init__(self, index): self.t0 = time.monotonic(); self.next = 0
    def set(self, *a): return True
    def get(self, p): return {cv2.CAP_PROP_FRAME_WIDTH: 1280, cv2.CAP_PROP_FRAME_HEIGHT: 720}.get(p, 0)
    def isOpened(self): return True
    def release(self): pass
    def read(self):
        now = (time.monotonic() - self.t0) * self.fps
        k = max(self.next, int(now) - 1)          # one finished picture waits in the buffer; older ones are gone
        time.sleep(max(0.0, self.t0 + (k + 1) / self.fps - time.monotonic())); self.next = k + 1
        n = len(self.frames); j = k % (2 * n - 2); f = self.frames[j if j < n else 2 * n - 2 - j].copy()   # there and back: no jumps
        f[0, :4, 0] = [(k >> s) & 255 for s in (0, 8, 16, 24)]; Driver.log[k] = self.t0 + (k + 1) / self.fps
        return True, f


def number(bgr): return int(sum(int(v) << s for v, s in zip(bgr[0, :4, 0], (0, 8, 16, 24))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('--load', type=int, nargs='+', default=[0, 2, 4]); ap.add_argument('--takes', type=int, default=6)
    ap.add_argument('--secs', type=float, default=5.0); ap.add_argument('--ways', default='stream,plain'); ap.add_argument('--spaced', action='store_true'); ap.add_argument('--out'); a = ap.parse_args()
    cap = cv2.VideoCapture(a.video); F = []
    while len(F) < 240:
        ok, f = cap.read()
        if not ok: break
        F.append(cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA))
    Driver.frames = F
    from hush import app as happ, capture
    from hush.roi import capture_fps, steady_fps
    class CV: pass
    fake = CV(); fake.__dict__.update({k: getattr(cv2, k) for k in dir(cv2) if k.startswith('CAP_')}); fake.VideoCapture = Driver; capture.cv2 = fake
    vocab = os.path.join(_home, 'vocabulary.txt'); open(vocab, 'w').close(); happ.VideoFileCamera = lambda path, realtime=False: None
    app = happ.Hush(happ.parse_args(['--video', 'none', '--no-preview', '--no-learn', '--no-accel', '--min-confidence', '-99', '--vocab', vocab])); app.a.video = ''
    got = []; app._type_result = lambda r: got.append(r); streamer = app.streamer; takes = []; put = app.jobs.put
    def keep(frames): takes.append([(f[0], ID[f[0]]) for f in frames]); put(frames)
    app.jobs.put = keep; ID = {}
    for load in a.load:
        P = [mp.get_context('spawn').Process(target=busy, daemon=True) for _ in range(load)]; [p.start() for p in P]; time.sleep(1 if load else 0)
        for way in a.ways.split(','):
            app.streamer = streamer if way == 'stream' else None; takes.clear(); got.clear(); ID.clear(); Driver.log.clear(); steps = []; cam = app.cam = capture.Camera(0); seq = 0; t_end = None; n = -1; app.preroll = []
            next_start = time.monotonic() + 1.5
            while len(takes) < a.takes + 1 or len(got) < a.takes + 1:       # the first take warms up and is not counted
                seq, t, frame = cam.read(seq)
                if frame is None: continue
                s = time.perf_counter(); ID[t] = number(frame); app.step(t, frame); disp = frame.copy(); app._draw(disp, None)
                steps.append(time.perf_counter() - s)
                now = time.monotonic()
                if not app.recording and len(takes) < a.takes + 1 and now >= next_start and (not a.spaced or len(got) == len(takes)):
                    app.key_down = True; app.start(); t_end = now + a.secs
                elif app.recording and app.stop_at is None and now >= t_end:
                    app.key_down = False; app.release(); next_start = now + .75
                if now - Driver.log[min(Driver.log)] > 60 + (a.takes + 1) * (a.secs + 15): raise SystemExit('no result')
            cam.close(); R = []
            for x in takes[1:]:
                k = [i for _, i in x]; true = np.array([Driver.log[i] for i in k]); st = np.array([t for t, _ in x]); d = np.diff(k)
                R.append((100 * (1 - len(k) / (k[-1] - k[0] + 1)), d.max() - 1, steady_fps(true), capture_fps(st), 1000 * np.median(st - true), 1000 * (st - true).max()))
            R = np.array(R, float)
            r = dict(load=load, way=way, spaced=a.spaced, takes=len(R), lost_pct=R[:, 0].mean().round(1), worst_take_lost=R[:, 0].max().round(1), longest_run=int(R[:, 1].max()), steady=R[:, 2].mean().round(1), steady_worst=R[:, 2].min().round(1),
                     median_rule=R[:, 3].mean().round(1), stamp_late_ms=R[:, 4].mean().round(1), stamp_worst_ms=R[:, 5].max().round(0), step_ms=round(1000 * float(np.median(steps)), 1), step_p95=round(1000 * float(np.percentile(steps, 95)), 1))
            r = {k: (v.item() if hasattr(v, 'item') else v) for k, v in r.items()}; print(json.dumps(r), flush=True)
            if a.out: open(a.out, 'a').write(json.dumps(r) + '\n')
        [p.terminate() for p in P]; [p.join() for p in P]
