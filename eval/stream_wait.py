"""How long after letting go of the talk key does the text come? The real app (hush.app.Hush: step(), start(),
release(), stop(), the worker, both models, 8-bit decoding as tune.py picks it), fed recorded video at camera pace,
once reading while mouthing (hush/stream.py) and once with --no-stream, alternating per clip.

Push-to-talk is simulated on each clip: the key goes down after 9 frames (the pre-roll), and comes up early
enough that the 0.23 s post-roll still falls inside the video. Frames are 1280x720 like the app's camera (MEAD's
1080p scaled down; CREMA-D's 480x360 scaled up and padded). After the video ends the camera keeps delivering its
last frame, so face tracking keeps competing for the CPU while the sentence is read, as in the app.

Measured: release -> text (what the user waits; includes the post-roll), end of take -> text, and whether both
modes made byte-identical crops and the same text and alternatives.

Privacy: HOME is pointed at an empty temporary directory before hush is imported, so nothing under ~/.hush is
read or written (no personal adapter, vocabulary, accel choice or kept clips).

    flock /home/user/data/locks/heavy.lock .venv/bin/python eval/stream_wait.py --n-mead 12 --n-cremad 6 --long
    python eval/stream_wait.py some.mp4 other.mp4 ...      # any face videos (e.g. on a Mac)
"""
import os, sys, tempfile
_home = tempfile.mkdtemp(prefix='hush_wait_')
os.environ['HOME'] = _home
os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, glob, json, math, threading, time
import numpy as np
import cv2

from hush import app as happ
from hush.landmarks import FaceLandmarks68


def frames_720(path, limit=None):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; out = []
    while True:
        ok, f = cap.read()
        if not ok or (limit and len(out) >= limit):
            break
        h, w = f.shape[:2]
        f = cv2.resize(f, (round(w * 720 / h), 720), interpolation=cv2.INTER_AREA if h > 720 else cv2.INTER_LINEAR)
        if f.shape[1] < 1280:
            pad = 1280 - f.shape[1]
            f = cv2.copyMakeBorder(f, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=(90, 90, 90))
        out.append(np.ascontiguousarray(f[:, :1280]))
    return out, fps


class TimedHush(happ.Hush):
    """The app, with typing replaced by a note of when the text arrived, and the stages timed."""
    def _crops(self, frames):
        t = time.perf_counter(); out = super()._crops(frames); self.times['crops'] += time.perf_counter() - t
        st = getattr(frames, 'stream', None)
        self.stream_stats = st.stats if st is not None else None
        return out

    def timed(self):
        rec, times = self.rec, self.times
        enc, dec = rec.encode, rec.decode
        def encode(*a, **k):
            t = time.perf_counter(); out = enc(*a, **k); times['encode'] += time.perf_counter() - t; return out
        def decode(*a, **k):
            t = time.perf_counter(); out = dec(*a, **k); times['decode'] += time.perf_counter() - t; return out
        rec.encode, rec.decode = encode, decode

    def _type_result(self, result):
        self.result = (time.perf_counter(), result)
        self.done.set()

    def stop(self, *a, **k):
        self.t_stop = time.perf_counter()
        super().stop(*a, **k)


def replay(app, frames, fps, stream_on, streamer):
    app.streamer = streamer if stream_on else None
    app.lm = FaceLandmarks68(video_mode=True)  # fresh tracker: both modes see identical landmarks
    app.preroll = []; app.buf = []; app.take = None; app.recording = False; app.stop_at = None
    app.result = None; app.done = threading.Event(); app.t_stop = None; app.stream_stats = None
    app.times.update(crops=0.0, encode=0.0, decode=0.0)
    press, release = happ.PRE_ROLL, len(frames) - 2 - math.ceil(happ.POST_ROLL_S * fps)
    w0 = time.perf_counter(); i = 0; t_release = None
    steps, late = [], 0   # during the take: time per camera frame, and frames a live camera would have skipped
    while not app.done.is_set():
        due = w0 + i / fps
        time.sleep(max(0.0, due - time.perf_counter()))
        if i == press:
            app.key_down = True; app.start()
        t0 = time.perf_counter()
        app.step(i / fps, frames[min(i, len(frames) - 1)])
        if app.recording:
            steps.append(time.perf_counter() - t0); late += time.perf_counter() - due > 1 / fps
        if i == release:
            app.key_down = False; t_release = time.perf_counter(); app.release()
        i += 1
        if i > len(frames) + 30 * fps:
            raise RuntimeError('no result')
    t_text, result = app.result
    return dict(wait=t_text - t_release, after_take=t_text - app.t_stop, text=result['text'], alts=result['alts'],
                crops=result['crops'], take_s=len(result['crops']) / 25, times=dict(app.times), stats=app.stream_stats,
                step_ms=[round(1000 * float(np.median(steps)), 1), round(1000 * float(np.percentile(steps, 95)), 1)],
                late_frames=int(late), take_frames=len(steps))


def clips(n_mead, n_cremad, long_take):
    out = []
    if n_mead:
        d = json.load(open('/home/user/data/roi/mead_split.json'))
        for i in range(n_mead):
            a = ('M007', 'W040', 'M005')[i % 3]
            k, _ = d[a]['test'][i // 3]
            out.append(f'/home/user/data/mead/{a}/{k}.mp4')
    cre = sorted(glob.glob('/home/user/data/cremad/*.flv'))
    out += cre[::max(1, len(cre) // max(1, n_cremad))][:n_cremad]
    if long_take:
        out.append('/home/user/data/concat3.mp4')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-mead', type=int, default=12); ap.add_argument('--n-cremad', type=int, default=6)
    ap.add_argument('--long', action='store_true', help='also a 12 s take (split into pieces)')
    ap.add_argument('--single-model', action='store_true')
    ap.add_argument('videos', nargs='*', help='face videos of one sentence each, instead of the MEAD / CREMA-D clips')
    a = ap.parse_args()
    vocab = os.path.join(_home, 'vocabulary.txt'); open(vocab, 'w').close()
    argv = ['--video', 'none', '--no-preview', '--no-learn', '--no-accel', '--min-confidence', '-99', '--vocab', vocab]
    if a.single_model:
        argv.append('--single-model')
    args = happ.parse_args(argv)
    happ.VideoFileCamera = lambda path, realtime=False: None   # frames are fed below
    app = TimedHush(args)
    app.times = dict(crops=0.0, encode=0.0, decode=0.0); app.timed()
    app.a.video = ''        # no auto-start: the simulated key starts and ends takes
    streamer = app.streamer
    assert streamer is not None
    paths = a.videos or clips(a.n_mead, a.n_cremad, a.long)
    warm, wfps = frames_720(paths[0])
    for on in (True, False):  # warm-up (the worker's own warm-up runs first, in parallel)
        replay(app, warm, wfps, on, streamer)
    rows = []
    for j, p in enumerate(paths):
        frames, fps = frames_720(p)
        order = (True, False) if j % 2 == 0 else (False, True)
        r = {on: replay(app, frames, fps, on, streamer) for on in order}
        same_crops = r[True]['crops'].shape == r[False]['crops'].shape and np.array_equal(r[True]['crops'], r[False]['crops'])
        same_text = r[True]['text'] == r[False]['text'] and r[True]['alts'] == r[False]['alts']
        row = dict(clip=os.path.basename(p), take_s=round(r[True]['take_s'], 2),
                   wait_stream=round(r[True]['wait'], 3), wait_offline=round(r[False]['wait'], 3),
                   after_take_stream=round(r[True]['after_take'], 3), after_take_offline=round(r[False]['after_take'], 3),
                   same_crops=bool(same_crops), same_text=bool(same_text), text=r[True]['text'],
                   stages_stream={k: round(v, 3) for k, v in r[True]['times'].items()},
                   stages_offline={k: round(v, 3) for k, v in r[False]['times'].items()}, stream=r[True]['stats'],
                   step_ms_stream=r[True]['step_ms'], step_ms_offline=r[False]['step_ms'],
                   late_stream=r[True]['late_frames'], late_offline=r[False]['late_frames'], frames=r[True]['take_frames'])
        if not same_text:
            row['text_offline'] = r[False]['text']
        rows.append(row)
        print(json.dumps(row), flush=True)
    s, o = [x['wait_stream'] for x in rows], [x['wait_offline'] for x in rows]
    res = dict(tag='stream_wait', clips=len(rows), models=1 if a.single_model else 2, take_s=round(float(np.mean([x['take_s'] for x in rows])), 2),
               wait_offline=round(float(np.mean(o)), 3), wait_stream=round(float(np.mean(s)), 3),
               saved=round(float(np.mean(o) - np.mean(s)), 3), saved_median=round(float(np.median(np.subtract(o, s))), 3),
               busy_per_take_s=round(float(np.mean([x['stream']['busy_s'] / x['take_s'] for x in rows if x['stream']])), 3),
               median_offline=round(float(np.median(o)), 3), median_stream=round(float(np.median(s)), 3),
               same_crops=sum(x['same_crops'] for x in rows), same_text=sum(x['same_text'] for x in rows),
               encode_offline=round(float(np.mean([x['stages_offline']['encode'] for x in rows])), 3),
               encode_stream=round(float(np.mean([x['stages_stream']['encode'] for x in rows])), 3),
               crops_offline=round(float(np.mean([x['stages_offline']['crops'] for x in rows])), 3),
               crops_stream=round(float(np.mean([x['stages_stream']['crops'] for x in rows])), 3),
               decode_offline=round(float(np.mean([x['stages_offline']['decode'] for x in rows])), 3),
               decode_stream=round(float(np.mean([x['stages_stream']['decode'] for x in rows])), 3),
               late_frames_stream=sum(x['late_stream'] for x in rows), late_frames_offline=sum(x['late_offline'] for x in rows),
               take_frames=sum(x['frames'] for x in rows),
               step_ms_p95_stream=round(float(np.mean([x['step_ms_stream'][1] for x in rows])), 1),
               step_ms_p95_offline=round(float(np.mean([x['step_ms_offline'][1] for x in rows])), 1))
    print(json.dumps(res), flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results.jsonl'), 'a') as f:
        f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
