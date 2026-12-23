"""Where does one sentence's time go? Landmarks, crops, encoders, parts of the beam, Python.

    python eval/r6_speed_profile.py [--q8] [--fast]     # --fast: hush/beam.py, else espnet's search

Three sentences (short, normal, 10 s), each run 3 times after a warm-up; the median is printed. Parts of the beam are timed
by wrapping the scorers, so "rest" is what the search itself does in Python (lists of states, selection, ranking).
"""
import argparse, os, sys, time
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_speed_data import load, D
from eval.e2e_cremad import read_video
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer

T = defaultdict(float)


def timed(obj, name, label):
    f = getattr(obj, name)

    def g(*a, **k):
        t = time.perf_counter()
        try: return f(*a, **k)
        finally: T[label] += time.perf_counter() - t
    setattr(obj, name, g)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--q8', action='store_true'); ap.add_argument('--fast', action='store_true')
    ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args(); torch.set_num_threads(4)
    clips = load(); pick = lambda s, k: min((c for c in clips if c[1] == k), key=lambda c: abs(len(c[2]) / 25 - s))
    three = [pick(1.5, 'crema'), pick(3.0, 'crema'), pick(10.0, 'long')]
    if not a.no_video:
        import cv2
        from hush.landmarks import FaceLandmarks68
        from hush.roi import mouth_crops, resample_to_25fps
        n = three[1][0]; fr, fps = read_video(f'{D}/cremad/v/{n}.flv'); fl = FaceLandmarks68(video_mode=True)
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in fr]; gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in fr]
        fl.track(rgb[0], 0); t = time.perf_counter(); lm = [fl.track(f, 1000 * (i + 1) / fps)[0] for i, f in enumerate(rgb)]
        t1 = time.perf_counter(); sel = resample_to_25fps(np.arange(len(fr)) / fps); mouth_crops([gray[i] for i in sel], [lm[i] for i in sel])
        print(f'landmarks {(t1 - t) / len(fr) * 1000:.1f} ms a frame, crops {(time.perf_counter() - t1) / len(sel) * 1000:.2f} ms a frame '
              f'(both done while recording; {fr[0].shape[1]}x{fr[0].shape[0]} video)')
    rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=a.q8); rec.fast_search = a.fast
    for j, m in enumerate(rec.models()):
        timed(m.encoder.frontend, 'forward', 'encoder front-ends'); timed(m.encoder, 'forward', 'encoders')
    if a.fast:
        import hush.beam as B
        rec._search(torch.zeros(12, 768), 1) if False else None
        timed(B.DecoderNet, 'step', 'attention decoders'); timed(B.LMNet, 'step', 'language model')
        timed(B.CTC, 'score', 'CTC'); timed(B.CTC, 'advance', 'CTC')
    else:
        for k, s in rec.beam_search.scorers.items():
            timed(s, 'batch_score' if k in rec.beam_search.full_scorers else 'batch_score_partial',
                  {'d': 'attention decoders', 'l': 'language model', 'c': 'CTC'}[k[0]])
            timed(s, 'select_state', 'CTC' if k[0] == 'c' else 'other select')
    rec(three[0][2])
    for n, k, c, r in three:
        runs = []
        for _ in range(3):
            T.clear(); t = time.perf_counter(); e = rec.encode(c); t1 = time.perf_counter(); h = rec.decode(e); t2 = time.perf_counter()
            T['conformers'] = T.pop('encoders') - T['encoder front-ends']; T['total'] = t2 - t
            T['rest of the search'] = t2 - t1 - sum(T[x] for x in ('attention decoders', 'language model', 'CTC'))
            runs.append(dict(T))
        med = {x: np.median([q.get(x, 0) for q in runs]) for x in runs[0]}
        print(f'{len(c) / 25:.1f} s of video, {h[0]["ntok"]} pieces: total {med["total"]:.2f} s; ' + ', '.join(
            f'{x} {med.get(x, 0) * 1000:.0f} ms' for x in ('encoder front-ends', 'conformers', 'attention decoders', 'language model', 'CTC', 'rest of the search')), flush=True)
