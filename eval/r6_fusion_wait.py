"""Key release -> text in the real app (the harness of eval/stream_wait.py: camera pace, reading while mouthing, encoders and
all) without context, with re-ranking (--context) and with --context-search where the second search always runs.
  HF_HOME=~/.cache/huggingface python eval/r6_fusion_wait.py [--seconds=2] VIDEO.mp4 ...      prints seconds only
Contexts that fit need talks, and those videos are not here: any face video sets the pace; after its encoders have run, the stored encoder
outputs of the clip of split A with the nearest length take their place, with the text before that clip."""
import os, sys
os.environ.setdefault('HF_HOME', os.path.expanduser('~/.cache/huggingface'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.stream_wait import TimedHush, _home, frames_720, happ, replay     # points HOME at an empty folder first
from eval.r6_fusion_lib import CTX, encodings, json
import numpy as np
if __name__ == '__main__':
    opt = [v for v in sys.argv if v.startswith('--seconds=')]; vocab = os.path.join(_home, 'vocabulary.txt'); open(vocab, 'w').close(); happ.VideoFileCamera = lambda path, realtime=False: None
    app = TimedHush(happ.parse_args(['--video', 'none', '--no-preview', '--no-learn', '--no-accel', '--min-confidence', '-99', '--vocab', vocab, '--context-search']))
    app.times = dict(crops=0.0, encode=0.0, decode=0.0); app.timed(); app.a.video = ''; streamer = app.streamer; reader = app.reader
    enc = encodings('A'); ctxs = json.load(open(CTX)); free = {i for i in enc if ctxs[str(i)].get('b')}; real = app.rec.encode
    app.rec.encode = lambda *a, **k: (real(*a, **k), app.clip)[1]
    reader.settings.update(min_gain=(-99, -99), sure=None, seconds=float(opt[0][10:]) if opt else None); app.rerank_context = lambda: app.before if app.way != 'plain' else ''
    videos, ways, rows = [v for v in sys.argv[1:] if v[:2] != '--'], ('plain', 're-ranking', 'context in the search'), []
    for j, p in enumerate([videos[0]] + videos):             # the first clip twice: warm-up
        frames, fps = frames_720(p); r = {}; want = 25 * (len(frames) / fps - 0.3)
        i = min(free, key=lambda k: abs(len(enc[k][0]) - want)); free.discard(i); app.clip = tuple(x.clone() for x in enc[i]); app.before = ctxs[str(i)]['b']
        for w in ways[j % 3:] + ways[:j % 3]:
            app.way = w; app.reader = reader if w == ways[2] else None; r[w] = replay(app, frames, fps, True, streamer); r[w]['stopped'] = 'context stopped' in app.rec.timing
        if j: rows.append([r['plain']['take_s']] + [r[w]['wait'] for w in ways] + [r['plain']['times']['encode'], r['plain']['times']['decode'], r[ways[2]]['times']['decode'], r[ways[2]]['stopped']]); print(np.round(np.array(rows[-1], float), 2), flush=True)
    m = np.array(rows, float); print(len(m), 'clips; columns: seconds of video;', 'wait: ' + ', '.join(ways) + '; encoders; search alone; search with context; stopped')
    for nm, q in (('mean', m.mean(0)), ('median', np.median(m, 0)), ('slowest', m.max(0))): print(f'{nm:8s}', np.round(q, 2))
