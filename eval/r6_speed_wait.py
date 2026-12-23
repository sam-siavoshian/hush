"""Key release -> text in the real app (the harness of eval/stream_wait.py), with espnet's beam search and with hush/beam.py.

    python eval/r6_speed_wait.py VIDEO.mp4 ...             # one sentence each; both ways take turns on every clip
    python eval/r6_speed_wait.py --threads VIDEO.mp4 ...   # new search only: which use of the cores while the camera runs?
    ... --shortcuts: with and without the depth limit and the 8-bit conformers;
    ... --now: today's way only;  --load=2: beside two busy programs
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.stream_wait import TimedHush, _home, frames_720, happ, replay   # points HOME at an empty folder first
import numpy as np, torch
import hush.beam

if __name__ == '__main__':
    vocab = os.path.join(_home, 'vocabulary.txt'); open(vocab, 'w').close()
    happ.VideoFileCamera = lambda path, realtime=False: None
    app = TimedHush(happ.parse_args(['--video', 'none', '--no-preview', '--no-learn', '--no-accel', '--min-confidence', '-99', '--vocab', vocab]))
    app.times = dict(crops=0.0, encode=0.0, decode=0.0); app.timed(); app.a.video = ''; streamer = app.streamer
    load = int(next((v[7:] for v in sys.argv if v.startswith('--load=')), 0))     # so many busy programs beside the app
    from eval.r6_speed_load import busy
    import multiprocessing as mp
    P = [mp.get_context('spawn').Process(target=busy, daemon=True) for _ in range(load)]; [q.start() for q in P]
    videos = [v for v in sys.argv[1:] if not v.startswith('--')]
    ways = [('before', False, False, False), ('now', True, None, True)]
    if '--threads' in sys.argv: ways = [('all cores per product', True, False, False), ('search side by side', True, True, False), ('both side by side', True, True, True), ('search measured as it goes, encoders side by side', True, None, True)]
    if '--shortcuts' in sys.argv: ways = [('no shortcuts', True, None, True), ('depth 8, 8-bit conformers', True, None, True)]
    if '--now' in sys.argv: ways = ways[-1:]
    plain = app.rec._search; rows = []

    def search(enc, nbest):
        hush.beam.PARALLEL = app.way[2]; return plain(enc, nbest)
    app.rec._search = search
    for j, p in enumerate([videos[0]] + videos):           # the first clip twice: warm-up
        frames, fps = frames_720(p); r = {}
        for w in (ways if j % 2 else ways[::-1]):
            app.way = w; app.rec.fast_search, app.rec.encoders_together = w[1], w[3]; app.rec.depth, app.rec.small_conformers = (np.inf, False) if 'no shortcuts' in w[0] else (8.0, True); r[w[0]] = replay(app, frames, fps, True, streamer)
        if j:
            rows.append([r[ways[0][0]]['take_s'], *(v for w in ways for v in (r[w[0]]['wait'], r[w[0]]['times']['encode'], r[w[0]]['times']['decode'])), len({r[w[0]]['text'] for w in ways}) == 1])
            print(os.path.basename(p), np.round(rows[-1], 2), flush=True)
    m = np.array(rows, float); s = m[:, 0] < 5
    for name, q in (('all', m), ('under 5 s', m[s]), ('5 s and more', m[~s])):
        if not len(q): continue
        print(f'{name}: {len(q)} clips of {q[:, 0].mean():.1f} s, same text {q[:, -1].sum():.0f}')
        for k, w in enumerate(ways):
            a = q[:, 1 + 3 * k:4 + 3 * k]; print(f'   {w[0]:49s} wait {a[:, 0].mean():.2f} s (slowest {a[:, 0].max():.2f}), encoders {a[:, 1].mean():.2f}, search {a[:, 2].mean():.2f}')
    [q.terminate() for q in P]
