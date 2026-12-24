"""What the app waits for after the last word, with and without FLARE voting: the app's own path (hush/stream.py while the
person speaks, then Recognizer), 8-bit decoders, 4 threads. python eval/r6_flare_cost.py [seconds]"""
import os, resource, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, numpy as np, torch
from eval.r6_flare_lib import DATA, track
from hush.ensemble import SECOND_MODEL
from hush.flare_vote import FlareVoter
from hush.recognizer import Recognizer
from hush.stream import TakeStream
torch.set_num_threads(4); sec = float(sys.argv[1]) if len(sys.argv) > 1 else 5.; ram = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
from eval.openbench import DATA as OB, meta
clips = [c for c in meta('dev') if c['end'] - c['start'] >= sec + .2][:5]; takes = []
for c in clips:
    g, l = track(f'{OB}/clips/{c["id"]}.mp4', 720); n = int(sec * 25); takes.append([(i / 25, x, y) for i, (x, y) in enumerate(zip(g[:n], l[:n]))])
Q8, ONE = not os.environ.get('FLOAT'), bool(os.environ.get('ONE'))      # FLOAT=1: 32-bit decoders; ONE=1: without Hush's second model
now = lambda: int(open('/proc/self/statm').read().split()[1]) * 4096 / 1e9
base = now(); rec = Recognizer(beam=20, second_model=None if ONE else SECOND_MODEL, quantize=Q8); m0 = now(); voter = FlareVoter(f'{DATA}/large/flare.pt', quantize=Q8); m1 = now()
print(f'{len(takes)} takes of {sec} s, {"8" if Q8 else "32"}-bit decoders, {"one Hush model" if ONE else "two Hush models"}; memory in use without the video: Hush {m0 - base:.1f} GB, with FLARE Large {m1 - base:.1f} GB')
part = {}
def timed(o, name, key):
    f = getattr(o, name)
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); part.setdefault(key, []).append(time.perf_counter() - t); return r
    setattr(o, name, g)
timed(rec, 'encode', 'Hush encoders'); timed(rec, 'decode', 'Hush search')
timed(voter, 'listen', 'FLARE reads'); timed(voter, 'beside', 'both reading'); timed(voter.model, 'score', 'FLARE scores all')
voter.together = not os.environ.get('APART')      # APART=1: one after the other
for name, v in (('without FLARE', None), ('with FLARE Large, lips only', voter)):
    rec.flare = v; wait, busy = [], []; part.clear()
    for rep in range(2):
        for items in takes:
            s = TakeStream(rec, [], threading.Condition())
            for i in range(0, len(items), 8): s.items += items[i:i + 8]; s.work()    # as the frames arrive
            t = time.perf_counter(); crops = s.mouth_crops([x[1] for x in items], [x[2] for x in items]); out = rec(crops, nbest=10, features=s.features())
            if rep: wait.append(time.perf_counter() - t); busy.append(s.stats['busy_s'])
        if not rep: part.clear()
    print(f'{name}: {np.median(wait):.2f} s after the last frame (longest {max(wait):.2f}); work done while speaking {np.median(busy):.2f} s of {sec};  ' + ', '.join(f'{k} {np.median(x):.2f}' for k, x in part.items()), flush=True)
print(f'memory after reading, without the video {now() - base:.1f} GB')
