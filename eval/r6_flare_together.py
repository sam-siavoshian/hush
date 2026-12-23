"""Wait after the last frame for Hush today, PRIMARY and SECONDARY, alternating in one process on the same
takes (this machine's speed drifts by a third between runs). FLOAT=1: 32-bit decoders. python eval/r6_flare_together.py"""
import json, os, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.openbench import DATA as OB, meta
from eval.r6_flare_lib import DATA, track
from hush.ensemble import SECOND_MODEL
from hush.flare_vote import FlareVoter
from hush.recognizer import Recognizer
from hush.stream import TakeStream
torch.set_num_threads(4); Q8 = not os.environ.get('FLOAT'); takes = []
for c in [c for c in meta('dev') if c['end'] - c['start'] >= 5.2][:6]:
    g, l = track(f'{OB}/clips/{c["id"]}.mp4', 720); takes.append([(i / 25, x, y) for i, (x, y) in enumerate(zip(g[:125], l[:125]))])
today = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=Q8); voter = FlareVoter(f'{DATA}/large/flare.pt', quantize=Q8); one = Recognizer(beam=20, quantize=Q8, flare=voter); T, W = {}, {}
both = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=Q8, flare=voter)
for r in (today, one, both): r.depth, r.small_conformers = 8.0, True       # as the app sets them
for rep in range(4):
    for i, items in enumerate(takes):
        for name in ('Hush today', 'PRIMARY, side by side', 'SECONDARY, side by side'):
            rec = dict(H=today, P=one, S=both)[name[0]]; voter.together = 'side' in name; s = TakeStream(rec, [], threading.Condition())
            for a in range(0, 125, 8): s.items += items[a:a + 8]; s.work()
            t = time.perf_counter(); c = s.mouth_crops([x[1] for x in items], [x[2] for x in items]); out = rec(c, nbest=10, features=s.features())
            if rep: T.setdefault(name, []).append(time.perf_counter() - t)
            W.setdefault((name, i), set()).add(out[0]['text'])
print(f'{"8" if Q8 else "32"}-bit decoders, {len(takes)} takes of 5 s, 3 times each: ' + '; '.join(f'{k} {np.median(v):.2f} s (longest {max(v):.2f})' for k, v in T.items()))
