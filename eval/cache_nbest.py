"""Decode LRS3 test clips once and cache the n-best lists (for cheap re-ranking experiments)."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.bench import load_clips
from hush.recognizer import Recognizer
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=200); ap.add_argument('--offset', type=int, default=0)
ap.add_argument('--beam', type=int, default=40); ap.add_argument('--out', default='eval/nbest_lrs3.jsonl')
a = ap.parse_args(); torch.set_num_threads(4)
rec = Recognizer(beam=a.beam)
done = set()
if os.path.exists(a.out):
    done = {json.loads(l)['i'] for l in open(a.out)}
clips = load_clips(a.n, a.offset)
with open(a.out, 'a') as f:
    for i, (v, ref) in enumerate(clips):
        i += a.offset
        if i in done: continue
        t0 = time.time(); nb = rec(v, nbest=20)
        f.write(json.dumps(dict(i=i, ref=ref, nbest=nb, sec=round(time.time() - t0, 2), frames=len(v))) + '\n'); f.flush()
        print(i, round(time.time() - t0, 1), ref, '|', nb[0]['text'] if nb else '', flush=True)
