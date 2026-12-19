"""Cache Hush's production n-best (two models voting, beam 20, 8-bit decoders) on LRS3 test splits, for the USR
rescoring experiment (eval/usr_rescore.py). Split A = clips 0-199, split B = clips 300-499."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.usr_clips import load as load_split
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=200); ap.add_argument('--offset', type=int, default=0)
ap.add_argument('--nbest', type=int, default=10); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--out', default=None)
a = ap.parse_args(); torch.set_num_threads(a.threads)
out = a.out or f'/home/user/data/usr/nbest_prod_{a.offset}_{a.n}.jsonl'
rec = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=True)
assert rec.voting, 'second model not loaded'
done = {json.loads(l)['i'] for l in open(out)} if os.path.exists(out) else set()
clips = load_split({0: 'A', 300: 'B'}[a.offset]); assert a.n == len(clips)
with open(out, 'a') as f:
    for i, (v, ref) in enumerate(clips):
        i += a.offset
        if i in done: continue
        t0 = time.time(); nb = rec(v, nbest=a.nbest)
        f.write(json.dumps(dict(i=i, ref=ref.strip(), nbest=nb, sec=round(time.time() - t0, 2), frames=len(v))) + '\n'); f.flush()
        print(i, round(time.time() - t0, 1), ref.strip(), '|', nb[0]['text'] if nb else '', flush=True)
