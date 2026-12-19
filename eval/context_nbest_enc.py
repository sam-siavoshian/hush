"""Production n-best lists (two models voting, 8-bit decoders) with a wider beam, decoded from the cached encoder
outputs of LRS3 splits A (clips 0-199) and B (300-499) (/home/user/data/enc2_cache_*.pt, made by eval/ensemble_eval.py).
Needs no video in memory. Default: beam 50, 50-best -> /home/user/data/ctx/nbest_prod_beam50.jsonl"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL
ap = argparse.ArgumentParser(); ap.add_argument('--beam', type=int, default=50); ap.add_argument('--nbest', type=int, default=50)
ap.add_argument('--threads', type=int, default=1); ap.add_argument('--out', default=None); ap.add_argument('--part', default='0/1')
a = ap.parse_args(); torch.set_num_threads(a.threads); pk, pn = map(int, a.part.split('/'))
out = a.out or f'/home/user/data/ctx/nbest_prod_beam{a.beam}.jsonl' + (f'.part{pk}' if pn > 1 else '')
meta = json.load(open('/home/user/data/ctx/meta.json'))
done = {json.loads(l)['i'] for l in open(out)} if os.path.exists(out) else set()
rec = Recognizer(device='cpu', beam=a.beam, second_model=SECOND_MODEL, quantize=True); assert rec.voting
with open(out, 'a') as f:
    for off in (0, 300):
        c = torch.load(f'/home/user/data/enc2_cache_{off}_200.pt')
        for k, (e1, e2) in enumerate(zip(c['e1'], c['e2'])):
            i = off + k
            if i in done or i % pn != pk: continue
            t0 = time.time(); nb = rec.decode((e1, e2), a.nbest)
            f.write(json.dumps(dict(i=i, ref=meta[i]['ref'], nbest=nb, sec=round(time.time() - t0, 2))) + '\n'); f.flush()
            print(i, round(time.time() - t0, 1), meta[i]['ref'], '|', nb[0]['text'] if nb else '', flush=True)
