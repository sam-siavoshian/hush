"""Decode the 50 test clips of each actor with adapters trained by eval/aug_train.py. Resumable, one JSON line per
clip in /home/user/data/aug/dec/{actor}_test_{tag}.jsonl. Loads the lip models: run under the heavy lock.

  python eval/aug_decode.py --actors M007 --mode m1 --adapter NAME --tag NAME
  python eval/aug_decode.py --actors M007 --mode ens --adapter NAME --adapter2 NAME_m2 --tag ens_NAME   # the app's decoding
"""
import os, json, argparse, time
import torch
from aug_lib import *

ap = argparse.ArgumentParser()
ap.add_argument('--actors', default=','.join(TUNE)); ap.add_argument('--mode', default='m1'); ap.add_argument('--beam', type=int, default=10)
ap.add_argument('--adapter', default=''); ap.add_argument('--adapter2', default=''); ap.add_argument('--tag', required=True)
ap.add_argument('--threads', type=int, default=3); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args(); torch.set_num_threads(a.threads)
for actor in a.actors.split(','):
    ad = adapter_path(actor, a.adapter) if a.adapter else None
    ad2 = adapter_path(actor, a.adapter2) if a.adapter2 else None
    if any(p and not os.path.exists(p) for p in (ad, ad2)):
        print('missing adapter', ad, ad2); continue
    data = actor_data(actor, 'test')[:a.limit or None]
    p = dec_path(actor, a.tag)
    done = {json.loads(l)['name'] for l in open(p)} if os.path.exists(p) else set()
    todo = [d for d in data if d[0] not in done]
    if todo:
        rec = make_rec(a.mode, a.beam, ad, ad2); t0 = time.time()
        with open(p, 'a') as f:
            for name, crops, ref in todo:
                f.write(json.dumps(dict(name=name, ref=ref, T=len(crops), nbest=rec(crops, nbest=5))) + '\n'); f.flush()
        print(f'{actor} {a.tag}: {len(todo)} clips in {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB', flush=True)
        del rec
    d = read_dec(actor, a.tag)
    print(f'{actor} {a.tag}: WER {sum(e for e, _ in d.values()) / max(1, sum(w for _, w in d.values())):.4f} on {len(d)} clips', flush=True)
