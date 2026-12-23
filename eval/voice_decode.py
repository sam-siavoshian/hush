"""Decode an actor's 50 frozen test clips with an adapter from voice_train.py. Resumable, one JSON line per clip in
/home/user/data/voice/dec/{actor}_{tag}.jsonl. Run under the heavy lock.

  python eval/voice_decode.py --actors M007 --mode m1 --adapter c150 --tag c150
  python eval/voice_decode.py --actors M007 --mode ens --adapter c150 --tag ens_c150   # second model from c150_m2
"""
import argparse
import torch
from voice_lib import *
import selfadapt_lib as S

ap = argparse.ArgumentParser(); ap.add_argument('--actors', required=True); ap.add_argument('--mode', default='m1')
ap.add_argument('--adapter', default=''); ap.add_argument('--tag', required=True); ap.add_argument('--threads', type=int, default=3)
ap.add_argument('--set', default='test')
a = ap.parse_args(); torch.set_num_threads(a.threads)
for actor in a.actors.split(','):
    out = f'{V}/dec/{actor}_{a.tag}.jsonl'
    done = {json.loads(l)['name'] for l in open(out)} if os.path.exists(out) else set()
    todo = [k for k in S.frozen_split(actor)[a.set] if k not in done and os.path.exists(f'{CROPS}/{actor}/{k}.npy')]
    if not todo:
        continue
    ad = f'{V}/adapters/{actor}_{a.adapter}.pt' if a.adapter else None
    rec = S.make_rec(a.mode, 10, ad, ad[:-3] + '_m2.pt' if ad and a.mode == 'ens' else None)
    t0 = time.time()
    with open(out, 'a') as f:
        for k in todo:
            c = crops(actor, k)
            f.write(json.dumps(dict(name=k, T=len(c), nbest=rec(c, nbest=10))) + '\n'); f.flush()
    print(f'{actor} {a.tag}: {len(todo)} clips in {time.time() - t0:.0f}s, peak {S.peak_gb():.2f} GB', flush=True)
    del rec
