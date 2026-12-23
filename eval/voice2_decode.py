"""Decode an actor's 50 frozen test clips. Unlike eval/voice_decode.py the two models' adapters are named
separately, so the main model can come from one recipe and the second model from another. Resumable; one JSON line
per clip in /home/user/data/voice2/dec/{actor}_{tag}.jsonl. Run under the heavy lock.

  python eval/voice2_decode.py --actors M009 --mode m1 --main d150e2 --tag d150e2
  python eval/voice2_decode.py --actors M009 --mode ens --main d150 --second b20_m2 --tag ens_split   # voice clips for the main model only
"""
import argparse
import torch
from voice2_lib import *
import selfadapt_lib as S

ap = argparse.ArgumentParser(); ap.add_argument('--actors', required=True); ap.add_argument('--mode', default='m1')
ap.add_argument('--main', default=''); ap.add_argument('--second', default=''); ap.add_argument('--tag', required=True)
ap.add_argument('--threads', type=int, default=3)
a = ap.parse_args(); torch.set_num_threads(a.threads)
for actor in a.actors.split(','):
    out = f'{V2}/dec/{actor}_{a.tag}.jsonl'
    done = {json.loads(l)['name'] for l in open(out)} if os.path.exists(out) else set()
    todo = [k for k in S.frozen_split(actor)['test'] if k not in done and os.path.exists(f'{CROPS}/{actor}/{k}.npy')]
    if not todo:
        continue
    ad = find('adapters', f'{actor}_{a.main}.pt') if a.main else None
    ad2 = find('adapters', f'{actor}_{a.second}.pt') if a.second else None
    assert (ad is None or os.path.exists(ad)) and (ad2 is None or os.path.exists(ad2)), (ad, ad2)
    assert a.mode != 'ens' or bool(ad) == bool(ad2)
    rec = S.make_rec(a.mode, 10, ad, ad2)
    t0 = time.time()
    with open(out, 'a') as f:
        for k in todo:
            c = crops(actor, k)
            f.write(json.dumps(dict(name=k, T=len(c), nbest=rec(c, nbest=10))) + '\n'); f.flush()
    print(f'{actor} {a.tag}: {len(todo)} clips in {time.time() - t0:.0f}s, peak {S.peak_gb():.2f} GB', flush=True)
    del rec
