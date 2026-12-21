"""Decode an actor's pool / test clips (or 30 LRS3 clips of other people) with a given model setup and adapter.
Inference only (run with 1 thread, no lock needed). Resumable: one JSON line per clip in
/home/user/data/selfadapt/dec/{actor}_{set}_{tag}.jsonl.

  python eval/selfadapt_decode.py --actors M007 --set pool --mode ens --beam 20 --tag ens20
  python eval/selfadapt_decode.py --actors M007 --set test --mode m1 --adapter NAME --tag NAME   # adapters/{actor}_NAME.pt
"""
import os, json, argparse, time
import torch
from selfadapt_lib import *

ap = argparse.ArgumentParser()
ap.add_argument('--actors', default='M007,W040,M005'); ap.add_argument('--set', default='test')
ap.add_argument('--mode', default='m1'); ap.add_argument('--beam', type=int, default=10)
ap.add_argument('--adapter', default=''); ap.add_argument('--adapter2', default=''); ap.add_argument('--tag', required=True)
ap.add_argument('--threads', type=int, default=1); ap.add_argument('--tta', action='store_true')
ap.add_argument('--nbest', type=int, default=10)
a = ap.parse_args(); torch.set_num_threads(a.threads)
rec = None
for actor in a.actors.split(','):
    for which in a.set.split(','):
        ad = f'{OUT}/adapters/{actor}_{a.adapter}.pt' if a.adapter else None
        ad = ad if a.mode != 'm2' or not a.adapter2 else f'{OUT}/adapters/{actor}_{a.adapter2}.pt'
        if ad and not os.path.exists(ad):
            print('missing adapter', ad); continue
        data = lrs3_data() if which == 'lrs3' else actor_data(actor, which)
        done = read_dec(actor, which, a.tag)
        todo = [d for d in data if d[0] not in done]
        if todo:
            if rec is None or ad or rec_ad:
                ad2 = f'{OUT}/adapters/{actor}_{a.adapter2}.pt' if a.adapter2 else None
                rec = make_rec(a.mode, a.beam, ad, ad2); rec_ad = ad or ad2
            t0 = time.time()
            with open(dec_path(actor, which, a.tag), 'a') as f:
                for name, crops, ref in todo:
                    nb = rec(crops, nbest=a.nbest, tta=a.tta)
                    f.write(json.dumps(dict(name=name, ref=ref, T=len(crops), nbest=nb)) + '\n'); f.flush()
            print(f'{actor} {which} {a.tag}: {len(todo)} clips in {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB', flush=True)
        d = read_dec(actor, which, a.tag)
        w = wer([d[n]['ref'] for n in d], [d[n]['nbest'][0]['text'] if d[n]['nbest'] else '' for n in d])
        print(f'{actor} {which} {a.tag}: WER {w:.4f} on {len(d)} clips', flush=True)
