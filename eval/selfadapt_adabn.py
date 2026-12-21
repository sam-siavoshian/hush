"""AdaBN: no labels and no gradients. Re-estimate the running mean/variance of every BatchNorm layer (visual
front-end and conformer convolution modules) on the speaker's unlabelled clips, optionally blended with the
original statistics. Inference-only cost. Saves the changed buffers as an adapter.

  python eval/selfadapt_adabn.py --actor M007 --out adabn [--alpha 1.0] [--where frontend|all]
"""
import os, argparse, json, time
import torch
from selfadapt_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('--actor', required=True); ap.add_argument('--out', default='adabn')
ap.add_argument('--alpha', type=float, default=1.0, help='share of the new statistics'); ap.add_argument('--where', default='all')
ap.add_argument('--n', type=int, default=150)
a = ap.parse_args(); torch.set_num_threads(1)
dst = f'{OUT}/adapters/{a.actor}_{a.out}.pt'
if os.path.exists(dst): raise SystemExit
rec = make_rec('m1', 10); model = rec.model; t0 = time.time()
bns = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
       and (a.where == 'all' or n.startswith('encoder.frontend'))}
old = {n: (m.running_mean.clone(), m.running_var.clone()) for n, m in bns.items()}
for m in bns.values():
    m.reset_running_stats(); m.momentum = None; m.train()      # cumulative average over all clips
with torch.no_grad():
    for _, crops, _ in actor_data(a.actor, 'pool')[:a.n]:
        model.encoder(rec.normalize(crops).unsqueeze(0), None)
sd = {}
for n, m in bns.items():
    m.eval()
    sd[n + '.running_mean'] = a.alpha * m.running_mean + (1 - a.alpha) * old[n][0]
    sd[n + '.running_var'] = a.alpha * m.running_var + (1 - a.alpha) * old[n][1]
torch.save({'main': sd}, dst)
print(json.dumps(dict(actor=a.actor, out=a.out, layers=len(bns), seconds=round(time.time() - t0), peak_gb=round(peak_gb(), 2))))
