"""Per-clip difficulty known before the beam search, from the cached encoder outputs (eval/r6_corrector_decode.py):
mean CTC entropy per frame and greedy CTC confidence (mean top probability over frames whose top token is not blank),
for each of the two models and their average. Output: {clip: {feature: value}} as JSON.

    python eval/r6_corrector_clipconf.py --run /home/user/data/corr/real_obdev --out /home/user/data/corr/clipconf_obdev.json
"""
import argparse, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); torch.set_num_threads(2)
from eval.mbr_lib import load_decoders
rec, _ = load_decoders(20, quantize=False)
out = {}
with torch.no_grad():
    for l in open(a.run + '.jsonl'):
        name = json.loads(l)['name']
        if name in out: continue
        e = torch.load(f'{a.run}_enc/{name}.pt')
        f = {}
        for k, (m, x) in enumerate(((rec.model, e['e1']), (rec.model2, e['e2'])), 1):
            lp = m.ctc.log_softmax(x.float().unsqueeze(0))[0]                       # (T, V)
            p = lp.exp()
            f[f'ent{k}'] = float(-(p * lp).sum(-1).mean())
            top, arg = p.max(-1)
            nb = arg != 0
            f[f'conf{k}'] = float(top[nb].mean()) if nb.any() else 0.0
            f[f'blank{k}'] = float((~nb).float().mean())
        f['ent'] = (f['ent1'] + f['ent2']) / 2; f['conf'] = (f['conf1'] + f['conf2']) / 2
        out[name] = f
json.dump(out, open(a.out, 'w'))
print(len(out), 'clips')
