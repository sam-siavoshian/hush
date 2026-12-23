"""Features from inside the encoders, before the sentence context has done its work: the front-end's output (each frame and
its neighbours only) and the conformer after 4 and 8 of 12 layers. 16-bit, one file per clip. Resumable.
    lane.sh short .venv/bin/python eval/r6_lattice_mid.py --model 1 --split A      -> OUT/mid/{f1,l41,l81}/<clip>.npy"""
import sys, os, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_lattice_lib import OUT, Data
ap = argparse.ArgumentParser(); ap.add_argument('--model', type=int, default=1); ap.add_argument('--split', default='A'); ap.add_argument('--budget', type=float, default=640)
a = ap.parse_args(); torch.set_num_threads(1); T0 = time.time()
from hush.recognizer import Recognizer, B
from hush.ensemble import map_keys, SECOND_MODEL
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
import json, argparse as ag
conf = json.load(open(f'{B}/models/LRS3_V_WER19.1/model.json')); conf = conf if isinstance(conf, dict) else conf[2]
net = E2E(5049, ag.Namespace(**conf)); net.decoder = None
sd = torch.load(f'{B}/models/LRS3_V_WER19.1/model.pth' if a.model == 1 else SECOND_MODEL, map_location='cpu', mmap=True, weights_only=True)
if a.model == 2: sd = map_keys(sd)
net.load_state_dict({k: v for k, v in sd.items() if k.startswith('encoder.')}, strict=False, assign=True); enc = net.encoder.eval(); got = {}
enc.frontend.register_forward_hook(lambda m, i, o: got.__setitem__('f', o))
for k in (4, 8): enc.encoders[k - 1].register_forward_hook(lambda m, i, o, k=k: got.__setitem__(f'l{k}', o[0]))
D = Data(a.split); worst = 0; n = 0
for k in ('f', 'l4', 'l8'): os.makedirs(f'{OUT}/mid/{k}{a.model}', exist_ok=True)
with torch.no_grad():
    for c in D.clips:
        i = c['i']; last = f'{OUT}/mid/l8{a.model}/{i}.npy'
        if os.path.exists(last): n += 1; continue
        if time.time() - T0 > a.budget: break
        y = enc(Recognizer.normalize(np.load(f'/home/user/data/roi/lrs3/{i}.npy')).unsqueeze(0), None)[0][0]
        worst = max(worst, float((y - D.enc(i)[a.model - 1]).abs().max()))
        for k in ('f', 'l4', 'l8'):
            x = got[k]; x = x[0] if isinstance(x, tuple) else x
            np.save(f'{OUT}/mid/{k}{a.model}/{i}.tmp.npy', x[0].numpy().astype(np.float16)); os.replace(f'{OUT}/mid/{k}{a.model}/{i}.tmp.npy', f'{OUT}/mid/{k}{a.model}/{i}.npy')
        n += 1
print(f'model {a.model} split {a.split}: done {n} of {len(D.clips)}; largest difference from the cached encoder output {worst:.4f}; {time.time() - T0:.0f} s', flush=True)
