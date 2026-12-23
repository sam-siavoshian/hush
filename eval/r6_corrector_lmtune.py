"""Continue training the beam search's language model on open dictation-style text (Q3 of r6/corrector).

Mixes the training parts of the sources (eval/r6_corrector_split.py) with fixed shares, low constant learning
rate after a short warm-up. Saves a checkpoint every --save steps and resumes from it.

    python eval/r6_corrector_lmtune.py --steps 6000 --out /home/user/data/corr/lm_ft
"""
import argparse, os, sys, time, random, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_corrector_lm import BeamLM
from eval.r6_corrector_split import load

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=6000); ap.add_argument('--bs', type=int, default=48)
ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--save', type=int, default=250)
ap.add_argument('--mix', default='soda:0.4,wildchat:0.3,oasst:0.15,dolly:0.15')
ap.add_argument('--out', default='/home/user/data/corr/lm_ft'); ap.add_argument('--threads', type=int, default=4)
a = ap.parse_args(); torch.set_num_threads(a.threads); os.makedirs(a.out, exist_ok=True)
random.seed(0)
mix = {k: float(v) for k, v in (x.split(':') for x in a.mix.split(','))}
data = {k: load(k, 'train') for k in mix}
print({k: len(v) for k, v in data.items()}, flush=True)
blm = BeamLM(); lm = blm.lm; lm.train()
opt = torch.optim.Adam(lm.parameters(), lr=a.lr, betas=(0.9, 0.98))
ck = f'{a.out}/ckpt.pt'; step = 0
if os.path.exists(ck):
    st = torch.load(ck, map_location='cpu'); lm.load_state_dict(st['lm']); opt.load_state_dict(st['opt']); step = st['step']
    random.seed(step)
    print('resumed at step', step, flush=True)
keys, w = list(mix), np.array(list(mix.values())); w = w / w.sum()
t0, run = time.time(), []
while step < a.steps:
    src = np.random.default_rng(step).choice(len(keys), a.bs, p=w)
    texts = [random.choice(data[keys[i]]) for i in src]
    x, y, _ = blm.batch(texts)
    for g in opt.param_groups: g['lr'] = a.lr * min(1.0, (step + 1) / 200)
    _, nll, cnt = lm(x, y)
    loss = nll / cnt
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0); opt.step()
    step += 1; run.append(loss.item())
    if step % 50 == 0:
        print(f'step {step} loss/piece {np.mean(run[-50:]):.3f} {(time.time() - t0) / len(run):.2f}s/step', flush=True)
    if step % a.save == 0 or step == a.steps:
        torch.save(dict(lm=lm.state_dict(), opt=opt.state_dict(), step=step), ck + '.tmp'); os.replace(ck + '.tmp', ck)
        torch.save(lm.state_dict(), f'{a.out}/lm_step{step}.pth')
