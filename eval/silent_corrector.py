"""A learned feature-space 'articulation normaliser': a small temporal conv net after the visual front-end that maps
the features of reduced-articulation video back to the features of the same video at full articulation.

Label-free (no text is used): training pairs are (front-end features of an attenuated clip, features of the original).
Trained on LRS3 clips outside the A and B evaluation splits (C + D, 261 clips), attenuation by dense-flow warping with
random factor; evaluated on B with flow attenuation and on MEAD with landmark/TPS attenuation (a different operator).

  python eval/silent_corrector.py cache      # front-end features of clean and attenuated training clips
  python eval/silent_corrector.py train      # -> /home/user/data/silent/corrector.pt
Use in silent_run conditions as the inside-model op "net" (e.g. "fb:0.5|net").
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
import silent_lib as L

CACHE = f'{L.DATA}/corr_cache.pt'
BETAS = (0.4, 0.55, 0.7, 0.85)


class Corrector(nn.Module):
    def __init__(self, d=512, h=256, k=5):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(d, h, k, padding=k // 2), nn.GELU(), nn.Conv1d(h, h, k, padding=k // 2), nn.GELU(),
                                 nn.Conv1d(h, d, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('scale', torch.ones(1))

    def forward(self, f):                       # (B,T,512)
        return f + self.net((f / self.scale).transpose(1, 2)).transpose(1, 2) * self.scale


def cache():
    rd = L.Reader(light=True)
    clips = L.load_split('C') + L.load_split('D')
    out = torch.load(CACHE) if os.path.exists(CACHE) else {}
    rng = np.random.default_rng(0)
    for i, (v, _) in enumerate(clips):
        if i in out: continue
        item = dict(clean=rd.frontend(v)[0].half())
        for b in BETAS:
            method = 'fb' if rng.random() < 0.5 else 'dis'
            item[b] = rd.frontend(L.flow_mag(v, b, method))[0].half()
        out[i] = item
        if i % 20 == 19:
            torch.save(out, CACHE + '.tmp'); os.replace(CACHE + '.tmp', CACHE); print(i, flush=True)
    torch.save(out, CACHE)


def train(epochs=60, lr=1e-3, seed=0):
    torch.manual_seed(seed); torch.set_num_threads(1)
    data = torch.load(CACHE); keys = sorted(data)
    val = keys[::8]; tr = [k for k in keys if k not in val]
    scale = torch.cat([data[k]['clean'].float() for k in tr]).std()
    m = Corrector(); m.scale.fill_(float(scale))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(tr))

    def loss_of(k, b):
        tgt = data[k]['clean'].float(); src = tgt if b == 1.0 else data[k][b].float()
        return ((m(src[None])[0] - tgt) ** 2).mean() / scale ** 2, ((src - tgt) ** 2).mean() / scale ** 2

    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(tr)).tolist()
        for j in perm:
            b = (1.0,) + BETAS
            b = b[torch.randint(len(b), (1,)).item()]
            l, _ = loss_of(tr[j], b)
            opt.zero_grad(); l.backward(); opt.step(); sched.step()
        if ep % 10 == 9 or ep == epochs - 1:
            m.eval()
            with torch.no_grad():
                line = []
                for b in (1.0,) + BETAS:
                    ls = [loss_of(k, b) for k in val]
                    line.append(f'b{b}: {np.mean([float(x[0]) for x in ls]):.4f} (in {np.mean([float(x[1]) for x in ls]):.4f})')
            print(ep, '  '.join(line), flush=True)
    torch.save(m.state_dict(), f'{L.DATA}/corrector.pt')


def load():
    m = Corrector(); m.load_state_dict(torch.load(f'{L.DATA}/corrector.pt')); return m.eval()


if __name__ == '__main__':
    {'cache': cache, 'train': train}[sys.argv[1]]()
