"""Voiced reference statistics from LRS3 split A (tuning split): median motion amplitude and rate (silent_ref.json),
and the per-dimension std of the front-end features within a clip (feat_ref.pt), for the label-free normalisers."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, silent_lib as L
clips = L.load_split('A')
st = np.array([L.motion_stats(v) for v, _ in clips])
ref = dict(amp=float(np.median(st[:, 0])), rate=float(np.median(st[:, 1])),
           amp_q=[float(x) for x in np.percentile(st[:, 0], [10, 25, 75, 90])], rate_q=[float(x) for x in np.percentile(st[:, 1], [10, 25, 75, 90])])
json.dump(ref, open(os.path.join(L.EVAL, 'silent_ref.json'), 'w'), indent=1); print(ref)
np.save(f'{L.DATA}/stats_A.npy', st)
rd = L.Reader()
sds, mus = [], []
for v, _ in clips[:120]:
    f = rd.frontend(v)[0]; sds.append(f.std(0)); mus.append(f.mean(0))
torch.save(dict(std=torch.stack(sds).median(0).values, mean=torch.stack(mus).mean(0)), f'{L.DATA}/feat_ref.pt')
print('feat std', torch.stack(sds).median(0).values.mean())
