"""The lip model's front-end output (512 per 25 fps frame) for the crops of eval/r6_activity_prep.py.
  python eval/r6_activity_fe.py cremad|nasa part[,part] [n]      (resumable)"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval import r6_activity_lib as L
from hush.stream import frontend
from hush.recognizer import Recognizer
sub, parts = sys.argv[1], sys.argv[2].split(','); n = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
torch.set_num_threads(int(os.environ.get('T', 2))); rec = Recognizer(beam=1, second_model=None); enc = rec.model.encoder
ks = [k for p in parts for k in L.keys(sub, p)]; np.random.default_rng(0).shuffle(ks); t = time.time(); fr = 0
for i, k in enumerate(ks[:n]):
    out = f'{L.OUT}/{sub}/{k}.fe.npy'
    if os.path.exists(out): continue
    c = np.load(f'{L.OUT}/{sub}/{k}.npy'); o = []
    with torch.no_grad():
        for a in range(0, len(c), 100):
            lo, hi = max(0, a - 2), min(len(c), a + 102); o.append(frontend(enc, c[lo:hi])[a - lo:a - lo + min(100, len(c) - a)].numpy())
    np.save(out, np.concatenate(o).astype(np.float16)); fr += len(c)
    if i % 100 == 0: print(i, len(ks), f'{(time.time() - t) / max(fr, 1) * 1e3:.1f} ms/frame', flush=True)
print('done')
