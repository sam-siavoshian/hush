"""Encoder outputs of both lip models for LRS3 split C (clips 200-299 and 500-660, the ones in neither A nor B), from
the cached mouth crops (/home/user/data/roi/lrs3/<i>.npy). Writes /home/user/data/plm/enc2_C.pt in the format of
/home/user/data/enc2_cache_*.pt. Run under the heavy lock."""
import sys, os, ctypes
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.plm_lib import P, C_IDS
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL
torch.set_num_threads(2)
rec = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=True); assert rec.voting
trim = ctypes.CDLL('libc.so.6').malloc_trim
e1, e2 = [], []
for n, i in enumerate(C_IDS):
    a, b = rec.encode(np.load(f'/home/user/data/roi/lrs3/{i}.npy'))
    e1.append(a.clone()); e2.append(b.clone()); trim(0)
    if n % 20 == 0: print(n, i, a.shape, flush=True)
torch.save(dict(e1=e1, e2=e2), f'{P}/enc2_C.pt')
