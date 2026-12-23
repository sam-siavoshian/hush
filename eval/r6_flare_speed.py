"""Seconds per part for a sentence of S seconds on this machine's cores: front-end (can run while the person speaks),
conformer, beam search; 32-bit and 8-bit linear layers. python eval/r6_flare_speed.py base|large [threads]"""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, glob
from eval.r6_flare_lib import DATA
from hush.flare import Flare
from hush.recognizer import _quantize
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
z = [np.load(f) for f in sorted(glob.glob('/home/user/data/store_cremad/*.npz'))[:12]]
lip, face = (np.concatenate([x[k] for x in z]) for k in ('lip', 'face'))
med = lambda f, n=5: sorted((lambda t: (f(), time.perf_counter() - t)[1])(time.perf_counter()) for _ in range(n))[n // 2]
m = Flare.load(f'{DATA}/{sys.argv[1]}/flare.pt')
with torch.inference_mode():
    for q in ('float', '8-bit decoder', '8-bit all'):
        if q == '8-bit decoder': _quantize(m.decoder)
        if q == '8-bit all': _quantize(m.layers); _quantize(m.frontend)
        for sec in (2.6, 5):
            n = int(sec * 25); a, b = m.normalize(lip[:n]), m.normalize(face[:n])
            fl, ff = m.frontend(a), m.frontend(b); e = m.encode_features(fl, ff); one = m.normalize(lip[:12])
            r = [med(lambda: m.frontend(a)), med(lambda: m.encode_features(fl, ff)), med(lambda: m.beam(e, 20), 3), med(lambda: m.beam(e, 10), 3), med(lambda: m.frontend(one))]
            print(f'{sys.argv[1]} {q:13s} {sec} s: front-end {r[0]:.2f} per stream, conformer {r[1]:.2f}, beam 20 {r[2]:.2f}, beam 10 {r[3]:.2f}; '
                  f'all, both streams, beam 20: {2 * r[0] + r[1] + r[2]:.2f}; after the last frame if front-ends stream: {2 * r[4] + r[1] + r[2]:.2f}  ({len(m.beam(e, 20)[0][1])} pieces)', flush=True)
