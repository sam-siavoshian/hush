"""What does the known lag of the picture in FOSDEM recordings cost (r6/opentrain: 0.1-0.15 s late)? The dev webcam clips cut again from the source with
the pictures taken 0.12 s later, same text, both models, app defaults. One value, no search.

  python eval/r6_openbench_offset.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, meta, cut, as_camera, decode, read_run, wer, boot
D, SHIFT = f'{DATA}/offset', 0.12


def one(c):
    from eval.e2e_cremad import HushPipeline
    for s in (0, SHIFT):
        p = f'{D}/{c["id"]}.{s}.npy'
        if os.path.exists(p): continue
        try: x = HushPipeline().crops(*as_camera(*cut(c['media'], c['start'] + s, c['end'] + s)))
        except Exception as e: print(c['id'], str(e)[:80], flush=True); return
        if x is not None: np.save(p, x)


if __name__ == '__main__':
    os.makedirs(D, exist_ok=True); C = [c for c in meta('dev') if c['kind'] == 'webcam']
    from multiprocessing import get_context
    with get_context('spawn').Pool(5) as p: p.map(one, C, chunksize=4)
    C = [c for c in C if all(os.path.exists(f'{D}/{c["id"]}.{s}.npy') for s in (0, SHIFT))]; R = {}
    for s in (0, SHIFT): out = f'{DATA}/runs/offset_{s}.jsonl'; decode('dev', 'both', out, [dict(c, crops=np.load(f'{D}/{c["id"]}.{s}.npy')) for c in C]); R[s] = read_run(out, C)
    m = {r['id']: r['err'] for r in R[0]}; x = [dict(r, base=m[r['id']]) for r in R[SHIFT]]; q = lambda z: wer(z) - wer(z, 'base'); print(f'{len(x)} webcam clips: as published {wer(R[0]):.1f}, pictures {SHIFT} s later {wer(x):.1f}, change {q(x):+.1f} (%+.1f to %+.1f)' % boot(x, q))
