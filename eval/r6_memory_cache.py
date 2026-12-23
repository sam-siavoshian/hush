"""Encoder outputs of both models for every clip of a speaker (untrained models), so memory experiments need only decode.
  python eval/r6_memory_cache.py grid s2,s3,...|all  [shard/n]    -> /home/user/data/memory/grid/s2.pt
File: {clip: dict(text, e1, e2 (T,768 half), h1, h2 (L+1,768 half), y (L+1), a1, a2 (T))}
"""
import os, sys, time, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
OUT = '/home/user/data/memory'


def grid_clips(spk):
    from eval.r6_memory_grid import text, OUT as C
    z = np.load(f'{C}/{spk}.npz')
    return [(k, z[k], text(k.split('_')[0])) for k in z.files]


def main(kind, which, shard='0/1', threads=1):
    torch.set_num_threads(int(threads))
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from hush.adapt import Tokenizer
    from hush.memory import states
    rec = Recognizer(beam=1, second_model=SECOND_MODEL); tok = Tokenizer(rec.token_list)
    os.makedirs(f'{OUT}/{kind}', exist_ok=True)
    if which == 'all': which = ','.join(sorted((os.path.basename(f)[:-4] for f in glob.glob('/home/user/data/lombardgrid/crops/s*.npz') if 'tmp' not in f), key=lambda s: int(s[1:])))
    i, n = map(int, shard.split('/'))
    for spk in which.split(',')[i::n]:
        out = f'{OUT}/{kind}/{spk}.pt'
        if os.path.exists(out): continue
        d, t0 = {}, time.time()
        for k, c, t in grid_clips(spk):
            ys = tok(t); e = rec.encode(c); r = dict(text=t)
            for j, (m, x) in enumerate(zip(rec.models(), e), 1):
                h, y, a = states(m, x, ys)
                r.update({f'e{j}': x.half(), f'h{j}': h.half(), f'a{j}': a, 'y': y})
            d[k] = r
        torch.save(d, out + '.tmp'); os.replace(out + '.tmp', out)
        print(spk, len(d), round(time.time() - t0), 's', flush=True)


if __name__ == '__main__': main(*sys.argv[1:])
