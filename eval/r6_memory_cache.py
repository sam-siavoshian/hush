"""Encoder outputs of both models for every clip of a speaker (untrained models), so memory experiments need only decode.
  python eval/r6_memory_cache.py grid|cohort s2,s3,...|all|tune|test|background  [shard/n [threads]]   -> /home/user/data/memory/grid/s2.pt
  python eval/r6_memory_cache.py grid s16,s17 0/2 1 50      the same after today's fine-tuning (hush.adapt.adapt_models) on the
      speaker's first 50 pool sentences -> /home/user/data/memory/grid_ft50/s16.pt  (the decoder is not trained, so it fits too)
File (cohort: also part = test|rec20|train): {clip: dict(text, e1, e2 (T,768 half), h1, h2 (L+1,768 half), y (L+1), a1, a2 (T))}
"""
import os, sys, time, glob
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch
OUT = '/home/user/data/memory'


def grid_clips(spk):
    from eval.r6_memory_grid import text, OUT as C
    z = np.load(f'{C}/{spk}.npz')
    return [(k, z[k], text(k.split('_')[0])) for k in z.files]


def cohort_module():
    """eval/cohort.py of the branch r6/cohort: from this checkout once merged, else from a worktree at $HUSH_COHORT_CODE."""
    import importlib.util
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); f = next(p for p in (f'{d}/eval/cohort.py' for d in (here, os.environ.get('HUSH_COHORT_CODE', '/home/user/cohort_wt'))) if os.path.exists(p))
    m = importlib.util.module_from_spec(importlib.util.spec_from_file_location('cohort', f)); m.__spec__.loader.exec_module(m); return m


def cohort_clips(spk):
    cohort = cohort_module()
    return [(k, c, t, p) for p in cohort.SPLITS for k, c, t in cohort.load(spk, p)]


def main(kind, which, shard='0/1', threads=1, ft=0):
    torch.set_num_threads(int(threads)); ft = int(ft)
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from hush.adapt import Tokenizer, adapt_models
    from r6_memory_core import states
    from eval.r6_memory_lib import split
    rec = Recognizer(beam=1, second_model=SECOND_MODEL); tok = Tokenizer(rec.token_list); clips = dict(grid=grid_clips, cohort=cohort_clips)[kind]
    dst = f'{OUT}/{kind}' + (f'_ft{ft}' if ft else ''); os.makedirs(dst, exist_ok=True)
    if kind == 'cohort' and which in ('all', 'tune', 'test', 'background'):
        which = ','.join(cohort_module().speakers(which))
    if which == 'all': which = ','.join(sorted((os.path.basename(f)[:-4] for f in glob.glob('/home/user/data/lombardgrid/crops/s*.npz') if 'tmp' not in f), key=lambda s: int(s[1:])))
    i, n = map(int, shard.split('/'))
    for spk in which.split(',')[i::n]:
        out = f'{dst}/{spk}.pt'
        if os.path.exists(out): continue
        C, d, t0, tr = clips(spk), {}, time.time(), 0
        if ft:
            by = {c[0]: c for c in C}; pool = split({k: dict(text=c[2], **(dict(part=c[3]) if len(c) > 3 else {})) for k, c in by.items()})[0]
            adapt_models(rec, [by[k][1:3] for k in pool[:ft]]); tr = time.time() - t0
        for k, c, t, *p in C:
            ys = tok(t); e = rec.encode(c); r = dict(text=t, **(dict(part=p[0]) if p else {}))
            for j, (m, x) in enumerate(zip(rec.models(), e), 1):
                h, y, a = states(m, x, ys)
                r.update({f'e{j}': x.half(), f'h{j}': h.half(), f'a{j}': a, 'y': y})
            d[k] = r
        torch.save(d, out + '.tmp'); os.replace(out + '.tmp', out)
        print(spk, len(d), f'training {tr:.0f} s, encoding {time.time() - t0 - tr:.0f} s', flush=True)


if __name__ == '__main__': main(*sys.argv[1:])
