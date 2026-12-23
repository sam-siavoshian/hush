"""Same hypotheses and scores as espnet's beam search? And how long does each take?

    python eval/r6_speed_parity.py [--kind crema] [--q8] [--ref]     # --ref: (re)compute the reference first

Uses the cached encoder outputs of eval/r6_speed_data.py. Prints per clip set: how many clips have the same best text,
the same 10-best texts in the same order, the largest score difference, and seconds per sentence.
"""
import argparse, glob, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_speed_data import OUT, load, encoded
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer


def hyps(rec, enc, fn):
    rec.beam_search_fn = fn
    t = time.perf_counter(); h = rec.decode(enc); return h, time.perf_counter() - t


def compare(ref, new):
    a, b = [h['text'] for h in ref], [h['text'] for h in new]
    sb = {h['text']: h for h in new}
    d = [abs(h['score'] - sb[h['text']]['score']) for h in ref if h['text'] in sb]
    return dict(best=a[:1] == b[:1], list=a == b, set=set(a) == set(b), diff=max(d) if d else float('nan'),
                missing=len(set(a) - set(b)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--kind'); ap.add_argument('--q8', action='store_true')
    ap.add_argument('--ref', action='store_true'); ap.add_argument('--beam', type=int, default=20)
    ap.add_argument('--stride', type=int, default=1); ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--words', default=''); ap.add_argument('--single', action='store_true'); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--parallel', type=int, default=-1, help='networks side by side: 1, 0, -1 = measured'); ap.add_argument('--shard', default='0/1')
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    rec = Recognizer(beam=a.beam, second_model=None if a.single else SECOND_MODEL, quantize=a.q8, vocabulary=[w for w in a.words.split(',') if w])
    i, shards = map(int, a.shard.split('/'))      # with --ref: several processes on a thread each (scores, not times)
    clips = load(a.kind)[::a.stride][i::shards]
    path = f'{OUT}/ref_b{a.beam}{"_q8" if a.q8 else ""}{"_v" if a.words else ""}{"_s" if a.single else ""}'
    ref = {}
    for f in glob.glob(path + '.[0-9]*.pkl'): ref.update(pickle.load(open(f, 'rb')))
    if a.ref:
        rec.fast_search = False
        for n, k, c, r in clips:
            if n in ref: continue
            e = encoded(n); e = e[0] if a.single else e
            t = time.perf_counter(); h = rec.decode(e); ref[n] = (h, time.perf_counter() - t)
        pickle.dump(ref, open(f'{path}.{i}of{shards}.pkl', 'wb')); sys.exit()
    rec.fast_search = True; import hush.beam; hush.beam.PARALLEL = None if a.parallel < 0 else bool(a.parallel); ev = st = 0
    out = {}
    for n, k, c, r in clips:
        if n not in ref: continue
        e = encoded(n); e = e[0] if a.single else e
        t = time.perf_counter(); h = rec.decode(e); dt = time.perf_counter() - t
        q = rec._fast[2].stats; ev += q['evaluated']; st += q['steps']
        m = compare(ref[n][0], h); m.update(t=dt, t0=ref[n][1], sec=len(c) / 25)
        out.setdefault(k, []).append(m)
        if a.verbose and not m['list']:
            print(n, m)
            for x, y in zip(ref[n][0], h): print(f"   {x['score']:9.4f} {x['text']}   |   {y['score']:9.4f} {y['text']}")
    print(f'{ev / st:.1f} hypotheses evaluated a step')
    for k, L in list(out.items()) + [('all', sum(out.values(), []))]:
        f = lambda q: np.mean([m[q] for m in L])
        print(f"{k:8s} n={len(L):3d}  best text same {sum(m['best'] for m in L)}  list same {sum(m['list'] for m in L)}  "
              f"set same {sum(m['set'] for m in L)}  max score diff {np.nanmax([m['diff'] for m in L]):.1e}  "
              f"seconds {f('t0'):.3f} -> {f('t'):.3f} ({f('t0') / f('t'):.1f}x)  video {f('sec'):.1f} s", flush=True)
