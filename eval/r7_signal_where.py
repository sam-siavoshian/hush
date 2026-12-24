"""Exploratory, after r7_signal_known.py: where in the video does the network see P against B and T against D, and is it one thing (voicing) or a habit of this data?
  python eval/r7_signal_where.py encode --procs 4      # encoder features with parts of the video held still
  python eval/r7_signal_where.py test
Kept still: the last (first) moving picture is repeated, so the timing and look of that part are gone. The cut is the visible opening of the lips."""
import argparse, contextlib, io, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
OUT = '/home/user/data/r7sig/where'
VAR = {'whole video': (-999, 999), 'only up to the opening': (-999, 0), 'only from the opening on': (0, 999), 'only 0.2 s either side': (-5, 5), 'only the last 0.2 s before': (-5, 0), 'only the first 0.2 s after': (0, 5)}


def load():
    with contextlib.redirect_stdout(io.StringIO()): import eval.r7_signal_blood as B
    return B


def encode(part, procs):
    import cv2, torch
    from eval.e2e_cremad import HushPipeline, read_video
    from eval.selfadapt_lib import _mmap_load
    from hush.recognizer import Recognizer
    _mmap_load(); torch.set_num_threads(1); cv2.setNumThreads(1); rec = Recognizer(beam=5); hp = HushPipeline()
    J = [x.split() for x in open(OUT + '/jobs.txt')]
    for n, e in J[part::procs]:
        f = f'{OUT}/{n}.npz'; e = int(e)
        if os.path.exists(f): continue
        x = hp.crops(*read_video(f'/home/user/data/lombard/front/lombardgrid/front/{n}.mov')); r = {}
        if x is None: continue
        for v, (a, b) in VAR.items():
            i = np.clip(np.arange(len(x)), max(0, e + a), min(len(x) - 1, e + b)); q = rec.encode(x[i]); q = q[0] if isinstance(q, tuple) else q
            r[v] = q[np.clip(np.arange(e - 6, e + 11), 0, len(q) - 1)].numpy().astype(np.float16)
        np.savez(f, **r)


def test():
    B = load(); rng = np.random.default_rng(0); y = np.isin(B.L, ['p', 't']); keep = np.isin(B.L, list('pbtd')) & np.array([os.path.exists(f'{OUT}/{d["name"]}.npz') for d in B.D]); I = np.flatnonzero(keep)
    Z = [np.load(f'{OUT}/{B.D[i]["name"]}.npz') for i in I]; y, s, L = y[I], B.S[I], B.L[I]; lip = np.isin(L, ['p', 'b'])
    def line(n, p, y, s):
        u = np.unique(s); ids = [np.flatnonzero(s == v) for v in u]; w = [np.concatenate([ids[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(1000)]
        print('  %-44s%.3f (%.3f to %.3f)' % (n, B.auc(p, y), *np.percentile([B.auc(p[k], y[k]) for k in w], [2.5, 97.5])))
    for v in VAR:
        E = np.stack([z[v] for z in Z]).astype(np.float32).reshape(len(Z), -1); print(v)
        for n, k in (('P from B', lip), ('T from D', ~lip)): line(n, B.oof(E[k], y[k].astype(float), s[k]), y[k], s[k])
        if v != 'whole video': continue
        fold = {u: i % 10 for i, u in enumerate(np.random.default_rng(1).permutation(np.unique(s)))}; f = np.array([fold[u] for u in s])      # learned on one pair and other people, read on the other pair
        for n, a in (('P from B, learned only on T and D', ~lip), ('T from D, learned only on P and B', lip)):
            p = np.zeros(len(y))
            for k in range(10): p[(f == k) & ~a] = B.ridge(E[(f != k) & a], y[(f != k) & a].astype(float), E[(f == k) & ~a], 1.)
            line(n, p[~a], y[~a], s[~a])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what'); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--part', type=int, default=-1); a = ap.parse_args()
    if a.what == 'test': test()
    elif a.part >= 0: encode(a.part, a.procs)
    else:
        os.makedirs(OUT, exist_ok=True); B = load()
        with open(OUT + '/jobs.txt', 'w') as f: f.writelines(f'{d["name"]} {d["e"]}\n' for d in B.D if d['let'] in 'pbtd')
        sys.exit(max(p.wait() for p in [subprocess.Popen([sys.executable, __file__, 'encode', '--procs', str(a.procs), '--part', str(i)]) for i in range(a.procs)]))
