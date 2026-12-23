"""How often does a check on a few held-back clips pick the better of the original, the fully trained and the halfway weights?
Resamples the finished runs of r6_objective_run.py (no new decoding): k of a speaker's 50 test clips play the held-back ones,
the choice is judged on the other clips. The model is trained on all 20 clips here; the app would train on fewer.
  python eval/r6_objective_check.py --spk S02,S03,S04,S06 --seeds 0,1,2"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r6_objective_lib as L, r6_objective_report as R


def simulate(err, words, loss, k, draws=2000, seed=0):
    """err, loss: options x clips; option 0 is the original. Returns for each rule: mean WER on the clips not held back, share of draws
    in which it takes an option that is worse than the original there, and share in which it takes the best one."""
    rng = np.random.default_rng(seed); n = err.shape[1]; res = {}
    for _ in range(draws):
        p = rng.permutation(n); h, t = p[:k], p[k:]
        w = 100 * err[:, t].sum(1) / words[t].sum(); eh, lh = err[:, h].sum(1), loss[:, h].mean(1)
        by_err = min(range(len(w)), key=lambda i: (eh[i], lh[i]))   # fewer word errors, loss breaks ties
        for name, c in dict(original=0, full=1, halfway=2, by_errors=by_err, by_loss=int(np.argmin(lh)), full_or_original=int(eh[1] <= eh[0]),
                            full_or_halfway=1 if (eh[1], lh[1]) < (eh[2], lh[2]) else 2, best=int(np.argmin(w))).items():
            res.setdefault(name, []).append((w[c], w[c] > w[0] + 1e-9, w[c] <= w.min() + 1e-9))
    return {m: np.mean(v, 0) for m, v in res.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--corpus', default='cohort'); ap.add_argument('--spk', required=True); ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--n', type=int, default=20); ap.add_argument('--log', default=''); a = ap.parse_args()
    for k in (6, 12, 20):
        out = []
        for s in a.spk.split(','):
            no = R.load(a.corpus, s, 'none', a.n)[0]
            for sd in map(int, a.seeds.split(',')):
                rs = [no] + [R.load(a.corpus, s, v, a.n)[sd] for v in ('base', 'blend50')]
                err = np.array([[x[0] for x in r['rows']] for r in rs], float); words = np.array([x[1] for x in no['rows']], float)
                h = np.array([np.mean(r['held'], 0) for r in rs]); out.append(simulate(err, words, 0.9 * h[..., 0] + 0.1 * h[..., 1], k))
        print(f'{k} held-back clips, {len(out)} trained models'); m = {q: np.mean([o[q] for o in out], 0) for q in out[0]}
        for q, v in m.items(): print(f'   {q:17} {v[0]:5.2f}% words wrong   worse than the original in {v[1]:4.0%}   best of the three in {v[2]:4.0%}')
        if a.log: L.log_result(kind=a.log, corpus=a.corpus, held=k, speakers=a.spk.split(','), result={q: [round(float(x), 3) for x in v] for q, v in m.items()})
