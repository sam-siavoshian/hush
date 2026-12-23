"""Q3: how well does the beam's language model know dictation-style text? Loss per word on held-out sentences of
each source (eval/r6_corrector_split.py test part), for the shipped LM and for fine-tuned / interpolated copies.

    python eval/r6_corrector_lmeval.py --n 2000 [--ckpt path.pth ...] [--interp 0.5]
Prints nats per word (sum of piece log-probs incl. end of sentence / number of words) and a paired bootstrap
interval of the difference against the shipped LM.
"""
import argparse, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_corrector_lm import BeamLM, load_lm
from eval.r6_corrector_split import load, SOURCES


def interp_state(a, b, w):
    return {k: (1 - w) * a[k] + w * b[k] for k in a}


def boot(d, n=2000, seed=0):
    r = np.random.default_rng(seed); i = r.integers(0, len(d), (n, len(d)))
    m = d[i].mean(1); return np.percentile(m, [2.5, 97.5])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--ckpt', nargs='*', default=[]); ap.add_argument('--interp', type=float, nargs='*', default=[])
    ap.add_argument('--extra', nargs='*', default=[], help='name=path of a text file, one sentence per line')
    ap.add_argument('--threads', type=int, default=4); a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sets = {s: load(s, 'test', limit=a.n) for s in SOURCES}
    for e in a.extra:
        k, p = e.split('='); sets[k] = [l.strip().split('\t')[-1] for l in open(p) if l.strip()][:a.n]
    base = BeamLM()
    orig = {k: v.clone() for k, v in base.lm.state_dict().items()}
    nw = {k: np.array([len(s.split()) for s in v]) for k, v in sets.items()}
    ref = {k: base.logprob(v) for k, v in sets.items()}
    for k in sets:
        print(f'shipped  {k:9s} n={len(sets[k])} nats/word {-ref[k].sum() / nw[k].sum():.3f}', flush=True)
    for c in a.ckpt:
        ft = torch.load(c, map_location='cpu')
        for w in (a.interp or [1.0]):
            base.lm.load_state_dict(interp_state(orig, ft, w))
            for k in sets:
                lp = base.logprob(sets[k]); d = (lp - ref[k]) / nw[k].mean()  # gain in log-prob per word, positive = better
                lo, hi = boot(d)
                print(f'{os.path.basename(c)} w={w} {k:9s} nats/word {-lp.sum() / nw[k].sum():.3f}  '
                      f'gain {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]', flush=True)
        base.lm.load_state_dict(orig)
