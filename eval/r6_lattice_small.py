"""Few numbers together (follow-up of eval/r6_lattice_judge.py): today's score + a small set, weights found by coordinate
search on the word errors of the training talks. Folds by talk; the numbers were short-listed on A and C, so A and C are
optimistic about the SET (not about the weights); split B decides.   .venv/bin/python eval/r6_lattice_small.py [--k 10]"""
import sys, os, argparse, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--k', type=int, default=10)
if __name__ == '__main__': a = ap.parse_args(); sys.argv = sys.argv[:1]
from eval.r6_lattice_judge import load, durations, features, boot_diff
G = [0, .1, .2, .3, .45, .6, .8, 1.0, 1.3]


def prepare(C, folds=5):
    durs = {f: durations([c for c in C if c['fold'] != f]) for f in range(folds)}
    for c in C: c['f'] = features(c, durs[c['fold']])
    names = [k for k in C[0]['f'] if k != '_base']
    return {k: np.mean([np.std(c['f']['_base']) for c in C]) / max(np.mean([np.std(c['f'][k]) for c in C]), 1e-9) for k in names}


def pick(c, ks, w, scale):
    return int(np.argmax(c['f']['_base'] + sum(x * scale[k] * c['f'][k] for k, x in zip(ks, w))))


def search(tr, ks, scale, sign):
    """Coordinate search from zero; among equals the smaller weight."""
    cost = lambda w: (sum(c['err'][pick(c, ks, w, scale)] for c in tr), sum(map(abs, w)))
    w = [0.0] * len(ks); best = cost(w)
    for _ in range(4):
        old = list(w)
        for j in range(len(ks)):
            for g in G:
                q = list(w); q[j] = g * sign[j]; v = cost(q)
                if v < best: best, w = v, q
        if w == old: break
    return w


if __name__ == '__main__':
    C = load('AC', a.k); scale = prepare(C); n = np.array([c['n'] for c in C], float); base = np.array([c['err'][0] for c in C])
    sel = {s: np.array([c['split'] == s for c in C]) for s in 'AC'}
    print(f'{len(C)} clips, first {a.k} sentences, today {100 * base.sum() / n.sum():.2f}%, best pick {100 * sum(c["err"].min() for c in C) / n.sum():.2f}%')
    lo, pc, ha, ph, lm, nv = 'lower decoder per word', 'pieces', 'two halves apart', 'phoneme reader lin', 'lm', 'no video (language prior)'
    bd = 'both decoders (control)'
    for ks in ([bd], [bd, lo], [bd, ha], [bd, ph], [bd, pc], [bd, nv], [lo], [pc], [ha], [ph], [lo, pc], [lo, ha], [lo, ph], [ha, ph], [pc, ph], [pc, ha], [lo, pc, ph], [lo, pc, ha, ph], [lo, pc, ha, ph, lm], [lo, pc, ha, ph, nv]):
        sign = [-1 if k in (lm, nv) else 1 for k in ks]; e = np.zeros(len(C)); ws = []
        for f in range(5):
            w = search([c for c in C if c['fold'] != f], ks, scale, sign); ws.append(w)
            for x, c in enumerate(C):
                if c['fold'] == f: e[x] = c['err'][pick(c, ks, w, scale)]
        d = boot_diff(e, base, n); w = search(C, ks, scale, sign)
        print(f'  {" + ".join(ks):95s} ' + '  '.join(f'{s} {100 * (e - base)[m].sum() / n[m].sum():+.2f}' for s, m in sel.items()) + f'  all {100 * (e - base).sum() / n.sum():+.2f} [{d[0]:+.2f}, {d[1]:+.2f}]  better/worse {int((e < base).sum())}/{int((e > base).sum())}  weights on all {w}, there {100 * (sum(c["err"][pick(c, ks, w, scale)] for c in C) - base.sum()) / n.sum():+.2f}', flush=True)
