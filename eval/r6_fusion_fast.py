"""Which fast setting? No model: fusion runs (eval/r6_fusion_run.py) with the second search only where the gate agrees AND the first search is unsure.
  python eval/r6_fusion_fast.py a _lm0m6_ _f10K20m6_ ...        small letter: the first search with the built-in language model at 0.15
sure: the second search runs only if hush.quality.confidence of the first sentence is below it. `one`: the gate asks about this sentence alone (0.6 a word),
`+4`: with 4 earlier sentences (0.4 a word; other clips of the same kind drawn at random, 200 draws, simulated)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_fusion_rep import *
from eval.r6_fusion_gate import D
THR, THR4 = 0.6, 0.4

def conf(h): return 0.5 * (h['v'][0] + h['v'][1]) / (h['n'] + 1)

def confidences(split, cl):
    first = {x['i']: x['nbest'][0] for s in split for x in map(json.loads, open(f'{R}/base_{s}.jsonl'))}
    return np.array([conf(first[c['i']]) for c in cl])

class Gate:
    """Which clips get a second search; draws of 4 earlier sentences are the same for every setting"""
    def __init__(self, cl, a, m=4, draws=200):
        k = np.array([a in c['lp'] for c in cl]); J = np.flatnonzero(k); rng = np.random.default_rng(0)
        d = np.array([D(c, a)[0] if a in c['lp'] else 0.0 for c in cl]); n = np.array([max(1, c['nw'][0]) for c in cl])
        self.one = k & (d / n > THR); self.all = k; g = np.zeros((draws, len(cl)), bool)
        for r in range(draws):
            ix = np.stack([J] + [rng.permutation(J) for _ in range(m)]); g[r, J] = d[ix].sum(0) / n[ix].sum(0) > THR4
        self.four = g.mean(0)
    def share(self, how, unsure): return dict(always=self.all, one=self.one, four=self.four)[how] * unsure
    def errors(self, how, unsure, fu, base, mid=None):
        """mid: what a clip gets for which the gate says yes but the first search was sure (default: the first search's sentence)"""
        p, yes = 1.0 * self.share(how, unsure), 1.0 * self.share(how, True); return p * fu + (yes - p) * (base if mid is None else mid) + (1 - yes) * base

if __name__ == '__main__':
    split, names = sys.argv[1], sys.argv[2:]; cl = load(split); runs = {(n, a): load_run(split, a + n) for n in names for a in ('b', 'c0', 'x')}
    ids = set.intersection(*map(set, runs.values())); cl = [c for c in cl if c['i'] in ids]; w = words(cl); base = np.array([c['e'][0] for c in cl], float); cf = confidences(split, cl)
    W = lambda e: 100 * (e - base).sum() / w.sum()
    print(len(cl), 'clips', int(w.sum()), 'words; plain', round(100 * base.sum() / w.sum(), 2), 're-ranking', {a: round(float(W(errors(cl, arm=a, plain='e'))), 2) for a in ('b', 'c0', 'x')}); G = {a: Gate(cl, a) for a in ('b', 'c0', 'x')}
    for how in ('always', 'one', 'four'):
        for n in names:
            for t in (9, -.1, -.2, -.3, -.45):
                u = cf < t; out = []; alt = []
                for a in ('b', 'c0', 'x'):
                    out.append(f'{a} {W(G[a].errors(how, u, run_errors(cl, runs[n, a]), base)):+6.2f} ({100 * G[a].share(how, u).mean():3.0f}%)'); alt.append(f'{a} {W(G[a].errors(how, u, run_errors(cl, runs[n, a]), base, errors(cl, arm=a, plain="e"))):+6.2f}')
                print(f'{how:7s}{n:12s} below {t:5}: ', '  '.join(out), ' | sure ones re-ranked:', '  '.join(alt))
