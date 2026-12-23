"""Which gate? No model: from the plain lists with their LLM scores (eval/r6_fusion_score.py) and fusion runs of three contexts.
  python eval/r6_fusion_gate.py SPLIT RUN_b RUN_c0 RUN_x [FALLBACK_RUN]
The LLM's gain D = log P(sentence | context) - log P(sentence | neutral text). Below the threshold the clip keeps the fallback's sentence
(the plain search, or a run of eval/r6_fusion_run.py)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_fusion_rep import *

def D(c, arm): return (c['lp'][arm] - c['lp']['n']) @ np.ones(2)

def signals(c, arm, run):
    d = D(c, arm); h = run[c['i']]['nbest'][0]; f = h['a'] + h['ea'] - h['b'] - h['eb']
    return {'first guess': d[0], 'first guess per word': d[0] / max(1, c['nw'][0]), 'average of 10 first guesses': evidence(c['s'][:10], d[:10]),
            'best of 10 first guesses': d[:10].max(), 'fused sentence': f, 'fused sentence per word': f / max(1, len(h['text'].split())), 'smaller of first and fused': min(d[0], f)}

def table(split, names, fallback=None):
    cl = load(split); runs = {a: load_run(split, n) for a, n in names.items()}; fb = load_run(split, fallback) if fallback else None
    ids = set.intersection(*[set(r) for r in runs.values()], *([set(fb)] if fb else []))
    cl = [c for c in cl if c['i'] in ids and all(a in c['lp'] and runs[a][c['i']]['nbest'] for a in names)]
    w = words(cl); base = np.array([c['e'][0] for c in cl], float); fall = run_errors(cl, fb) if fb else base
    return cl, w, base, fall, {a: run_errors(cl, runs[a]) for a in names}, {a: [signals(c, a, runs[a]) for c in cl] for a in names}

if __name__ == '__main__':
    split = sys.argv[1]; names = dict(zip(('b', 'c0', 'x'), sys.argv[2:5]))
    cl, w, base, fall, E, S = table(split, names, sys.argv[5] if len(sys.argv) > 5 else None); W = lambda e: round(100 * e.sum() / w.sum(), 2)
    print(len(cl), 'clips', int(w.sum()), 'words; plain', W(base), 'fallback', W(fall), 'fused', {a: W(E[a]) for a in names})
    for s in S['b'][0]:
        v = {a: np.array([x[s] for x in S[a]]) for a in names}; grid = (.0, .2, .4, .6, .8, 1., 1.3, 1.6) if 'per word' in s else (0, 1, 2, 3, 4, 5, 6, 8, 10, 12)
        print(f'{s}:')
        for t in grid:
            r = {a: np.where(v[a] > t, E[a], fall) for a in names}
            print(f'   > {t:4}', '  '.join(f'{a} {W(r[a]):6.2f} used {100 * (v[a] > t).mean():3.0f}%' for a in names), '  x: better/worse than fallback', f"{int((r['x'] < fall).sum())}/{int((r['x'] > fall).sum())}")
    print('first guess per word, pooled with the gains of m earlier sentences of the same kind (other clips drawn at random, 200 draws): simulated')
    rng = np.random.default_rng(0); N = len(cl); d = {a: np.array([x['first guess'] for x in S[a]]) for a in names}; n = np.array([max(1, c['nw'][0]) for c in cl])
    for m in (0, 1, 2, 4):
        for t in (.2, .3, .4, .6, .8):
            r = {a: [] for a in names}; u = {a: [] for a in names}
            for _ in range(200 if m else 1):
                ix = np.stack([np.arange(N)] + [rng.permutation(N) for _ in range(m)])
                for a in names:
                    use = d[a][ix].sum(0) / n[ix].sum(0) > t; r[a].append(np.where(use, E[a], fall).sum() / w.sum()); u[a].append(use.mean())
            print(f'   m {m} > {t}', '  '.join(f'{a} {100 * np.mean(r[a]):6.2f} used {100 * np.mean(u[a]):3.0f}%' for a in names))
