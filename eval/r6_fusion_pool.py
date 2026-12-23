"""Coarse choice of weights on split A without new searches: all finished sentences of all fusion runs with the true context are pooled per clip and
re-scored under a grid of weights (built-in model, LLM with context, neutral, per word). A guide only: a real search with other
weights would find other sentences.   python eval/r6_fusion_pool.py b"""
import sys, os, glob, json, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_fusion_rep import R, err, load_run
arm = sys.argv[1]; pool = {}; seen = {}
for f in glob.glob(f'{R}/run_A_{arm}_*.jsonl'):
    if arm == 'b' and '_b_75e' in f: continue
    for x in map(json.loads, open(f)):
        if not x['nbest'] or 'a' not in x['nbest'][0]: continue
        seen[x['i']] = seen.get(x['i'], 0) + 1; d = pool.setdefault(x['i'], (x['ref'], {}))[1]
        for h in x['nbest']: d.setdefault(h['text'], h)
n = max(seen.values()); need = int(sys.argv[2]) if len(sys.argv) > 2 else n
pool = {i: v for i, v in pool.items() if seen[i] >= need}
C = []
for i, (ref, d) in pool.items():
    hs = list(d.values()); v = np.array([h['v'] for h in hs])
    C.append((v @ np.array([.45, .45, 0, .05, .05]), v[:, 2], np.array([[h['a'], h['b'], h['ea'], h['eb'], len(h['text'].split())] for h in hs]), np.array([err(h['text'], ref) for h in hs]), len(ref.split())))
W = sum(c[4] for c in C); print(len(C), 'clips', W, 'words; pool oracle', round(100 * sum(c[3].min() for c in C) / W, 2))
G = {}
for lm, wc, d, ww, we in itertools.product((0, .05, .1, .15, .2, .25, .3), (.2, .3, .4, .5, .6, .7, .85, 1.0), (0, .1, .2, .3, .4, .6), (0, .5, 1.0), (0, 1)):
    wp = -(wc - d)                     # d: net weight of the LLM as a language model
    if d > wc: continue
    G[lm, wc, round(wp, 2), ww, we] = 100 * sum(e[int(np.argmax(s + lm * l + x @ np.array([wc, wp, we * wc, we * wp, ww])))] for s, l, x, e, _ in C) / W
for k in sorted(G, key=G.get)[:15]: print(k, round(G[k], 2))
print('best per built-in weight'); 
for lm in (0, .1, .2, .3):
    k = min((k for k in G if k[0] == lm), key=G.get); print(k, round(G[k], 2))
print('mean over the grid by axis')
for ax, name in enumerate(('lm', 'w_ctx', 'net', 'word', 'end')):
    t = {}
    for k, g in G.items(): t.setdefault(round(k[1] + k[2], 2) if ax == 2 else k[ax], []).append(g)
    print(name, {a: (round(np.mean(b), 2), round(min(b), 2)) for a, b in sorted(t.items())})
