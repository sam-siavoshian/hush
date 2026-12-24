"""The table for the frozen setting on one split, with the control and the gate. No model.
  python eval/r6_fusion_final.py SPLIT RUN_SUFFIX THRESHOLD POOLED      e.g. B _855lm0_ 0.6 0.4 reads run_B_b_855lm0_.jsonl, c0_..., x_... and run_B_p_lm2.jsonl
Gate: the context is used if the LLM finds the plain search's first guess likelier after it than after the neutral text by more than
THRESHOLD per word (POOLED: together with 4 earlier sentences); else the plain search's sentence stays."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_fusion_rep import *
from eval.r6_fusion_gate import D
split, suffix, thr, thr4 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); ARM = dict(b='true text before', c0="Hush's own text", x='another talk')
low = split.islower()       # small letters (b, c): the first search with the built-in language model at 0.15, as in the app since
cl = load(split); p2 = {c['i']: None for c in cl} if low else load_run(split, 'p_lm2'); runs = {a: load_run(split, a + suffix) for a in ARM}
ids = set(p2).intersection(*[set(r) for r in runs.values()]); cl = [c for c in cl if c['i'] in ids]
w = words(cl); base = np.array([c['e'][0] for c in cl], float); old = run_errors(cl, load_run(split.upper(), 'p_lm2')) if low else run_errors(cl, p2); ctl = base if low else old
if low: before = {x['i']: x['nbest'][0]['text'] for s in split.upper() for x in map(json.loads, open(f'{R}/base_{s}.jsonl'))}; before = np.array([err(before[c['i']], c['ref']) for c in cl], float)
def line(name, e, *more):
    r = row(name, e, base, w)
    print(r, '' if (e % 1).any() else f'| exact +{int(((e == 0) & (base > 0)).sum())} -{int(((e > 0) & (base == 0)).sum())}', *[f'| vs {n} {100 * (e - b).sum() / w.sum():+.2f} [{boot_diff(e, b, w)[0]:+.2f}, {boot_diff(e, b, w)[1]:+.2f}]' for n, b in more])
print(f'split {split}: {len(cl)} clips ({sum("b" in c["lp"] for c in cl)} with text before them, the others keep the plain sentence), {int(w.sum())} words; errors %, change to the plain search [95%], clips better/worse, sentences made exactly right / broken')
line(f'plain search (built-in LM {0.15 if low else 0.3})', base); line('control: built-in LM 0.2, no LLM', old)
if low: line('the first search until now (built-in LM 0.3)', before)
if os.path.exists(f'{R}/run_{split}_p_lm0.jsonl'): line('control: no language model at all', run_errors(cl, load_run(split, 'p_lm0')))
out = {}
def pooled(a, fu, use, m=4, draws=200):
    """The gate with the gains of m earlier sentences, here m other clips of the same kind drawn at random: errors per clip, averaged over draws"""
    k = np.array([a in c['lp'] for c in cl]); d = np.array([D(c, a)[0] if a in c['lp'] else 0 for c in cl]); n = np.array([max(1, c['nw'][0]) for c in cl]); J = np.flatnonzero(k); rng = np.random.default_rng(0); e = np.zeros(len(cl)); u = 0
    for _ in range(draws):
        ix = np.stack([J] + [rng.permutation(J) for _ in range(m)]); g = np.zeros(len(cl), bool); g[J] = d[ix].sum(0) / n[ix].sum(0) > thr4; e += np.where(g, fu, base); u += g.mean()
    return e / draws, u / draws
for a, nm in ARM.items():
    use = np.array([a in c['lp'] and D(c, a)[0] / max(1, c['nw'][0]) > thr for c in cl]); fu = run_errors(cl, runs[a]); rr = errors(cl, arm=a, plain='e'); rn = errors(cl, arm=a)
    print(f'-- {nm}: context used on {100 * use.mean():.0f}% of the clips')
    line('re-ranking 10, as in the app', rr); more = all(len(c['lp']['e']) >= len(c['s']) for c in cl); more and line('re-ranking 50, same weights', errors(cl, arm=a, plain='e', top=50)); line('re-ranking 10, neutral reading, gated', np.where(use, rn, base))
    line('LLM in the search, always', fu, ('re-ranking', rr), ('control', ctl)); g = np.where(use, fu, base); out[a] = g
    line('LLM in the search, gated', g, ('re-ranking', rr), ('control', ctl))
    pe, pu = pooled(a, fu, use); line(f'  gate with 4 earlier sentences (simulated), used {100 * pu:.0f}%', pe, ('re-ranking', rr))
    print('   gated against re-ranking, sentence by sentence: better on', int((g < rr).sum()), 'worse on', int((g > rr).sum()), '; same sentence count', int((g == rr).sum()))
    again = np.where(use, run_errors(cl, runs[a], wc=1.0, wp=-0.7), base); line('  then its first 10 re-ranked (LLM weights 1.0, -0.7)', again)
    print('   best of its 10:', round(100 * np.where(use, [min([err(h['text'], c['ref']) for h in runs[a][c['i']]['nbest'][:10]] or [0]) for c in cl], [c['e'][:10].min() for c in cl]).sum() / w.sum(), 2), ' plain best of 10:', round(oracle(cl), 2))
# has the LLM read the talks? the gain on the clips whose earlier text it finds least and most predictable
def conf(h): return 0.5 * (h['v'][0] + h['v'][1]) / (h['n'] + 1)
print('-- sentences the app would hold back as not sure (hush/quality.py, below -0.87), and errors % in the ones it types')
first = {json.loads(l)['i']: json.loads(l)['nbest'][0] for s in split for l in open(f'{R}/base_{s}.jsonl')}
for a in (None, *ARM):
    use = np.array([a in c['lp'] and D(c, a)[0] / max(1, c['nw'][0]) > thr for c in cl]) if a else np.zeros(len(cl), bool)
    h = [runs[a][c['i']]['nbest'][0] if u else first[c['i']] for c, u in zip(cl, use)]; ok = np.array([conf(x) >= -0.87 for x in h]); e = np.array([err(x['text'], c['ref']) for x, c in zip(h, cl)])
    print(f'   {ARM[a] + ", gated" if a else "plain search"}: held back {(~ok).sum()} of {len(cl)}, errors in the rest {100 * e[ok].sum() / w[ok].sum():.2f}')
leak = json.load(open(f'{R}/leak/scores.json')); print('-- has the LLM read the talks? change by gated fusion with the true text, without the clips whose text it predicts best')
for key, nm in (('hit', 'earlier text, next token right'), ('clip_lp', 'the clip itself, log P per token')):
    v = np.array([leak.get(f"ted|{c['i']}", {}).get(key, np.nan) for c in cl]); ok = ~np.isnan(v)
    for cut in (100, 90, 75, 50):
        k = ok & (v <= np.nanpercentile(v, cut)); d = (out['b'] - base)[k]; lo, hi = boot_diff(out['b'][k], base[k], w[k])
        print(f'   {nm}: lowest {cut:3d}% of clips ({k.sum()}): plain {100 * base[k].sum() / w[k].sum():.2f}, {100 * d.sum() / w[k].sum():+.2f} [{lo:+.2f}, {hi:+.2f}]')
