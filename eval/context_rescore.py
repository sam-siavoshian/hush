"""Does knowing the previous sentences let a language model pick the right look-alike guess?
Re-ranks Hush's top-10 list for LRS3 test clips with  hush_score + w * LLM log-prob(hypothesis | context) + b * n_words,
for several kinds of context (see eval/context_lib.contexts). The clips' talks are split into two halves; weights
are tuned on one half and tested on the other, both directions. Needs eval/context_build.py and eval/context_score.py
to have been run (cached LLM scores).  Usage: python eval/context_rescore.py --setup single --lm Qwen2.5-0.5B"""
import sys, os, json, argparse, itertools, hashlib, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.context_lib import D, load_nbest
ap = argparse.ArgumentParser(); ap.add_argument('--setup', default='single'); ap.add_argument('--lm', default='Qwen2.5-0.5B')
ap.add_argument('--kinds', default='none,title,s1,s2,s3,w100,s2n25,snipT,snipS'); ap.add_argument('--topk', type=int, default=10)
ap.add_argument('--extra', default='', help='homophene expansion jsonl (eval/context_homophene.py)'); ap.add_argument('--examples', default='s2')
ap.add_argument('--only_ted', action='store_true', help='only clips whose talk was found in the TED transcripts')
ap.add_argument('--cache_setup', default='', help='read LLM scores cached for another setup (same clips, overlapping hypotheses); clips with an unscored hypothesis are dropped')
ap.add_argument('--clips', default='', help='restrict to clip ranges, e.g. 0-200,300-500')
a = ap.parse_args()
meta = {m['i']: m for m in json.load(open(f'{D}/meta.json'))}; nb = load_nbest(a.setup, a.topk)
import glob
cache = {}
for f in sorted(glob.glob(f'{D}/llm_{a.lm}_{a.cache_setup or a.setup}.json*')):
    if not f.endswith('.tmp'): cache.update(json.load(open(f)))
keep = set(nb)
if a.clips: keep &= {i for r in a.clips.split(',') for i in range(*map(int, r.split('-')))}
if a.only_ted: keep = {i for i in keep if meta[i]['ted']}

def ed(r, h):
    r, h = r.split(), h.split(); d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return d[-1]

extra = {}
if a.extra:
    for l in open(a.extra): x = json.loads(l); extra[x['i']] = x
kinds = a.kinds.split(',')
# per clip: arrays over candidates
C = {}; dropped = 0
for i in sorted(keep):
    x = nb[i]
    if not x['nbest']: C[i] = None; continue
    cands = [(h['text'], h['score'], 0) for h in x['nbest']]
    if i in extra:
        have = {c[0] for c in cands}
        for t, parent, nsw in zip(extra[i]['texts'], extra[i]['parent'], extra[i]['nswap']):
            if t not in have: cands.append((t, x['nbest'][parent]['score'], nsw)); have.add(t)
    if any(f'{i}|none|{t}' not in cache for t, _, _ in cands): dropped += 1; continue        # not scored
    rec = dict(text=[c[0] for c in cands], hs=np.array([c[1] for c in cands]), nsw=np.array([c[2] for c in cands], float),
               nw=np.array([len(c[0].split()) for c in cands], float), err=np.array([ed(x['ref'], c[0]) for c in cands]), n=len(x['ref'].split()), lp={}, nt={}, has={})
    for k in kinds:
        ok = all(f'{i}|{k}|{t}' in cache for t in rec['text']); kk = k if ok else 'none'; rec['has'][k] = ok
        rec['lp'][k] = np.array([cache[f'{i}|{kk}|{t}'][0] for t in rec['text']]); rec['nt'][k] = np.array([cache[f'{i}|{kk}|{t}'][1] for t in rec['text']], float)
    C[i] = rec
ids = [i for i in sorted(C)]
half = {i: int(hashlib.md5(meta[i]['talk'].encode()).hexdigest(), 16) % 2 for i in ids}
H = [[i for i in ids if half[i] == h] for h in (0, 1)]
nwords = lambda S: sum(len(nb[i]['ref'].split()) for i in S)
def errs(i, j): return len(nb[i]['ref'].split()) if C[i] is None else int(C[i]['err'][j])
base = {i: errs(i, 0) for i in ids}
print(f'setup={a.setup} lm={a.lm} clips={len(ids)} (talks {len({meta[i]["talk"] for i in ids})}); halves by talk: {len(H[0])} / {len(H[1])} clips, {nwords(H[0])} / {nwords(H[1])} words'
      + (f'; with homophene expansion {a.extra}' if a.extra else ''))
W = lambda S, e: 100 * sum(e[i] for i in S) / nwords(S)
nb10 = lambda r: int((r['nsw'] == 0).sum())
orc = {i: (base[i] if C[i] is None else int(C[i]['err'][:nb10(C[i])].min())) for i in ids}
if dropped: print(f'({dropped} clips dropped: not all hypotheses have a cached LLM score)')
print(f'top-1 baseline      half0 {W(H[0], base):.2f}  half1 {W(H[1], base):.2f}  all {W(ids, base):.2f}')
print(f'oracle top-{a.topk}       half0 {W(H[0], orc):.2f}  half1 {W(H[1], orc):.2f}  all {W(ids, orc):.2f}')
if a.topk > 10:
    o10 = {i: (base[i] if C[i] is None else int(C[i]['err'][:10].min())) for i in ids}
    print(f'oracle top-10       half0 {W(H[0], o10):.2f}  half1 {W(H[1], o10):.2f}  all {W(ids, o10):.2f}')
if a.extra:
    orx = {i: (base[i] if C[i] is None else int(C[i]['err'].min())) for i in ids}
    print(f'oracle expanded     half0 {W(H[0], orx):.2f}  half1 {W(H[1], orx):.2f}  all {W(ids, orx):.2f}   (mean list size {np.mean([len(C[i]["text"]) for i in ids if C[i]]):.0f})')

def choose(i, feat, g):
    r = C[i]
    if r is None: return 0
    return int(np.argmax(r['hs'] + feat(r, g)))
def run(S, feat, g): return {i: errs(i, choose(i, feat, g)) for i in S}
def twofold(feat, grid):
    out = {}; gs = []
    for tr, te in ((0, 1), (1, 0)):
        g = min(grid, key=lambda g: sum(run(H[tr], feat, g).values())); gs.append(g)
        out.update(run(H[te], feat, g))
    return out, gs
def boot(e, n=10000, seed=0):
    """paired bootstrap over talks (clips of a talk are not independent): 95% interval of WER(new) - WER(base), and P(new >= base)"""
    talks = {}
    for i in ids: talks.setdefault(meta[i]['talk'], []).append(i)
    T = list(talks.values()); d = np.array([sum(e[i] - base[i] for i in t) for t in T], float); w = np.array([nwords(t) for t in T], float)
    rng = np.random.default_rng(seed); k = rng.integers(0, len(T), (n, len(T)))
    v = 100 * d[k].sum(1) / w[k].sum(1)
    return np.percentile(v, 2.5), np.percentile(v, 97.5), float((v >= 0).mean())
def sign_p(b, w):
    from scipy.stats import binomtest
    return binomtest(b, b + w, 0.5).pvalue if b + w else 1.0
def report(name, e, gs):
    b = sum(e[i] < base[i] for i in ids); w = sum(e[i] > base[i] for i in ids); lo, hi, p = boot(e)
    print(f'{name:26s} test half1 {W(H[1], e):5.2f} ({W(H[1], e) - W(H[1], base):+.2f})  test half0 {W(H[0], e):5.2f} ({W(H[0], e) - W(H[0], base):+.2f})  both {W(ids, e):5.2f} ({W(ids, e) - W(ids, base):+.2f})'
          f'  CI95 [{lo:+.2f},{hi:+.2f}]  better/worse {b}/{w} sign p={sign_p(b, w):.3f}  w={gs}')

Wg = [0, .03, .06, .1, .15, .2, .3, .4, .5, .7, 1.0]; Bg = [0, .5, 1, 1.5, 2, 3]
Lg = [0, 1, 2, 4, 8] if a.extra else [0]          # penalty per swapped word for homophene variants (they have no score of their own)
res = {}
print('\n-- hush_score + w * logP(hyp | context) + b * words   (tuned on the other half) --')
for k in kinds:
    feat = lambda r, g, k=k: g[0] * r['lp'][k] + g[1] * r['nw'] - g[2] * r['nsw'] - (1e9 if (g[0] == 0 and False) else 0)
    e, gs = twofold(feat, list(itertools.product(Wg, Bg, Lg))); res[k] = e
    cov = sum(bool(C[i] and C[i]['has'][k]) for i in ids)
    report(f'{k} [{cov} with ctx]', e, gs)
print('\n-- length-normalised: hush_score + w * logP / n_tokens --')
for k in kinds:
    feat = lambda r, g, k=k: g[0] * r['lp'][k] / r['nt'][k] + g[1] * r['nw'] - g[2] * r['nsw']
    e, gs = twofold(feat, list(itertools.product([0, 1, 2, 3, 5, 8, 12, 20], Bg, Lg))); res[k + '/len'] = e
    report(f'{k} /len', e, gs)
print('\n-- two features: w1 * logP(hyp | context) + w2 * logP(hyp) (w2 < 0 = reward what the context adds) --')
for k in kinds:
    if k == 'none': continue
    feat = lambda r, g, k=k: g[0] * r['lp'][k] + g[1] * r['lp']['none'] + g[2] * r['nw'] - g[3] * r['nsw']
    e, gs = twofold(feat, list(itertools.product(Wg, [-.7, -.5, -.3, -.15, 0, .15], [0, 1, 2], Lg))); res[k + '+none'] = e
    report(f'{k} + none', e, gs)
print('\n-- context as a difference (PMI): hush_score + w * [logP(hyp | context) - logP(hyp)] + b * words --')
for k in kinds:
    if k == 'none': continue
    feat = lambda r, g, k=k: g[0] * (r['lp'][k] - r['lp']['none']) + g[1] * r['nw'] - g[2] * r['nsw']
    e, gs = twofold(feat, list(itertools.product(Wg, Bg, Lg))); res[k + '-pmi'] = e
    report(f'{k} PMI', e, gs)
print('\n-- how well does the LM alone tell right from wrong? clips whose exact reference is in the list (and is not the only entry) --')
for k in kinds:
    S = [i for i in ids if C[i] and C[i]['has'][k] and (C[i]['err'] == 0).any() and len(C[i]['text']) > 1]
    if not S: continue
    top = lambda i, key: int(C[i]['err'][int(np.argmax(key(C[i])))] == 0)
    print(f'{k:8s} {len(S)} clips: reference ranked first by hush {100 * np.mean([C[i]["err"][0] == 0 for i in S]):.0f}%, by LM without context {100 * np.mean([top(i, lambda r: r["lp"]["none"]) for i in S]):.0f}%, '
          f'by LM with this context {100 * np.mean([top(i, lambda r: r["lp"][k]) for i in S]):.0f}%, by PMI {100 * np.mean([top(i, lambda r: r["lp"][k] - r["lp"]["none"]) for i in S]):.0f}%;'
          f'  "fluent but wrong": a wrong entry beats the reference under the LM with context in {100 * np.mean([1 - top(i, lambda r: r["lp"][k]) for i in S]):.0f}%')
print('\n-- direct comparison with context vs without (same clips, weights each tuned on the other half) --')
for k in kinds:
    if k == 'none': continue
    S = [i for i in ids if C[i] and C[i]['has'][k]]
    if not S: continue
    d = sum(res[k][i] - res['none'][i] for i in S); b = sum(res[k][i] < res['none'][i] for i in S); w = sum(res[k][i] > res['none'][i] for i in S)
    print(f'{k:8s} on its {len(S)} clips with context: top-1 {W(S, base):.2f}  no-context rerank {W(S, res["none"]):.2f}  with context {W(S, res[k]):.2f}  oracle {W(S, orc):.2f}  better/worse vs no-context {b}/{w} (sign p={sign_p(b, w):.3f})')

# in-sample ceiling for the weights (tuned on all clips): how much is there at best with this model?
print('\n-- weights tuned on ALL clips (optimistic, shows the ceiling of this score combination) --')
for k in kinds:
    feat = lambda r, g, k=k: g[0] * r['lp'][k] + g[1] * r['nw'] - g[2] * r['nsw']
    g = min(itertools.product(Wg, Bg, Lg), key=lambda g: sum(run(ids, feat, g).values())); e = run(ids, feat, g)
    print(f'{k:8s} {W(ids, e):.2f} ({W(ids, e) - W(ids, base):+.2f})  w={g}')

k = a.examples
if k in res:
    feat = lambda r, g: g[0] * r['lp'][k] + g[1] * r['nw'] - g[2] * r['nsw']
    _, gs = twofold(feat, list(itertools.product(Wg, Bg, Lg)))
    pick = {i: choose(i, feat, gs[1 - half[i]] if False else gs[0] if half[i] == 1 else gs[1]) for i in ids}
    for title, cond in (('FIXED (fewer errors than top-1)', lambda i: res[k][i] < base[i]), ('BROKEN (more errors than top-1)', lambda i: res[k][i] > base[i])):
        sel = [i for i in ids if cond(i)]; print(f'\n-- examples, context {k}: {title}: {len(sel)} sentences --')
        for i in sel[:12]:
            c = meta[i]['ted'][k][-160:] if (meta[i]['ted'] and k in meta[i]['ted']) else ''
            fw = ''
            if res[k][i] > base[i]:
                fw = '   <- fluent but wrong: LM prefers it to the top-1 by %.1f nats' % (C[i]['lp'][k][pick[i]] - C[i]['lp'][k][0])
            print(f'  [{i}] context: ...{c}\n       ref:   {nb[i]["ref"]}\n       top-1: {C[i]["text"][0]}  ({base[i]} errors)\n       new:   {C[i]["text"][pick[i]]}  ({res[k][i]} errors){fw}')
