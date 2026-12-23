"""How many words could better candidates, or better language knowledge, bring back at most?   Reads the caches of the other
scripts (truth, patch, llm_*, probe, ViSpeR / BRAVEn scores); seconds.

Candidate sets: the app's first 10; "+ truth": the true sentence is added; "+ mixtures": also every mixture of truth and first
guess, place by place. Judges: the app's score; plus Qwen with 100 words of true context, at the app's weights (0.7 with
context, -0.5 without) and at the best weights in hindsight (an upper bound, marked *).

    python eval/r6_diagnose_bound.py
"""
import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_diagnose_lib import *

T = rows(f'{D}/truth.jsonl'); P = rows(f'{D}/patch.jsonl'); nb = nbest(); ids = sorted(T); N = np.array([len(T[i]['ref'].split()) for i in ids]); e0 = np.array([edits(T[i]['hyp'].split(), T[i]['ref'].split()) for i in ids])
J = {int(k): v for k, v in json.load(open(f'{D}/shake.json')).items()}; steady = np.array([J[i] <= np.quantile(list(J.values()), .8) for i in ids])


def cands(i, kind):
    """[(text, fused score, lm part)]"""
    out = {h['text']: (h['beam']['fused'], h['sc']['lm']) for h in nb[i]['hyps'][:10]}
    if kind == 'none': return out
    new = {T[i]['ref']: (T[i]['T']['fused'], T[i]['T']['sc']['lm'])}
    if kind == 'mix' and i in P: new.update({t: (s, p['lm']) for t, s, p in zip(P[i]['texts'], P[i]['sc'], P[i]['parts'])})
    for t, v in new.items(): out.setdefault(t, v)
    return out


def line(name, e):
    d = e - e0; lo, hi = boot(d, N); print(f"  {name:66s} WER {100 * e.sum() / N.sum():5.2f}%  {100 * d.sum() / N.sum():+6.2f} ({lo:+.1f} to {hi:+.1f})   steady clips {100 * e[steady].sum() / N[steady].sum():5.2f}%")


print(f'{len(ids)} clips; app {100 * e0.sum() / N.sum():.2f}%, steady clips {100 * e0[steady].sum() / N[steady].sum():.2f}%')
for kind, name in (('none', 'first 10'), ('truth', 'first 10 + truth'), ('mix', 'first 10 + truth + mixtures')):
    C = [cands(i, kind) for i in ids]; W_ = [{t: edits(t.split(), T[i]['ref'].split()) for t in c} for i, c in zip(ids, C)]
    print('\n' + name.upper()); line('best possible pick', np.array([min(w.values()) for w in W_]))
    line("app's score", np.array([w[max(c, key=lambda t: c[t][0])] for c, w in zip(C, W_)]))
    for size in ('0.5B', '1.5B'):
        L = rows(f'{D}/llm_{size}.jsonl')
        if len(L) < len(ids): print(f'  (Qwen {size}: {len(L)} of {len(ids)} clips scored)'); continue
        A = []
        for i, c in zip(ids, C):
            q = {t: k for k, t in enumerate(L[i]['texts'])}; t = [x for x in c if x in q]
            z = np.zeros(len(t)); A.append((t, np.array([c[x][0] for x in t]), np.array([c[x][1] for x in t]), np.array([L[i]['ctx'][q[x]] for x in t]) if L[i]['ctx'] else z, np.array([L[i]['plain'][q[x]] for x in t]) if L[i]['ctx'] else z, bool(L[i]['ctx'])))
        ev = lambda wl, wc, wp: np.array([w[t[int(np.argmax(f - (wl * l if has else 0) + wc * cx + wp * pl))]] for (t, f, l, cx, pl, has), w in zip(A, W_)])
        line(f"+ Qwen {size}, true context, app's weights", ev(0, .7, -.5))
        g = min(itertools.product((0, .3), (0, .2, .3, .5, .7, 1, 1.4, 2), (0, -.2, -.5, -.8)), key=lambda k: ev(*k).sum()); line(f'+ Qwen {size}, true context, best of 64 weights* {g}', ev(*g))

print('\nA THIRD READER AS PROPOSER AND JUDGE (equal vote, nothing tuned; the scores of third_score.py)')
for ms in (['visper'], ['braven'], ['visper', 'braven']):
    e, b = [], []
    X = {m: {k: v for s in 'ABC' for k, v in rows(f'{M3}/{m}_{s}.jsonl').items()} for m in ms}; H = {m: {k: v for s in 'ABC' for k, v in rows(f'{M3}/hush_{m}_{s}.jsonl').items()} for m in ms}
    for m in ms:
        for s in 'ABC':
            for k, v in rows(f'{M3}/{m}_{s}_x.jsonl').items(): X[m][k]['sc'].update(v['sc'])
    for i in ids:
        c = {h['text']: h['beam']['fused'] for h in nb[i]['hyps'][:30]}
        for m in ms:
            c.update({t: fused(s) for t, s in H[m][i]['sc'].items() if t not in c})
        r = T[i]['ref'].split(); w = {t: edits(t.split(), r) for t in c}; b.append(min(w.values())); s = {t: v + sum(.45 * X[m][i]['sc'][t][0] + .05 * X[m][i]['sc'][t][1] for m in ms) for t, v in c.items() if all(t in X[m][i]['sc'] for m in ms)}
        e.append(w[max(s, key=s.get)] if s else w[T[i]['hyp']])
    line('+ ' + ' + '.join(ms), np.array(e)); line('   best possible pick from the joint list', np.array(b))

print('\nSPEAKERS: how much is lost because some people are read worse than others (talks, clips weighted by words)')
talk = [meta()[i]['talk'] for i in ids]; u, g = np.unique(talk, return_inverse=True); n = np.bincount(g, N); e = np.bincount(g, e0); p = e.sum() / n.sum(); ph = 0
s2 = (np.array([(e0[k] - N[k] * e[g[k]] / n[g[k]]) for k in range(len(ids))]) ** 2 / N).sum() / (len(ids) - len(u))         # variance per word within a talk
tau = max(0, ((n * (e / n - p) ** 2).sum() - (len(u) - 1) * s2) / (n.sum() - (n ** 2).sum() / n.sum()))
post = p + (e / n - p) * tau / (tau + s2 / n); med = np.median(post); print(f'  spread of the true WER between talks (method of moments): sd {100 * tau ** .5:.1f} points; shrunken estimates, quartiles {np.percentile(100 * post, [10, 25, 50, 75, 90]).round(1)}')
print(f'  if every talk above the middle one were read like the middle one: {100 * (np.minimum(post, med) * n).sum() / n.sum():.1f}% instead of {100 * (post * n).sum() / n.sum():.1f}%')
sp = np.array([sum(len(phones(w)[0]) for w in T[i]['ref'].split()) / (nbest()[i]['frames'] / 25) for i in ids]); q = np.argsort(np.argsort(sp)) / len(ids); slow = q < .5
print(f'\nSPEED: slower half {100 * e0[slow].sum() / N[slow].sum():.1f}%, faster half {100 * e0[~slow].sum() / N[~slow].sum():.1f}%; steady clips only: {100 * e0[slow & steady].sum() / N[slow & steady].sum():.1f}% and {100 * e0[~slow & steady].sum() / N[~slow & steady].sum():.1f}%')
