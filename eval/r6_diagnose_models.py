"""Do the models make the same errors, does CTC know better than the attention decoder, and are the confidences honest?
(caches only; seconds)      python eval/r6_diagnose_models.py
"""
import sys, os, collections, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_diagnose_lib import *
from hush import wordnet
from hush.wordnet import align

T = rows(f'{D}/truth.jsonl'); nb = nbest(); third = {m: {k: v for s in 'ABC' for k, v in rows(f'{M3}/{m}_{s}.jsonl').items()} for m in ('visper', 'braven')}
talk = {i: meta()[i]['talk'] for i in T}
def best_of(i, name): return min((h for h in nb[i]['all'] if name in h['rank']), key=lambda h: h['rank'][name])['text']
AB = [i for i in sorted(T) if i in set(SPLITS['A'] + SPLITS['B'])]; ALL = sorted(T)
OUT = {'app': {i: T[i]['hyp'] for i in ALL}, 'model 1': {i: best_of(i, 'm1') for i in AB}, 'model 2': {i: best_of(i, 'm2') for i in AB},
       'ctc 1': {i: T[i]['ctc_greedy'] for i in ALL}, 'ctc 2': {i: T[i]['ctc2_greedy'] for i in ALL},
       'ViSpeR': {i: (third['visper'][i]['own'] or [''])[0] for i in ALL}, 'BRAVEn': {i: (third['braven'][i]['own'] or [''])[0] for i in ALL}}


def right(ref, hyp):
    ok = np.zeros(len(ref), bool)
    for a, b in align(ref, hyp):
        if a is not None and b is not None and ref[a] == hyp[b]: ok[a] = True
    return ok


R = {m: {i: right(T[i]['ref'].split(), o[i].split()) for i in o} for m, o in OUT.items()}
print('EACH ALONE (model 1 and 2 with LM and their own CTC; ctc = its own favourite per frame, no search, no LM)')
for m, o in OUT.items():
    e = sum(edits(o[i].split(), T[i]['ref'].split()) for i in o); n = sum(len(T[i]['ref'].split()) for i in o); print(f'  {m:8s} {len(o):4d} clips  WER {100 * e / n:5.2f}%   true words read {100 * np.concatenate(list(R[m].values())).mean():.1f}%')
print('\nSAME WORDS WRONG?  clips 0-199 and 300-499: P(b misses a word | a missed it), against P(b misses) overall')
ms = list(OUT); cat = {m: np.concatenate([R[m][i] for i in AB]) for m in ms}
print('  ' + ' ' * 9 + ''.join(f'{m:>9s}' for m in ms))
for a in ms: print(f'  {a:9s}' + ''.join(f'{100 * (~cat[b])[~cat[a]].mean():9.0f}' for b in ms))
print('  overall  ' + ''.join(f'{100 * (~cat[b]).mean():9.0f}' for b in ms))
print('\nWHEN THE APP MISSES A WORD, WHO HAS IT IN ITS FIRST GUESS (all clips where the reader exists)')
for grp in (['model 1'], ['model 2'], ['model 1', 'model 2'], ['ctc 1'], ['ctc 2'], ['ctc 1', 'ctc 2'], ['ViSpeR'], ['BRAVEn'], ['ViSpeR', 'BRAVEn'], ['model 1', 'model 2', 'ctc 1', 'ctc 2', 'ViSpeR', 'BRAVEn']):
    ii = [i for i in ALL if all(i in R[m] for m in grp)]; miss = np.concatenate([~R['app'][i] for i in ii]); any_ = np.concatenate([np.any([R[m][i] for m in grp], 0) for i in ii]); base = len(miss)
    print(f"  {' or '.join(grp):55s} {100 * any_[miss].mean():4.0f}% of the app's misses = {100 * (any_ & miss).sum() / base:4.1f} points of words;  they miss words the app has: {100 * (~any_ & ~miss).sum() / base:4.1f} points")
allm = np.concatenate([np.any([R[m][i] for m in ms], 0) for i in AB]); print(f'  true words no reader has: {100 * (~allm).mean():.1f}% of all words (clips 0-199, 300-499)')

print('\nPLACES THE APP GOT WRONG: DOES EACH SCORER RANK THE TRUTH (put in at that place) ABOVE THE GUESS?  needs patch.jsonl')
P = rows(f'{D}/patch.jsonl')
if P:
    pass_ = []; tot = 0; E0 = sum(edits(T[i]['hyp'].split(), T[i]['ref'].split()) for i in T); E1 = 0; mix = 0
    for i in T:
        h, r = T[i]['hyp'].split(), T[i]['ref'].split(); e0 = edits(h, r)
        if i in P:
            k = int(np.argmax(P[i]['sc'])); e = edits(P[i]['texts'][k].split(), r) if P[i]['sc'][k] > P[i]['sc'][0] + 0.0 else e0
            mix += e < e0; E1 += e
        else: E1 += e0
    N = sum(len(T[i]['ref'].split()) for i in T); print(f'  best-scoring mixture of guess and truth: {mix} sentences improve, WER {100 * E0 / N:.2f}% -> {100 * E1 / N:.2f}%: the most a perfect search could give ({len(P)} clips scored)')
W60 = rows(f'{D}/beam60.jsonl')
if W60:
    e0 = np.array([edits(T[i]['hyp'].split(), T[i]['ref'].split()) for i in W60]); e1 = np.array([edits(W60[i]['hyps'][0][0].split(), T[i]['ref'].split()) for i in W60])
    b0 = sum(min(edits(h['text'].split(), T[i]['ref'].split()) for h in nb[i]['hyps'][:10]) for i in W60); b1 = sum(min(edits(h.split(), T[i]['ref'].split()) for h, _ in W60[i]['hyps'][:10]) for i in W60)
    ch = sum(W60[i]['hyps'][0][0] != T[i]['hyp'] for i in W60); hi = sum(W60[i]['hyps'][0][1] > T[i]['beam_hyp'] + .3 for i in W60)
    print(f'  beam 60 on {len(W60)} clips (wrong ones first): errors {e0.sum()} -> {e1.sum()} ({(e1 < e0).sum()} better, {(e1 > e0).sum()} worse, {ch} changed, {hi} found a score higher by 0.3); best of 10: {b0} -> {b1}; {np.median([w["sec"] for w in W60.values()]):.1f} s a clip')

print('\nCONFIDENCE PER WORD PIECE: probability each decoder gives the piece it wrote, against how often that piece is in the right place')
bins = [0, .3, .5, .7, .8, .9, .95, .99, 1.0001]


def calib(name, p, ok):
    p, ok = np.array(p), np.array(ok, float); q = np.digitize(p, bins) - 1; ece = 0; s = []
    for k in range(len(bins) - 1):
        m = q == k
        if m.sum(): ece += abs(p[m].mean() - ok[m].mean()) * m.mean(); s.append(f'{p[m].mean():.2f}:{ok[m].mean():.2f}({m.sum()})')
    pos, neg = p[ok == 1], p[ok == 0]; o = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1; auc = (o[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    print(f'  {name:34s} said {p.mean():.3f}, true {ok.mean():.3f}, mean gap {ece:.3f}, AUC {auc:.2f} | said:true(n) ' + ' '.join(s))


col = collections.defaultdict(list); grp = []; wok = []; wp = collections.defaultdict(list)
for i in ALL:
    H = T[i]['H']; hyp, ref = T[i]['hyp'].split(), T[i]['ref'].split(); ok = [False] * len(hyp)
    for a, b in align(hyp, ref):
        if a is not None and b is not None: ok[a] = hyp[a] == ref[b]
    w = -1; owner = []
    for p in H['pieces']: w += p.startswith('▁') or w < 0; owner.append(w)
    if owner and owner[-1] + 1 != len(hyp): continue
    d1, d2, lm = (np.exp(H[k][:-1]) for k in ('decoder', 'decoder2', 'lm')); f = [T[i]['ctc_frame'], T[i]['ctc2_frame']]
    grp += [talk[i]] * len(hyp)
    for k in range(len(hyp)):
        t = [x for x, o in enumerate(owner) if o == k]; wok.append(ok[k])
        wp['decoder 1'].append(np.prod(d1[t])); wp['decoder 2'].append(np.prod(d2[t])); wp['mean of both'].append(np.prod((d1[t] + d2[t]) / 2)); wp['language model'].append(np.prod(lm[t]))
        c = []
        for x in t:
            a, b = H['span'][x]; c.append(max([pr for ff in f for tk, pr in ff[a:b + 1] if tk == H['toks'][x]] or [0]))
        wp['CTC (best frame of the word)'].append(min(c))
    net = wordnet.build([h['text'] for h in nb[i]['hyps']], [h['beam']['fused'] for h in nb[i]['hyps']])
    for s in net:
        if s['top']: wp['app: slot posterior'].append(s['p'])
    cf = float(np.exp(np.mean([(a + b) / 2 for a, b in zip(H['decoder'], H['decoder2'])]))); wp['sentence confidence'] += [cf] * len(hyp)
for k, p in wp.items(): calib(k, p, wok)


def auc(s, ok):
    s, ok = np.asarray(s, float), np.asarray(ok, bool); o = np.argsort(np.argsort(s)) + 1; n1 = ok.sum(); return (o[ok].sum() - n1 * (n1 + 1) / 2) / (n1 * (~ok).sum())


def combine(keys):
    """Logistic regression on the logits of several signals; every talk is scored by weights fitted on the other talks."""
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); X = np.column_stack([lg(np.array(wp[k])) for k in keys] + [np.ones(len(wok))]); y = np.array(wok, float); u = sorted(set(grp)); f = np.array([u.index(t) % 5 for t in grp]); out = np.zeros(len(y))
    for k in range(5):
        A, z, b = X[f != k], y[f != k], np.zeros(X.shape[1])
        for _ in range(25): p = 1 / (1 + np.exp(-A @ b)); b += np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + 1e-3 * np.eye(len(b)), A.T @ (z - p))
        out[f == k] = 1 / (1 + np.exp(-X[f == k] @ b))
    return out


print('\nWHICH WORDS ARE WRONG: signals together (fitted on other talks)')
base = combine(['app: slot posterior', 'sentence confidence']); g = np.array(grp); u = sorted(set(grp)); ix = {t: np.flatnonzero(g == t) for t in u}; rng = np.random.default_rng(0); ok = np.array(wok)
for ks in (['app: slot posterior', 'sentence confidence'], ['CTC (best frame of the word)', 'mean of both'], ['app: slot posterior', 'sentence confidence', 'CTC (best frame of the word)', 'mean of both']):
    s = combine(ks); d = []
    for _ in range(300): q = np.concatenate([ix[t] for t in rng.choice(u, len(u))]); d.append(auc(s[q], ok[q]) - auc(base[q], ok[q]))
    calib(' + '.join(k.split(' (')[0] for k in ks), s, wok); print(f'      AUC against slot + sentence: {auc(s, ok) - auc(base, ok):+.3f} ({np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})')
print('\nHIGH CONFIDENCE, WRONG ANYWAY (both decoders above 0.9 for the word):', end=' ')
p = np.minimum(wp['decoder 1'], wp['decoder 2']); w = ~np.array(wok); print(f'{(w & (p > .9)).sum()} of {w.sum()} wrong words; {((~w) & (p > .9)).sum()} of {(~w).sum()} right words')

print('\nFRAMES: CTC probability of its favourite, in frames of wrong and of right words')
for k in ('ctc_frame', 'ctc2_frame'):
    g, b = [], []
    for i in ALL:
        H = T[i]['T']; ok = R['app'][i]; w = -1
        for (x, y), pc in zip(H['span'], H['pieces']):
            w += pc.startswith('▁') or w < 0
            fr = [pr for tk, pr in T[i][k][max(0, x):y + 1]]; (g if w < len(ok) and ok[w] else b).append(max(fr) if fr else 0)
    print(f'  {k}: right words {np.mean(g):.2f}, wrong words {np.mean(b):.2f}')
