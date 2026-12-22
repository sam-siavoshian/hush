"""Cheap search for the personal model's settings on split A only, before any beam search: re-score the 50-best lists
of clips 0-199 (two models, beam 50: /home/user/data/ctx/nbest_prod_beam50.jsonl) with
score + lm_weight * sum over pieces of [log p_fused - log p_builtin]. Only the built-in language model is loaded.
The beam-search confirmation of the few best settings is eval/plm_run.py."""
import sys, os, json, itertools, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.plm_lib import P, arm_text, ed, wer, load_lm
from hush.plm import PersonalLM
ap = argparse.ArgumentParser(); ap.add_argument('--top', type=int, default=20); ap.add_argument('--arms', default='w100,w300,before,rest,w300x,restx')
a = ap.parse_args(); torch.set_num_threads(1)
nb = [json.loads(l) for l in open('/home/user/data/ctx/nbest_prod_beam50.jsonl')]; nb = sorted([x for x in nb if x['i'] < 200], key=lambda x: x['i'])
lm, tokens = load_lm(); eos = len(tokens) - 1
plm0 = PersonalLM(tokens)
cache_f = f'{P}/tune_lmlogp_A.json'
if os.path.exists(cache_f): LP = json.load(open(cache_f))
else:
    LP = {}
    with torch.no_grad():
        for x in nb:
            seqs = [sum(plm0.pieces(h['text']), []) for h in x['nbest']]
            L = max(map(len, seqs), default=0) + 1
            ys = torch.zeros(len(seqs), L, dtype=torch.long)
            for b, s in enumerate(seqs):
                ys[b, :] = 0; ys[b, 0] = eos
                for j, t in enumerate(s[:-1]): ys[b, j + 1] = t
            h, _ = lm.encoder(lm.embed(ys), lm._target_mask(ys)); lp = lm.decoder(h).log_softmax(-1)
            LP[str(x['i'])] = [[s, [float(lp[b, j, t]) for j, t in enumerate(s)]] for b, s in enumerate(seqs)]
    json.dump(LP, open(cache_f, 'w'))
arms = a.arms.split(',')
plms = {}
t0 = time.time()
for x in nb:
    for arm in arms:
        p = PersonalLM(tokens, order=5); p.add(arm_text(x['i'], arm)); plms[(x['i'], arm)] = p
print('built', len(plms), 'personal models in', round(time.time() - t0), 's', flush=True)
nw = [len(x['ref'].split()) for x in nb]
E0 = [[ed(x['ref'], h['text']) for h in x['nbest'][:a.top]] or [len(x['ref'].split())] for x in nb]
print('baseline top-1 %.2f  oracle top-%d %.2f' % (wer([e[0] for e in E0], nw), a.top, wer([min(e) for e in E0], nw)), flush=True)
def run(arm, order, a1, al, c1, c, gain, bo, lmw=0.3):
    errs = []
    for x, e in zip(nb, E0):
        p = plms[(x['i'], arm)]; p.order = order; p.alpha = [a1] + [al] * (order - 1); p.cap = [c1] + [c] * (order - 1); p.gain = gain; p.boost_only = bo
        if not x['nbest'] or not len(p): errs.append(e[0]); continue
        best, bj = -1e18, 0
        for j, (h, (s, lps)) in enumerate(zip(x['nbest'][:a.top], LP[str(x['i'])])):
            sc = h['score'] + lmw * sum(p.token_delta(s[max(0, k - order + 1):k], t, lp) for k, (t, lp) in enumerate(zip(s, lps)))
            if sc > best: best, bj = sc, j
        errs.append(e[bj])
    return wer(errs, nw)
grid = [(o, a1, al, c1, c, g, bo) for bo in (True, False) for o in (1, 2, 3, 4) for a1, c1 in ((1e12, .1), (500., .1), (500., .3), (2000., .3))
        for al in (2., 8., 32.) for c in (.3, .6) for g in (1., 2.) if o > 1 or (al == 2. and c == .3 and a1 < 1e12)]
grid = [g for g in grid if g[-1] or (g[0] in (1, 3) and g[2] == 8.)]      # the penalizing form: a subset
out = open(f'{P}/tune_A2.jsonl', 'a')
for g in grid:
    r = dict(zip(('order', 'alpha1', 'alpha', 'cap1', 'cap', 'gain', 'boost_only'), g)); r.update({arm: round(run(arm, *g), 3) for arm in arms})
    out.write(json.dumps(r) + '\n'); out.flush(); print(json.dumps(r), flush=True)
