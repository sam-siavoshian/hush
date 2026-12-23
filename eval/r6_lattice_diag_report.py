"""Reads diag_<split>.pkl: is the truth scored above the beam's winner (search error) or below (model error)?"""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_lattice_lib import OUT, Data, errs
W = dict(d1=.45, d2=.45, c1=.05, c2=.05, lm=.3)
tot = lambda s, w=W: sum(v * (s[k].sum() if k in ('d1', 'd2', 'lm') else s[k]) for k, v in w.items())
for sp in sys.argv[1:] or ['A', 'C']:
    d = pickle.load(open(f'{OUT}/diag_{sp}.pkl', 'rb')); D = Data(sp, enc=False); noise = []
    cat = {k: [0, 0] for k in ('right', 'truth beats winner, not in list', 'truth beats winner, in list', 'in list, scored lower', 'not in list, scored lower')}; gaps = []; words = 0
    wins = {k: 0 for k in W}; nw = 0
    for c in D.clips:
        if c['i'] not in d: continue
        x = d[c['i']]; s = [tot(q) for q in x['s']]; words += len(c['ref'].split()); noise += [abs(a - h['score']) for a, h in zip(s, c['hyps'])]
        t = s[-1]; lst = s[:-1]; b = int(np.argmax(lst)); e = errs(x['texts'][b], c['ref']); inl = c['ref'] in x['texts'][:-1]
        k = 'right' if e == 0 else ('truth beats winner, ' + ('in list' if inl else 'not in list')) if t > lst[b] + 1e-6 else ('in list' if inl else 'not in list') + ', scored lower'
        cat[k][0] += 1; cat[k][1] += e
        if e:
            gaps.append(lst[b] - t); nw += 1
            for q in W: wins[q] += tot(x['s'][-1], {q: 1}) > tot(x['s'][b], {q: 1})
    print(f'split {sp}: {len(d)} clips, {words} words; mean |exact - beam score| {np.mean(noise):.2f}; {np.sum([x["sec"] for x in d.values()]) / sum(len(x["s"]) for x in d.values()) * 1000:.1f} ms per scored sentence')
    for k, (n, e) in cat.items(): print(f'   {k:34s} {n:4d} clips  {e:4d} word errors ({100 * e / words:.2f}% of words)')
    print('   score gap winner - truth on wrong clips, percentiles 10/25/50/75/90:', np.round(np.percentile(gaps, [10, 25, 50, 75, 90]), 1))
    print('   share of wrong clips where one scorer alone prefers the truth to the winner:', {k: round(v / nw, 2) for k, v in wins.items()})
