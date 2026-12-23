"""Search errors against model errors, and which part of the score prefers the wrong text.   (reads caches only, seconds)

    python eval/r6_diagnose_split.py
"""
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_diagnose_lib import *

T = rows(f'{D}/truth.jsonl'); nb = nbest(); ids = sorted(T)
R = []
for i in ids:
    t = T[i]; ref, hyp = t['ref'].split(), t['hyp'].split()
    R.append(dict(i=i, s=SPLIT_OF[i], n=len(ref), e=edits(hyp, ref), ref=t['ref'], hyp=t['hyp'], gap=t['T']['fused'] - t['H']['fused'],
                  part={k: t['T']['sc'][k] - t['H']['sc'][k] for k in PARTS}, inlist=any(h['text'] == t['ref'] for h in nb[i]['hyps']),
                  best=min(edits(h['text'].split(), ref) for h in nb[i]['hyps']), best10=min(edits(h['text'].split(), ref) for h in nb[i]['hyps'][:10]),
                  noise=t['beam_hyp'] - t['H']['fused']))
N = sum(r['n'] for r in R); E = sum(r['e'] for r in R)
print(f"clips {len(R)}, words {N}, wrong {E} = {100 * E / N:.2f}%  (95% over sentences {boot([r['e'] for r in R], [r['n'] for r in R]).round(1)})")
for s in 'ABC':
    q = [r for r in R if r['s'] == s]; print(f"  {s}: {len(q)} clips, {sum(r['n'] for r in q)} words, WER {100 * sum(r['e'] for r in q) / sum(r['n'] for r in q):.2f}%")
wrong = [r for r in R if r['hyp'] != r['ref']]
print(f"sentences right {len(R) - len(wrong)}, wrong {len(wrong)}")
nz = np.array([r['noise'] for r in R]); print(f"beam score minus forced score of the first guess: mean {nz.mean():+.3f}, sd {nz.std():.3f}, 95% within {np.percentile(abs(nz), 95):.3f}")


def show(name, q):
    e = sum(r['e'] for r in q); lo, hi = boot([r['e'] if r in q else 0 for r in R], [r['n'] for r in R])
    print(f"{name:58s} sentences {len(q):4d}  words lost {e:4d}  = {100 * e / N:5.2f} points ({lo:.1f}-{hi:.1f}), {100 * e / E:4.1f}% of all errors")


print('\nSEARCH OR MODEL')
show('truth scores higher than the first guess: SEARCH', [r for r in wrong if r['gap'] > 0])
show('  of these by more than 0.3 (beyond scoring noise)', [r for r in wrong if r['gap'] > .3])
show('  of these the truth IS in the list', [r for r in wrong if r['gap'] > 0 and r['inlist']])
show('truth scores lower: MODEL', [r for r in wrong if r['gap'] <= 0])
show('  truth was in the full list of ended sentences', [r for r in wrong if r['gap'] <= 0 and r['inlist']])
show('  truth not in the list', [r for r in wrong if r['gap'] <= 0 and not r['inlist']])
for a, b in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 1e9)): show(f'  truth behind by {a} to {b if b < 1e9 else "more"} (natural log units, fused)', [r for r in wrong if -b < r['gap'] <= -a])
print(f"best of 10: {100 * sum(r['best10'] for r in R) / N:.2f}%   best of the whole list: {100 * sum(r['best'] for r in R) / N:.2f}%")

print('\nMODEL ERRORS: WHO PREFERS THE WRONG TEXT')
M = [r for r in wrong if r['gap'] <= 0]
G = dict(attention1=['decoder'], attention2=['decoder2'], ctc1=['ctc'], ctc2=['ctc2'], lm=['lm'], both_attention=['decoder', 'decoder2'], both_ctc=['ctc', 'ctc2'], lips_all=['decoder', 'decoder2', 'ctc', 'ctc2'])
me = sum(r['e'] for r in M)
for g, ks in G.items():
    d = [sum(W[k] * r['part'][k] for k in ks) for r in M]
    wr = [r for r, x in zip(M, d) if x < 0]
    al = [r for r, x in zip(M, d) if r['gap'] - x > 0]     # without this part the truth would win
    print(f"{g:15s} prefers the wrong text in {len(wr):3d}/{len(M)} sentences ({sum(r['e'] for r in wr):4d}/{me} words); mean weighted push {np.mean(d):+6.2f}; truth would win if this part were silent: {len(al):3d} sentences, {sum(r['e'] for r in al):4d} words")
att = lambda r: W['decoder'] * r['part']['decoder'] + W['decoder2'] * r['part']['decoder2']
ctc = lambda r: .05 * (r['part']['ctc'] + r['part']['ctc2'])
lm = lambda r: .3 * r['part']['lm']
print('\nwho is on the side of the truth (attention pair, CTC pair, language model):')
c = collections.OrderedDict()
for r in M: c.setdefault((att(r) > 0, ctc(r) > 0, lm(r) > 0), []).append(r)
for k, q in sorted(c.items(), key=lambda x: -sum(r['e'] for r in x[1])):
    print('  attention %-5s ctc %-5s lm %-5s' % tuple('truth' if x else 'wrong' for x in k), f"sentences {len(q):3d} words {sum(r['e'] for r in q):4d}")
print('the two attention decoders disagree about truth against guess:', sum(r['part']['decoder'] * r['part']['decoder2'] < 0 for r in M), 'of', len(M))
only_lm = [r for r in M if att(r) + ctc(r) > 0]
show('lips (attention + CTC) prefer the truth, LM overrules', only_lm)
show('LM prefers the truth, lips overrule', [r for r in M if lm(r) > 0 and att(r) + ctc(r) <= 0])
show('both lips and LM prefer the wrong text', [r for r in M if lm(r) <= 0 and att(r) + ctc(r) <= 0])

print('\nEXAMPLES')
for title, q in (('search errors', [r for r in wrong if r['gap'] > 0]), ('lips right, language model wrong', only_lm),
                 ('language model right, lips wrong', [r for r in M if lm(r) > 0 and att(r) + ctc(r) <= 0]), ('both wrong', [r for r in M if lm(r) <= 0 and att(r) + ctc(r) <= 0])):
    print(f'-- {title}')
    for r in np.random.default_rng(1).permutation(np.array(q, dtype=object))[:8]:
        print(f"  {r['i']:3d} truth ahead by {r['gap']:+.1f} (att {att(r):+.1f} ctc {ctc(r):+.1f} lm {lm(r):+.1f})\n      true: {r['ref']}\n      read: {r['hyp']}")
