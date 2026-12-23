"""Does the trained corrector work on held-out SYNTHETIC lists (same channel it was trained on)? If it helps there
and not on real video, the channel is the problem; if it does not help even there, the corrector is.

    python eval/r6_corrector_syntest.py --t5 /home/user/data/corr/t5_p2 --data /home/user/data/corr/syn_test_fit.jsonl
"""
import argparse, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_corrector_stats import errors

ap = argparse.ArgumentParser(); ap.add_argument('--t5', required=True); ap.add_argument('--data', required=True)
ap.add_argument('--n', type=int, default=300); ap.add_argument('--threads', type=int, default=4)
a = ap.parse_args()
from eval.r6_corrector_t5 import Corrector, fmt
c = Corrector(a.t5, threads=a.threads)
rows = [json.loads(l) for l in open(a.data)][:a.n]
nw = sum(len(r['truth'].split()) for r in rows)
first = sum(errors(r['truth'], r['nbest'][0]['text']) for r in rows)
orac = sum(min(errors(r['truth'], h['text']) for h in r['nbest'][:10]) for r in rows)
feats, gen = [], 0
for r in rows:
    src = fmt(r.get('context', ''), r['nbest'])
    feats.append(c.score(src, [h['text'] for h in r['nbest'][:10]]))
    gen += errors(r['truth'], c.generate(src, 2)[0][0])
print(f'{len(rows)} synthetic test lists, {nw} words: first guess {100 * first / nw:.2f}%, oracle of 10 {100 * orac / nw:.2f}%, '
      f'corrector writing freely {100 * gen / nw:.2f}%')
for w in (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 100.0):
    e = 0
    for r, f in zip(rows, feats):
        s = [h['score'] + w * x for h, x in zip(r['nbest'][:10], f)]
        e += errors(r['truth'], r['nbest'][int(np.argmax(s))]['text'])
    print(f'  choose with weight {w}: {100 * e / nw:.2f}%')
