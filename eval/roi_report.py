"""Summarise eval/roi_sweep.py output: each variant against 'base' on the clips both have.
  python eval/roi_report.py /home/user/data/roi/sweep_mead_tune.jsonl [--log tag]"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.roi_common import paired_bootstrap, log

ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('--log', default=''); ap.add_argument('--base', default='base')
ap.add_argument('--only', default='')
a = ap.parse_args()
D = {}
for f in a.files:
    for r in map(json.loads, open(f)):
        if r['v'] in D.get(r['key'], {}) and 'hyp' not in r:
            continue
        D.setdefault(r['key'], {})[r['v']] = r
names = sorted({v for d in D.values() for v in d})
if a.only:
    names = [n for n in names if n in a.only.split(',')]
rng = np.random.default_rng(0)
for v in names:
    keys = [k for k, d in D.items() if v in d and a.base in d and not d[a.base].get('fail')]
    fail = sum(1 for k in keys if D[k][v].get('fail')); keys = [k for k in keys if not D[k][v].get('fail')]
    if not keys:
        continue
    loss = lambda r: 0.9 * r['att'] + 0.1 * r['ctc']
    lb = np.array([loss(D[k][a.base]) for k in keys]); lv = np.array([loss(D[k][v]) for k in keys])
    d = lv - lb; bs = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    row = dict(v=v, n=len(keys), fail=fail, loss=round(float(lv.mean()), 4), dloss=round(float(d.mean()), 4),
               ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
               better=int((d < -1e-4).sum()), worse=int((d > 1e-4).sum()))
    kw = [k for k in keys if 'hyp' in D[k][v] and 'hyp' in D[k][a.base]]
    if kw:
        eb = [D[k][a.base]['err'] for k in kw]; ev = [D[k][v]['err'] for k in kw]; nw = [D[k][v]['nw'] for k in kw]
        dw, lo, hi = paired_bootstrap(eb, ev, nw)
        row.update(n_wer=len(kw), wer=round(sum(ev) / sum(nw) * 100, 2), base_wer=round(sum(eb) / sum(nw) * 100, 2), dwer=round(dw, 2),
                   wer_ci=[round(lo, 2), round(hi, 2)], sent_better=int(sum(x < y for x, y in zip(ev, eb))), sent_worse=int(sum(x > y for x, y in zip(ev, eb))))
    if a.log:
        log(dict(exp=a.log, **row))
    else:
        print(json.dumps(row))
