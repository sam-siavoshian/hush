"""Tables for the personal language model experiment: word error rate of every run of a split
(/home/user/data/plm/run_<split>_*.jsonl, made by eval/plm_run.py and eval/plm_context.py) against the baseline,
with a paired bootstrap 95% interval over sentences (and over talks), sentences better / worse, and decode time.
usage: python eval/plm_report.py B [>> eval/plm_results.log]     (B+C pools the two test splits)
       python eval/plm_report.py B base+ctx     (changes against another run instead of the baseline)"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.plm_lib import P, ed, wer, boot, ctx
split = sys.argv[1] if len(sys.argv) > 1 else 'B'
meta = {m['i']: m for m in json.load(open('/home/user/data/ctx/meta.json'))}
parts = split.split('+')        # 'B+C': the two test splits pooled
def load(name):
    out = {}
    for s in parts:
        f = f'{P}/run_{s}_{name}.jsonl'
        if os.path.exists(f): out.update({x['i']: x for x in map(json.loads, open(f))})
    return out
ref_name = sys.argv[2] if len(sys.argv) > 2 else 'base'       # compare against another run, e.g. base+ctx
base = load(ref_name); ids = sorted(base)
nw = [len(base[i]['ref'].split()) for i in ids]; talks = [meta[i]['talk'] for i in ids]
top = lambda x: x['nbest'][0]['text'] if x['nbest'] else ''
import sentencepiece as spm
from hush.bias import SPM
sp = spm.SentencePieceProcessor(model_file=SPM); _rare = {}
def rare(w):
    if w not in _rare: _rare[w] = len(w) > 3 and len(sp.encode(w)) >= 2
    return _rare[w]
def rare_right(r):
    """share of the references' rare words (spelled from 2+ pieces, as eval/vocab_bias.py) that are in the top guess"""
    hit = tot = 0
    for i in ids:
        hw = set(top(r[i]).split())
        for w in base[i]['ref'].split():
            if rare(w): tot += 1; hit += w in hw
    return 100 * hit / max(tot, 1)
e0 = [ed(base[i]['ref'], top(base[i])) for i in ids]
orc = [min([ed(base[i]['ref'], h['text']) for h in base[i]['nbest']] or [n]) for i, n in zip(ids, nw)]
print(f'== split {split}: {len(ids)} clips, {sum(nw)} words, {len(set(talks))} talks; {sum(i in ctx() for i in ids)} clips have text of their talk ==')
print(f'{"run":28s} {"WER":>6s} {"change":>7s}  {"95% CI (sentences)":>20s} {"95% CI (talks)":>17s}  better/worse  top-10 oracle  s/clip  rare words right')
print(f'{ref_name + (" (app default)" if ref_name == "base" else " (reference)"):28s} {wer(e0, nw):6.2f} {"":7s}  {"":20s} {"":17s}  {"":12s}  {wer(orc, nw):6.2f}        {np.mean([base[i]["sec"] for i in ids]):.2f}   {rare_right(base):5.1f}%')
names = [set(os.path.basename(f)[len(f'run_{s}_'):-6] for f in glob.glob(f'{P}/run_{s}_*.jsonl')) for s in parts]
for name in sorted(set.intersection(*names) - {ref_name}):
    r = load(name)
    if any(i not in r for i in ids): print(f'{name:28s} incomplete ({len(r)}/{len(ids)})'); continue
    e = [ed(base[i]['ref'], top(r[i])) for i in ids]
    o = [min([ed(base[i]['ref'], h['text']) for h in r[i]['nbest']] or [n]) for i, n in zip(ids, nw)]
    lo, hi = boot(e, e0, nw); tlo, thi = boot(e, e0, nw, talks)
    b = sum(x < y for x, y in zip(e, e0)); w = sum(x > y for x, y in zip(e, e0))
    sec = np.mean([r[i]['sec'] for i in ids]) if 'sec' in r[ids[0]] else float('nan')
    print(f'{name:28s} {wer(e, nw):6.2f} {wer(e, nw) - wer(e0, nw):+7.2f}  [{lo:+6.2f}, {hi:+6.2f}]     [{tlo:+6.2f}, {thi:+6.2f}]  {b:5d}/{w:<5d}   {wer(o, nw):6.2f}        {sec:.2f}   {rare_right(r):5.1f}%')
