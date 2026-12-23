"""Correction 1 of the frozen lists (2972e54): takes out clips whose mouth never moves (a photo on a slide, a listener): standard
deviation of the lip opening under 0.01 of the mouth's width. None of 547 clips whose text clearly fits the lips is under that. Nothing else
changes: no clip is added or moved, no speaker or part changes. Lag between picture and sound was tested too (eval/r6_openbench_lag.py) and
led to no change.

  python eval/r6_openbench_correct.py        # needs build/ of the benchmark machine
"""
import sys, os, json, glob, hashlib, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, LISTS, code
from eval.r6_openbench_build import B, jload

STILL = 0.01
X = {code(c['id']): c for c in map(jload, glob.glob(f'{B}/clip/*.json')) if 'emb' in c}
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
frozen = {s: subprocess.run(['git', '-C', root, 'show', f'2972e54:eval/openbench/{s}.jsonl'], capture_output=True, text=True, check=True).stdout for s in ('dev', 'report')}
if not os.path.exists(f'{B}/sealed_2972e54.jsonl'): open(f'{B}/sealed_2972e54.jsonl', 'w').write(open(f'{B}/sealed.jsonl').read())
frozen['sealed'] = open(f'{B}/sealed_2972e54.jsonl').read(); assert hashlib.sha256(frozen['sealed'].encode()).hexdigest().startswith('51da5a993844')
out = {}
for s, txt in frozen.items():
    keep, still = [], 0
    for c in map(json.loads, txt.splitlines()):
        x = X[c.get('was') or code(c['id'])]
        if np.std(x['aperture']) < STILL: still += 1; continue
        keep.append(c)
    t = ''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in keep); h = hashlib.sha256(t.encode()).hexdigest(); n = len({c['speaker'] for c in keep}); out[s] = t
    print(f'{s}: {len(txt.splitlines())} -> {len(keep)} clips, {n} speakers; still mouth {still}; {h[:16]}')
    if s == 'sealed': open(f'{B}/sealed.jsonl', 'w').write(t); open(f'{LISTS}/sealed.sha256', 'w').write(f'{h}  sealed.jsonl  {len(keep)} clips, {n} speakers  (correction 1)\n')
    else: open(f'{LISTS}/{s}.jsonl', 'w').write(t)
    open(f'{B}/draft_{s}.jsonl', 'w').write(t)
