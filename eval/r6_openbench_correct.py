"""Correction 1 of the frozen lists (2972e54): takes out clips whose mouth never moves, and moves the pictures where the sound is clearly
early or late (rules: eval/r6_openbench_lag.py). Nothing else changes: no clip is added, no speaker or part changes.

  python eval/r6_openbench_correct.py        # needs build/ of the benchmark machine
"""
import sys, os, json, glob, hashlib, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, LISTS, code, locate
from eval.r6_openbench_build import B, jload, clip
from eval.r6_openbench_lag import STILL

lag = {k: v for k, v in jload(f'{B}/lag.json').items() if v['verdict'] == 'shift'}
X = {code(c['id']): c for c in map(jload, glob.glob(f'{B}/clip/*.json')) if 'emb' in c}
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
frozen = {s: subprocess.run(['git', '-C', root, 'show', f'2972e54:eval/openbench/{s}.jsonl'], capture_output=True, text=True, check=True).stdout for s in ('dev', 'report')}
if not os.path.exists(f'{B}/sealed_2972e54.jsonl'): open(f'{B}/sealed_2972e54.jsonl', 'w').write(open(f'{B}/sealed.jsonl').read())
frozen['sealed'] = open(f'{B}/sealed_2972e54.jsonl').read(); assert hashlib.sha256(frozen['sealed'].encode()).hexdigest().startswith('51da5a993844')
out = {}
for s, txt in frozen.items():
    keep, still, moved, lost = [], 0, 0, 0
    for c in map(json.loads, txt.splitlines()):
        x = X[c.get('was') or code(c['id'])]; k = lag.get(f"{x['rec']}.{x['win']}")
        if np.std(x['aperture']) < STILL: still += 1; continue
        if k:   # lag > 0: the sound is late, so the pictures of these words come earlier
            d = k['lag']; r = dict(x, start=round(max(0, c['start'] - d), 3), end=round(c['end'] - d, 3)); new = f"{c['id'].rsplit('-', 1)[0]}-{round(r['start'] * 100):06d}"
            loc = locate([c])[0]; i, why = clip((dict(media=loc['media']), {q: r[q] for q in ('rec', 'win', 'text', 'start', 'end', 'agree', 'caption')}, new)); y = jload(f'{B}/clip/{new}.json', {})
            if 'fingerprint' not in y: lost += 1; print(s, 'shifted clip fails the frame checks', why); continue
            c = dict(c, id=new, start=r['start'], end=r['end'], picture_moved=round(-d, 2), **{q: y[q] for q in ('mouth_px', 'yaw', 'live_fps', 'shake', 'sharpness', 'fingerprint')}); c.pop('was', None); moved += 1
        keep.append(c)
    t = ''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in keep); h = hashlib.sha256(t.encode()).hexdigest(); n = len({c['speaker'] for c in keep}); out[s] = t
    print(f'{s}: {len(txt.splitlines())} -> {len(keep)} clips, {n} speakers; still mouth {still}, pictures moved {moved}, failed after moving {lost}; {h[:16]}')
    if s == 'sealed': open(f'{B}/sealed.jsonl', 'w').write(t); open(f'{LISTS}/sealed.sha256', 'w').write(f'{h}  sealed.jsonl  {len(keep)} clips, {n} speakers  (correction 1)\n')
    else: open(f'{LISTS}/{s}.jsonl', 'w').write(t)
    open(f'{B}/draft_{s}.jsonl', 'w').write(t)
