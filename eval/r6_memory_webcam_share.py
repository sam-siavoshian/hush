"""web/talks/ID.json without the spoken texts (they stay on the machine), without face vectors and without sentences that hold a person's name -> OUT/talks/ID.json, web/lag.json -> OUT/lag.json.
usable() must choose the same clips from the new file. Run in a checkout of r6/cohort (6a01cdf or later): python r6_memory_webcam_share.py OUT"""
import sys, os, json, numpy as np
sys.path.insert(0, os.getcwd())
import eval.r6_cohort_webcam_make as M
from eval.r6_cohort_freeze import named
F, W = M.F, M.W; out = sys.argv[1]; os.makedirs(f'{out}/talks', exist_ok=True); names = json.load(open(f'{W}/names.json')); lag = json.load(open(f'{W}/lag.json')); L = {}
OTHERS = {'microwatt_grows_up': (75.01, 1659.15, 1666.87), 'perl_in_2025': (96.33, 384.12, 391.98)}   # found by reading: sentences that name other people
KEEP = ('start', 'end', 'err_asr', 'words', 'box', 'still', 'faces', 'T', 'mean', 'face', 'yaw', 'yawmax', 'open_std', 'motion')
for t in json.load(open(f'{W}/fill.json')):
    t = t['id']; p = f'{W}/talks/{t}.json'
    if not os.path.exists(p): print(t, 'NOT DONE'); continue
    d = json.load(open(p)); is_own = named([names[t]]); own = lambda q: is_own(q['text']) or q['start'] in OTHERS.get(t, ()); R = [q for q in d['rows'] if 'T' in q]; before = [q for q in M.usable(t)]
    if R:   # the person seen most, as in usable()
        E = np.array([np.array(q['emb']) / np.linalg.norm(q['emb']) for q in R]); who = E[(E @ E.T > F.SAME).sum(1).argmax()]; who = E[E @ who > F.SAME].mean(0); who /= np.linalg.norm(who)
    rows = []
    for q in d['rows']:
        if own(q): continue
        r = {k: q[k] for k in KEEP if k in q}
        if 'T' in q: r['emb'] = [1, 0] if np.dot(q['emb'], who) / np.linalg.norm(q['emb']) >= F.SAME else [0, 1]
        rows.append(r)
    json.dump(dict(stretches=d['stretches'], sentences=d['sentences'], rows=rows), open(f'{out}/talks/{t}.json', 'w'), indent=0)
    keep, M.W = M.W, out
    try: after = M.usable(t)
    finally: M.W = keep
    a, b = [q['start'] for q in before if not own(q)], [q['start'] for q in after]
    print(f'{t[:46]:46} rows {len(d["rows"]):3} with a name {len(d["rows"]) - len(rows)}  usable {len(before):3} -> {len(b):3}', 'same' if a == b else f'DIFFERENT {sorted(set(a) ^ set(b))}', lag.get(t))
    if t in lag: L[t] = lag[t]
json.dump(L, open(f'{out}/lag.json', 'w'), indent=0)
