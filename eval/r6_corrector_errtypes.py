"""Substitutions, deletions and insertions per 100 reference words, by video kind (webcam / studio or field), for
runs in eval/openbench.py's format, all on the clips every run has. Also beam seconds per sentence and words written.

    python eval/r6_corrector_errtypes.py --split dev --part new BASE.jsonl RUN.jsonl ...
"""
import argparse, os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_corrector_stats import align
from eval.openbench import meta, only, normalize

ap = argparse.ArgumentParser(); ap.add_argument('--split', default='dev'); ap.add_argument('--part', default='')
ap.add_argument('runs', nargs='+'); a = ap.parse_args()
m = {c['id']: c for c in meta(a.split)}
runs = []
for p in a.runs:
    d = {}
    for l in open(p):
        r = json.loads(l)
        if r['id'] in m and r['id'] not in d: d[r['id']] = r
    runs.append(d)
ids = [r['id'] for r in only([dict(id=i, speaker=c['speaker']) for i, c in m.items()], a.part if a.split == 'dev' else '')]
ids = [i for i in ids if all(i in d for d in runs)]
print(f'{len(ids)} clips of {a.split} {a.part}')
print(f'{"run":28s} {"kind":16s} {"clips":>5s} {"words":>6s} {"WER":>6s} {"sub":>6s} {"del":>6s} {"ins":>6s} {"hyp/ref":>8s} {"sec":>6s}')
for p, d in zip(a.runs, runs):
    for kind in ('all', 'webcam', 'studio or field'):
        sel = [i for i in ids if kind == 'all' or m[i]['kind'] == kind]
        c = collections.Counter(); n = nh = 0
        for i in sel:
            ref = normalize(m[i]['text']).split(); hyp = normalize(d[i]['nbest'][0]['text'] if d[i]['nbest'] else '').split()
            n += len(ref); nh += len(hyp)
            for x, y in align(ref, hyp):
                if x != y: c['sub' if x and y else 'del' if x else 'ins'] += 1
        sec = np.mean([d[i].get('sec', 0) or 0 for i in sel])
        print(f'{os.path.basename(p)[:28]:28s} {kind:16s} {len(sel):5d} {n:6d} {100 * sum(c.values()) / n:6.2f} {100 * c["sub"] / n:6.2f} '
              f'{100 * c["del"] / n:6.2f} {100 * c["ins"] / n:6.2f} {nh / n:8.3f} {sec:6.2f}')
