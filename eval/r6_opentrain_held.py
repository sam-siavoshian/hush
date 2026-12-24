"""Talks kept out of train and dev for r6/cohort's personal-training test with webcam speakers, and the table it chooses from.

    python eval/r6_opentrain_held.py table    # -> eval/r6_opentrain_talks2021.tsv (no names of people)
    python eval/r6_opentrain_held.py hold     # -> eval/r6_opentrain_held.json: FOSDEM 2021 talks with 20 minutes or more of one live face,
                                              #    never trained on, one named speaker, few frozen windows. Not chosen by how well they are read.
Every other talk by the same people is left out as well (r6_opentrain_data.clips).
"""
import os, sys, json, glob
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT
import r6_opentrain_data as D
LIST = os.path.join(ROOT, 'eval', 'r6_opentrain_held.json')


def pilot():
    """Talks the pilot run read (its training part and its dev part): the first ones that were scored."""
    ids = list(dict.fromkeys(json.loads(l)['id'].split('#')[0] for l in open(f'{OT}/match.jsonl'))); return set(ids[:next(i for i in range(1, len(ids)) if ids[i] < ids[i - 1])])


def rows():
    import r6_opentrain_lag as L
    T = D.talks(); lag = L.talk_lags(); P = pilot(); by = {}
    for t in T.values():
        for p in t['persons']: by.setdefault(D.norm(p), set()).add(t['id'])
    for f in sorted(glob.glob(f'{OT}/done/*.json')):
        s = json.load(open(f)); t = T.get(s['id'])
        if not t or t['source'] != 'FOSDEM 2021' or 'runs' not in s: continue
        sec = {k: sum(b - a for a, b, w, x in s['runs'] if x == k) for k in ('full', 'inset')}; w = [w for a, b, w, _ in s['runs'] for _ in range(max(1, int(b - a) // 10))]; l = lag.get(t['id'])
        yield dict(talk=t['id'], video=t['url'], minutes=round(s['dur'] / 60, 1), live_full_s=sec['full'], live_inset_s=sec['inset'], face_px=round(float(np.median(w))) if w else 0,
                   clips=s['clips'], lag=round(l[0], 2) if l else '', lag_spread=round(l[1], 2) if l else '', lag_clips=l[2] if l else 0, frozen=s['drop'].get('frozen picture', 0), still=s['drop'].get('mouth still', 0),
                   speakers_named=len(t['persons']), other_talks=','.join(sorted(set().union(*(by[D.norm(p)] for p in t['persons'])) - {t['id']})), part=D.split_of(t), read_by_pilot=int(t['id'] in P))


if __name__ == '__main__':
    R = list(rows()); ok = [r for r in R if r['live_full_s'] + r['live_inset_s'] >= 1200 and not r['read_by_pilot'] and r['speakers_named'] == 1 and r['frozen'] < 4]
    if sys.argv[1] == 'hold':
        if os.path.exists(LIST): raise SystemExit('the list is fixed: r6/cohort chose from it on 2026-12-23')
        json.dump(dict(why='kept for r6/cohort: personal training with webcam speakers', talks=[r['talk'] for r in ok]), open(LIST, 'w'), indent=1); print(len(ok), 'talks held')
    else:
        with open(os.path.join(ROOT, 'eval', 'r6_opentrain_talks2021.tsv'), 'w') as f:
            f.write('\t'.join(R[0]) + '\n'); f.writelines('\t'.join(map(str, r.values())) + '\n' for r in R)
        print(len(R), 'talks in the table')
    for r in ok: print({k: v for k, v in r.items() if k not in ('video', 'speakers_named', 'read_by_pilot')})
