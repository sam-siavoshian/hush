"""Checked sentences (eval/r6_cohort_find.py) -> eval/r6_cohort_clips.json, the list everybody uses. Prints how many
sentences each check removes. The limits were set by looking at the clips, before any lip model had read one.

  python eval/r6_cohort_freeze.py [--dry]
"""
import sys, os, json, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import cohort as C
from eval.r6_cohort_find import talking
F = f'{C.DATA}/find'
WINS, MARGIN = 0.8, 0.3   # fit_step: share of a recording's clips, and margin of a clip, in which the lips fit their own text best


def lag(rows):
    """Frames (40 ms) by which the lips come after the sound in a recording, or None if it cannot be told: the peak of lip opening
    against loudness, long clips counting more, if it is high enough and 80% of resamples agree. Early peak = the sound is late."""
    if len(rows) < 8: return None
    ks = sorted(rows[0]['corr'], key=int); X = np.array([[r['corr'][k] for k in ks] for r in rows]); w = np.array([max(0, r['T'] - 40) + 1 for r in rows]); rng = np.random.default_rng(0)
    m = np.average(X, 0, weights=w); b = m.argmax(); same = [abs(np.average(X[j], 0, weights=w[j]).argmax() - b) <= 1 for j in rng.integers(0, len(rows), (200, len(rows)))]
    return int(ks[b]) if m[b] >= 0.06 and np.mean(same) >= 0.8 else None


def named(texts_of):
    """A test for texts that hold a first or last name of anyone searched for (the names stay on the machine): such a sentence can
    tell who is speaking."""
    parts = {w for n in texts_of for w in C.norm(n).split() if len(w) > 2}
    return lambda t: bool(parts & {w[:-2] if w.endswith("'S") else w for w in t.split()})


EARLY = ('S02', 'S03', 'S04', 'S06', 'S07')   # released before the name check: their sentences with a member's name went without a replacement


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true'); a = ap.parse_args()
    people = json.load(open(f'{F}/people.json')); plan = json.load(open(f'{F}/plan.json'))
    bad = json.load(open(f'{F}/reject.json')) if os.path.exists(f'{F}/reject.json') else {}   # {nasa_id: why}, by eye (microphone before the mouth, ...)
    drop = collections.Counter(); out = {}; sources = {}; untested = set(); lags = {}
    for n, p in people.items():
        keep = []
        for k in p['recs']:
            if k in bad or not os.path.exists(f'{F}/video/{k}.json'): drop['recording rejected by eye' if k in bad else 'recording not ready'] += 1; continue
            good = []
            for r in json.load(open(f'{F}/video/{k}.json')):
                why = talking(r, p['emb']); drop[why or 'KEPT'] += 1
                if not why: good.append(dict(r, rec=k, day=plan[k]['date']))
            f = f'{F}/fit/{k}@{n.replace(" ", "_")}.json'
            if len(good) >= 5 and not os.path.exists(f): drop['recording not tested yet'] += 1; untested.add(n); continue
            fit = json.load(open(f)) if os.path.exists(f) else {}; wins = float(np.mean([x > 0 for x in fit.values()])) if fit else 0
            if len(good) < 5 or wins < WINS:
                print(f'   {n}: {k[:60]} left out: {len(good)} good clips, lips fit the text in {wins:.0%}'); drop['recording: under 5 clips, or dubbed'] += len(good); drop['KEPT'] -= len(good); continue
            ok = [r for r in good if fit[str(r['start'])] > MARGIN or fit[str(r['start'])] == 0]   # 0: compared with the same sentence, said twice
            drop['somebody else speaks'] += len(good) - len(ok); drop['KEPT'] -= len(good) - len(ok); good = ok
            L = lag(good)
            if L is None or abs(L) > 3: print(f'   {n}: {k[:60]} lips and sound: ' + ('cannot be told' if L is None else f'{L * 0.04:+.2f} s apart, left out')); lags[k] = L
            if L is not None and abs(L) > 3: drop['recording: sound and picture apart'] += len(good); drop['KEPT'] -= len(good); continue
            keep += good
        out[n] = keep
    member, anyone = named(people), named(json.load(open(f'{C.DATA}/people.json'))); listing = {}; allrecs = list(plan); fine, waiting = {}, []
    order = sorted(people, key=lambda n: (('tune', 'test', 'background').index(people[n]['group']), people[n]['sex'], people[n]['order']))
    order = [n for n in order if people[n]['group'] != 'background']   # stopped here: the coordinator asked for webcam speakers instead of more astronauts
    for i_, n in enumerate(order):   # neutral codes, fixed by the plan; the split is by day, so that no background is in both training and test
        cl = [dict(c, name=f'{c["rec"]}@{int(c["start"] * 100):07d}', rec=c['day'], file=c['rec']) for c in out[n]]
        early = f'S{i_ + 1:02d}' in EARLY
        if not early: k_ = len(cl); cl = [c for c in cl if not anyone(c['text'])]; drop['holds a name'] += k_ - len(cl)
        s = C.make_splits(cl)
        if early: s = {k: v for k, v in s.items() if not member(next(c['text'] for c in cl if c['name'] == k))}
        ready = all(os.path.exists(f'{F}/video/{k}.json') for k in people[n]['recs']) and n not in untested
        print(f'S{i_ + 1:02d} {people[n]["group"]:10} {people[n]["sex"]} {n:16} {len(cl)} clips on {len({c["rec"] for c in cl})} days', dict(collections.Counter(s.values())) if s else 'TOO FEW', '' if ready else '(recordings still to come)')
        if not ready: waiting.append(n)
        if not s or not ready: continue
        fine[n] = f'S{i_ + 1:02d}'
        code = f'S{i_ + 1:02d}'; rows = []
        for i, c in enumerate(sorted((c for c in cl if c['name'] in s), key=lambda c: (c['day'], c['file'], c['start']))):
            rid = sources.setdefault(c['file'], f'R{allrecs.index(c["file"]) + 1:03d}')
            rows.append(dict(name=f'{code}_{rid}_{int(c["start"] * 100):07d}', rec=rid, start=c['start'], end=c['end'], text=c['text'], split=s[c['name']], box=c['box'], T=c['T'], mean=c['mean']))
        listing[code] = dict(group=people[n]['group'], sex=people[n]['sex'], clips=rows)
    print(dict(drop))
    for n in []:   # (not used in the end: no background people were prepared)  someone in tune or test without enough clips: the first background person of the same sex who has them takes the place
        g = people[n]['group']
        if g == 'background' or n in fine or n in waiting: continue
        for r in order:
            if people[r]['sex'] != people[n]['sex'] or people[r]['group'] != 'background': continue
            if r in waiting: print(f'{n} ({g}) will be replaced once {r} is ready'); break
            if r in fine and listing[fine[r]]['group'] == 'background': listing[fine[r]]['group'] = g; print(f'{fine[r]} {r} replaces {n} in {g}'); break
    assert all(plan[f]['video'] == C.video_url(f) for f in sources)
    recs = {rid: dict(id=C.short_id(f), date=plan[f]['date'], sha=C.digest(plan[f]['video'])) for f, rid in sources.items()}   # no names: see cohort.addresses()
    d = dict(complete=not waiting, source='NASA Image and Video Library, images.nasa.gov. NASA content is generally not subject to copyright in the United States '
                    '(https://www.nasa.gov/nasa-brand-center/images-and-media/). Credit: NASA. No endorsement by NASA or by the people shown is implied.',
             recordings=recs, speakers=listing)
    if not a.dry:
        C.save(C.LIST, d)


if __name__ == '__main__':
    main()
