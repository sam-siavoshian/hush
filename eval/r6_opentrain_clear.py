"""Clear open video (studio, interviews) to train beside webcams: NASA's own library, public domain in the United States.

    python eval/r6_opentrain_clear.py find       # search by year -> $OT/idx/nasa_found.json, minus everybody who must stay out
    python eval/r6_opentrain_clear.py look       # still pictures: keep videos that show one large frontal face -> $OT/idx/nasa.json
    python eval/r6_opentrain_harvest.py run --index nasa --workers 3        # then as for the talks

Left out before anything is downloaded: recordings and people reserved by the open benchmark, astronauts and guests (r6/cohort uses
NASA astronauts), other languages. Afterwards faces are compared (r6_opentrain_faces.py). Licence: nasa.gov/nasa-brand-center/images-and-media,
"generally not subject to copyright in the United States"; credit NASA; no endorsement may be suggested.
"""
import os, sys, re, json, itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT
from eval.openbench import is_reserved
from eval.r6_openbench_sources import left_out, BROLL, QUERIES, nasa_stills, session
YEARS = range(2008, 2027)
QS = [q for q in QUERIES if q.lower() not in ('podcast', 'reel', 'stem', 'student', 'why', 'how')]


def named_reserved(text):
    """Any two or three words in a row that are the name of a reserved person."""
    w = re.findall(r"[\w'.-]+", text); return any(is_reserved(' '.join(w[i:i + n]).strip('.')) for n in (2, 3) for i in range(len(w) - n + 1))


def search(a):
    y, q = a
    for k in range(3):
        try: return session().get('https://images-api.nasa.gov/search', params=dict(q=q, media_type='video', year_start=y, year_end=y, page_size=100), timeout=40).json()['collection']['items']
        except Exception: pass
    return []


def find():
    D = {}
    with ThreadPoolExecutor(4) as ex:
        for items in ex.map(search, itertools.product(YEARS, QS)):
            for i in items:
                d = i['data'][0]; D.setdefault(d['nasa_id'], dict(title=d['title'], about=(d.get('description') or '')[:600], date=d['date_created'][:10], center=d.get('center') or ''))
    n = len(D); D = {k: v for k, v in D.items() if not is_reserved(f'https://images.nasa.gov/details/{k}')}; a = len(D)
    D = {k: v for k, v in D.items() if not named_reserved(v['title'] + ' . ' + v['about'])}; b = len(D)
    D = {k: v for k, v in D.items() if not left_out(k + ' ' + v['title'] + ' ' + v['about']) and not BROLL.search(k + ' ' + v['title'])}
    json.dump(D, open(f'{OT}/idx/nasa_found.json', 'w')); print(n, 'found; reserved recordings out:', n - a, '; reserved names out:', a - b, '; astronauts, guests, no speech out:', b - len(D), '; left:', len(D))
    import collections; print(sorted(collections.Counter(v['date'][:4] for v in D.values()).items()))


def export():
    """Every cut clip as link and times, no words: for the benchmark's check against its own speakers -> eval/r6_opentrain_clear.jsonl"""
    import numpy as np, r6_opentrain_data as Q
    T = Q.talks(); by = {}
    for c in Q.clips(all_clips=True):
        if c['split'] in ('clear', 'clear-dev'): by.setdefault(c['talk'], []).append({k: c[k] for k in ('k', 'kind', 't0', 't1', 'box', 'face', 'n')})
    with open(os.path.join(ROOT, 'eval', 'r6_opentrain_clear.jsonl'), 'w') as f:
        for t in sorted(by): f.write(json.dumps(dict(id=t, page=T[t]['page'], url=T[t]['url'], split=Q.split_of(T[t]), segments=by[t])) + '\n')
    print(len(by), 'films,', sum(map(len, by.values())), 'clips')


def look():
    D = json.load(open(f'{OT}/idx/nasa_found.json')); f = f'{OT}/idx/nasa_stills.json'; S = json.load(open(f)) if os.path.exists(f) else {}
    from multiprocessing import get_context
    todo = [k for k in sorted(D) if k not in S]
    with get_context('spawn').Pool(int(os.environ.get('JOBS', 2))) as p:
        for n, (k, r) in enumerate(p.imap_unordered(nasa_stills, todo)):
            S[k] = r
            if n % 50 == 0: json.dump(S, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f); print(n, 'of', len(todo), flush=True)
    json.dump(S, open(f, 'w')); import requests; out = []
    for k, v in D.items():
        good = sum(m >= 45 and y < .25 and n == 1 for m, y, n in S.get(k, []))
        if good:
            q = requests.utils.quote(k); import hashlib
            out.append(dict(id='nasa_' + hashlib.sha256(k.encode()).hexdigest()[:12], source='NASA ' + v['date'][:4], licence='Public domain (NASA media usage guidelines)', url=f'https://images-assets.nasa.gov/video/{q}/{q}~medium.mp4',
                            page=f'https://images.nasa.gov/details/{q}', room='nasa/' + k, title=v['title'], persons=[], date=v['date'], stills=good))
    json.dump(out, open(f'{OT}/idx/nasa.json', 'w'), indent=0); print(len(out), 'videos with a large frontal face, by still pictures:', sum(t['stills'] > 1 for t in out), 'with two or more')


if __name__ == '__main__':
    globals()[sys.argv[1]]()
