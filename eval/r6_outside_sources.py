"""Webcam talks that are not from FOSDEM, for testing only (eval/outside.jsonl): which talks could be used?

    python eval/r6_outside_sources.py index     # talks of the events below, without speakers known to the benchmark or to r6/opentrain
    python eval/r6_outside_sources.py look      # 8 frames of each, read with HTTP seeks, one talk at a time
    python eval/r6_outside_sources.py write     # -> build/sources.json for eval/r6_openbench_build.py (scan, text, third, clips)

Data in /home/user/data/outside ($OPENBENCH_DATA for the pipeline). Licences, read on the publishers' pages on 2026-12-23:
  State of the Map 2021  2021.stateofthemap.org/calls/general: recordings "under the Creative Commons Attribution International 3.0 or later"
  DebConf 20 and 21      debconf20/21.debconf.org/cfp: recordings "under the DebConf license (MIT/Expat)"; LICENSE file of the archive
Left out: Arch Conf 2020 (non-commercial), State of the Map 2020 and others (no statement found).
Names are used here to keep people apart and stay on this machine (build/private_*.json); no list that is published holds one.
"""
import json, os, re, subprocess, sys, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('OPENBENCH_DATA', '/home/user/data/outside')
from eval.openbench import code, is_reserved
from eval.r6_openbench_build import B, jload, jdump
from eval.r6_openbench_sources import frames, session, windows
FACE = 200          # face width in pixels at 720 lines; the mouth is 0.37 of it


def words(name): return ' '.join(re.sub(r'[^a-z ]', ' ', __import__('unicodedata').normalize('NFKD', name.lower()).encode('ascii', 'ignore').decode()).split())


def index():
    s = session(); T = []
    for e in s.get('https://api.media.ccc.de/public/conferences/sotm2021', timeout=60).json()['events']:
        v = [r for r in s.get(e['url'], timeout=60).json()['recordings'] if r['mime_type'] == 'video/mp4' and r['height'] >= 720]
        if v and e['original_language'] == 'eng':
            v = min(v, key=lambda r: ('-eng-' not in r['recording_url'], r['size']))
            T.append(dict(key='sotm21-' + re.search(r'sotm2021-(\d+)', v['recording_url']).group(1), source='State of the Map 2021', licence='CC BY 3.0 or later', media=v['recording_url'], page=e['frontend_link'], date='2021-07', names=e['persons'], title=e['title']))
    for y in (20, 21):
        X = ET.fromstring(s.get(f'https://debconf{y}.debconf.org/schedule/pentabarf.xml', timeout=60).content); base = f'https://meetings-archive.debian.net/pub/debian-meetings/20{y}/DebConf{y}/'
        by = {}
        for e in X.iter('event'): by[re.sub('-+', '-', re.sub(r'[ _]+', '-', re.sub(r"[^a-z0-9 _-]", '', e.findtext('title').lower())))[:40]] = e
        for f in sorted(set(re.findall(r'href="([^"]+[.]webm)"', s.get(base, timeout=60).text))):
            if '.lq.' in f: continue
            n = re.sub('-+', '-', re.sub(r'^(debconf[0-9]+-)?[0-9]+-', '', f)[:-5])[:40]; e = by.get(n)
            if e is not None: T.append(dict(key=f'dc{y}-' + e.get('id'), source=f'DebConf{y}', licence='MIT (Expat)', media=base + f, page=f'https://debconf{y}.debconf.org/talks/', date=f'20{y}-08', names=[p.text for p in e.iter('person')], title=e.findtext('title')))
    # people known to the benchmark (hashed names) or to r6/opentrain (all speakers of FOSDEM 2021 and 2022, used or not)
    known = set()
    for y in (2021, 2022): known |= {words(p.text) for p in ET.fromstring(s.get(f'https://archive.fosdem.org/{y}/schedule/xml', timeout=90).content).iter('person')}
    out = [t for t in T if t['names'] and not any(words(n) in known or is_reserved(n) for n in t['names']) and len({t['key']}) == 1]
    print({k: sum(t['source'] == k for t in T) for k in {t['source'] for t in T}}, 'talks;', len(out), 'without a known speaker:', {k: sum(t['source'] == k for t in out) for k in {t['source'] for t in out}}, '; different people', len({words(n) for t in out for n in t['names']}))
    os.makedirs(B, exist_ok=True); jdump(f'{B}/private_talks.json', out)


def look():
    P = jload(f'{B}/frames.json', {})
    for i, t in enumerate(jload(f'{B}/private_talks.json')):
        if t['key'] in P and 'err' not in P[t['key']]: continue
        try: P[t['key']] = frames(t['media'])
        except Exception as e: P[t['key']] = dict(err=str(e)[:100])
        jdump(f'{B}/frames.json', P); print(i, t['key'], P[t['key']].get('err') or [(m, y, n) for _, m, y, n in P[t['key']]['r']], flush=True)


def write():
    """Up to three stretches of 110 s per talk around a frame with one frontal face of at least FACE pixels."""
    P, S = jload(f'{B}/frames.json'), []
    for t in jload(f'{B}/private_talks.json'):
        p = P.get(t['key'])
        if not p or 'err' in p or p['fps'] < 24.9: continue
        if any(len(words(n).split()) < 2 for n in t['names']): continue      # only a nickname is published: cannot be told apart from known people
        p['r'] = [(x, m if m >= 0.37 * FACE and n == 1 else 0, y, n) for x, m, y, n in p['r']]; w = windows(p, most=3)
        if w: S.append(dict(key=t['key'], source=t['source'], media=t['media'], page=t['page'], licence=t['licence'], date=t['date'], kind='webcam', windows=w, speakers=[code(words(n)) for n in t['names']]))
    jdump(f'{B}/sources.json', S); print(len(P), 'talks looked at,', sum('err' in p for p in P.values()), 'unreadable,', sum(p.get('fps', 99) < 24.9 for p in P.values()), 'under 25 fps;', len(S), 'with a large face:', {k: sum(s['source'] == k for s in S) for k in {s['source'] for s in S}}, '; people named', len({n for s in S for n in s['speakers']}))


if __name__ == '__main__':
    dict(index=index, look=look, write=write)[sys.argv[1]]()
