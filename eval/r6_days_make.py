"""People who spoke at a webcam on two days: FOSDEM 2021 and FOSDEM 2022, both held online (video.fosdem.org, CC BY 2.0 BE; credit: the
speaker named on each talk's page). For docs/research/r6_days.md. Names, faces and texts stay in /home/user/data/days.

  pairs            one-speaker talks of the same person in both years, without anyone the project keeps for tests -> pairs.json
  probe [i/n]      14 key frames of every talk: how many faces, how large, who -> probe/ID.json
  choose           one talk per year and person, same face, enough minutes; order by hash -> chosen.json, sheet.jpg to look at
  make ID          sound, texts and clips of one talk (r6/cohort's rules) -> web/talks/ID.json; the video is deleted afterwards
  lag              picture against sound per talk -> web/lag.json (the first step that uses a lip model, only to measure time)
  texts P07,P08    on a second machine: recognize the sound of these people's talks again and take only sentences whose hash is in the list
  build P07,P08    crops of the listed clips
  freeze           cut with the lag, split, number the people -> list.json (with texts, stays here) and eval/r6_days_list.json (without)
Uses eval/cohort.py and the webcam scripts of r6/cohort ($HUSH_COHORT_CODE, a checkout of 45e853f or later)."""
import sys, os, json, re, time, hashlib, collections
CODE = os.environ.get('HUSH_COHORT_CODE', '/home/user/cohort_wt'); sys.path.insert(0, CODE); os.environ.setdefault('OPENCV_LOG_LEVEL', 'ERROR')
import numpy as np
D = '/home/user/data/days'; PUBLIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_days_list.json')
norm = lambda n: ' '.join(n.lower().split())
# r6/cohort's webcam people W01 to W12
COHORT = '''mame reuse webperf_browser_contributions hypercore tims_webrtc_history xlivebg perl_in_2025 microwatt_grows_up
greatcloudmigrationnetworkmeshauto qaops applicationcentricdeploymentwithforemankatello
improving_the_developer_experience_of_infrastructure_as_code_and_gitops'''.split()


def pairs(least=15):
    """sched2021.xml and sched2022.xml are https://archive.fosdem.org/YEAR/schedule/xml; code/eval/ holds openbench.py and its reserved.txt of main."""
    import importlib.util, xml.etree.ElementTree as ET
    m = importlib.util.module_from_spec(s := importlib.util.spec_from_file_location('ob', f'{D}/code/eval/openbench.py')); s.loader.exec_module(m); reserved = m.is_reserved
    E = []
    for y in (2021, 2022):
        for e in ET.parse(f'{D}/sched{y}.xml').getroot().iter('event'):
            h, mi = map(int, e.findtext('duration').split(':')); slug = e.findtext('slug')
            v = [l.get('href') for l in e.iter('link') if (l.get('href') or '').endswith('.mp4') and '/validate.' not in l.get('href')]
            E.append(dict(id=f'{y}_{slug}', year=y, url=v[0] if v else '', page=f'https://archive.fosdem.org/{y}/schedule/event/{slug}/', minutes=h * 60 + mi, who=[norm(p.text) for p in e.iter('person')]))
    bad = {p for e in E for p in e['who'] if reserved(p) or reserved(e['page'].replace('archive.', '')) or reserved(e['url']) or e['id'][5:] in COHORT and e['year'] == 2021}
    by = collections.defaultdict(lambda: {2021: [], 2022: []})
    for e in E:
        if len(e['who']) == 1 and e['url'] and e['minutes'] >= least: by[e['who'][0]][e['year']].append({k: e[k] for k in ('id', 'url', 'page', 'minutes')})
    out = [dict(name=p, person=hashlib.sha256(p.encode()).hexdigest()[:12], A=v[2021], B=v[2022]) for p, v in sorted(by.items()) if v[2021] and v[2022] and p not in bad]
    json.dump(out, open(f'{D}/pairs.json', 'w'), indent=0); print(len(out), 'people,', sum(len(p['A']) + len(p['B']) for p in out), 'talks')


def probe(share='0/1', n=14):
    import cv2
    from eval import cohort as C
    cv2.setNumThreads(1); os.makedirs(f'{D}/probe', exist_ok=True); i, k = map(int, share.split('/'))
    det = cv2.FaceDetectorYN.create(f'{C.DATA}/models/yunet.onnx', '', (640, 360), 0.7); rec = cv2.FaceRecognizerSF.create(f'{C.DATA}/models/sface.onnx', '')
    for t in [t for p in json.load(open(f'{D}/pairs.json')) for t in p['A'] + p['B']][i::k]:
        f = f'{D}/probe/{t["id"]}.json'
        if os.path.exists(f): continue
        t0 = time.time(); io = C.RangeIO(t['url']); import av; c = av.open(io); s = c.streams.video[0]; s.codec_context.skip_frame = 'NONKEY'; dur = float(c.duration / 1e6); rows = []
        for q in np.linspace(.06, .94, n):
            try: c.seek(int(q * dur / s.time_base), stream=s); fr = next(c.decode(s))
            except (StopIteration, av.error.FFmpegError): continue
            im = fr.to_ndarray(format='bgr24'); g = cv2.resize(im, (640, round(640 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA); u = im.shape[1] / 640
            det.setInputSize(g.shape[1::-1]); _, B = det.detect(g); B = [np.r_[b[:14] * u, b[14:]].astype(np.float32) for b in (B if B is not None else []) if b[2] * 2 > 28]
            e = [rec.feature(rec.alignCrop(im, b))[0] for b in B[:2]]
            rows.append(dict(at=float(fr.pts * s.time_base), faces=[round(float(b[2] * 1280 / im.shape[1])) for b in B], emb=[[round(float(v), 4) for v in x / np.linalg.norm(x)] for x in e]))
        json.dump(dict(seconds=dur, size=[s.width, s.height], fps=float(s.average_rate or 0), rows=rows), open(f, 'w')); c.close()
        print(t['id'][:50], f'{dur / 60:.0f} min', [r['faces'] for r in rows], f'{io.bytes / 1e6:.0f} MB {time.time() - t0:.0f}s', flush=True); time.sleep(1)


LEAST, FACE, SAME = 10, 58, 0.40   # minutes alone in view in each talk; face width at 1280; cosine of the identity vectors of the two years


def seen(t):
    """-> (minutes with exactly one face of FACE or more, its median width, mean identity vector, times of those frames)"""
    f = f'{D}/probe/{t["id"]}.json'
    if not os.path.exists(f): return 0, 0, None, []
    p = json.load(open(f)); R = [r for r in p['rows'] if len(r['faces']) == 1 and r['faces'][0] >= FACE]
    if not R: return 0, 0, None, []
    e = np.array([r['emb'][0] for r in R]); who = e[(e @ e.T > .5).sum(1).argmax()]; k = e @ who > .5; m = e[k].mean(0)
    return p['seconds'] / 60 * k.sum() / max(1, len(p['rows'])), float(np.median([r['faces'][0] for r, z in zip(R, k) if z])), m / np.linalg.norm(m), [r['at'] for r, z in zip(R, k) if z]


def choose():
    from eval import cohort as C
    out, why = [], collections.Counter()
    for p in json.load(open(f'{D}/pairs.json')):
        best = []
        for y in 'AB':
            c = sorted(((seen(t), t) for t in p[y]), key=lambda z: -z[0][0]); best.append(c[0])
        (a, ta), (b, tb) = best
        if min(a[0], b[0]) < LEAST: why['too few minutes alone'] += 1; continue
        cos = float(a[2] @ b[2])
        if cos < SAME: why['not clearly the same face'] += 1; continue
        why['chosen'] += 1; out.append(dict(name=p['name'], cos=round(cos, 2), A=dict(ta, alone=round(a[0]), face=a[1], at=a[3]), B=dict(tb, alone=round(b[0]), face=b[1], at=b[3])))
    out.sort(key=lambda q: C.rank(q['A']['id'])); json.dump(out, open(f'{D}/chosen.json', 'w'), indent=0); print(dict(why))
    for i, q in enumerate(out): print(i, f'cos {q["cos"]:.2f}', *(f'{y}: {q[y]["alone"]} min, face {q[y]["face"]:.0f}, {q[y]["id"][:40]}' for y in 'AB'), sep=' | ')


def after_intro(path, min_face, first, intro=180):
    """r6/cohort's rule ends a talk where a second face stays in the picture. In some talks the host is already there at the start, to
    introduce the speaker, and nothing was left. If the rule leaves under 5 minutes: two faces in the first 3 minutes are the introduction,
    the talk starts 10 s after them, and the rule holds from there."""
    import av, cv2
    from eval import cohort as C
    st = first(path, min_face)
    if sum(b - a for a, b in st) >= 300: return st
    det = cv2.FaceDetectorYN.create(f'{C.DATA}/models/yunet.onnx', '', (640, 360), 0.7); at = []
    with av.open(path) as c:
        s = c.streams.video[0]; s.codec_context.skip_frame = 'NONKEY'; last = -9
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t - last < 2: continue
            last = t; g = f.to_ndarray(format='bgr24'); g = cv2.resize(g, (640, round(640 * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA); det.setInputSize(g.shape[1::-1]); _, B = det.detect(g)
            w = [] if B is None else [b[2] * 2 for b in B if b[2] * 2 > 28]; at.append((t, len(w) == 1 and w[0] >= min_face, len(w) > 1))
    return from_intro(at, intro)


def from_intro(at, intro=180):
    """[(time, one good face, two faces)] -> stretches"""
    t0 = max([t for t, _, two in at if two and t < intro], default=-10) + 10; at = [a for a in at if a[0] >= t0]; two = [a[2] for a in at]
    at = at[:next((i for i in range(len(at)) if two[i] and sum(two[i:i + 5]) >= 3), len(at))]; out = []
    for (t, ok, _), (u, ok2, _) in zip(at, at[1:]):
        if ok and ok2 and u - t < 15:
            if out and out[-1][1] == t: out[-1] = (out[-1][0], u)
            else: out.append((t, u))
    return out


def webcam():
    import eval.r6_cohort_webcam_make as M
    M.W = f'{D}/web'; os.makedirs(f'{M.W}/talks', exist_ok=True)
    if not hasattr(M, 'first_alone'): M.first_alone = M.alone; M.alone = lambda path, min_face: after_intro(path, min_face, M.first_alone)
    return M


def make(only):
    M = webcam(); t = next(q[y] for q in json.load(open(f'{D}/chosen.json')) for y in 'AB' if q[y]['id'] == only)
    M.make(t)


def lag(): webcam().lag()


def split(cl, n_test=(20, 40), n_rec=20, gap=30):
    """One talk's clips -> {name: 'rec20' | 'test'} or None. Test: the last third (r6/cohort's rule), clips heard alike first; training: 20
    clips that end at least `gap` seconds before it, by hash; its first 10 are also half of the two-day training set."""
    from eval import cohort as C
    cl = sorted(cl, key=lambda c: c['start']); k = max(n_test[0], round(len(cl) / 3))
    if len(cl) < n_test[0] + n_rec: return None
    late = cl[-k:]; t0 = late[0]['start']; test, seen_ = [], set()
    for c in sorted(late, key=lambda c: (not c['same'], C.rank(c['name']))):
        if c['text'] not in seen_ and len(test) < n_test[1]: test.append(c); seen_.add(c['text'])
    early, used = [], set()
    for c in sorted((c for c in cl if c['end'] <= t0 - gap), key=lambda c: C.rank(c['name'])):
        if c['text'] not in seen_ | used: early.append(c); used.add(c['text'])
    if len(test) < n_test[0] or len(early) < n_rec: return None
    return {c['name']: 'test' for c in test} | {c['name']: 'rec20' for c in early[:n_rec]}


def key(name, text):
    """Tells whether two machines have the same sentence for a clip, without showing it."""
    return hashlib.sha256(f'{name}:{text}'.encode()).hexdigest()[:16]


def texts(only):
    """Spoken sentences are not in the public list. This makes them again with the same recognizers -> list.json here, for these people."""
    M = webcam(); L = json.load(open(PUBLIC)); people = {}; miss = 0
    os.makedirs(f'{M.W}/tmp', exist_ok=True)
    for p in only.split(','):
        people[p] = {}
        for y in 'AB':
            t = L['talks'][p + y]; tid = f'{p}{y}'; f = f'{M.W}/talks/{tid}.json'
            for _ in range(2):   # the first call makes the texts, the second the pictures
                if not os.path.exists(f): M.make(dict(id=tid, url=t['video']))
            have = {key(c['name'], q['text']): q['text'] for q in json.load(open(f))['rows'] for c in L['people'][p][y] if abs(q['start'] + t['lag'] - c['start']) < .02}
            for c in L['people'][p][y]:
                if c['sha'] in have: c['text'] = have[c['sha']]
                else: miss += 1; print('NOT THE SAME TEXT', c['name'], flush=True)
            people[p][y] = L['people'][p][y]; print(p + y, len(people[p][y]), 'clips', flush=True)
    json.dump(dict(talks={k: v for k, v in L['talks'].items() if k[:-1] in people}, people=people), open(f'{D}/list.json', 'w')); print('done, clips without the same text:', miss)


def freeze(most=16):
    """The first `most` people, in the order of chosen.json, whose two talks both pass."""
    import cv2
    from eval import cohort as C
    from eval.r6_cohort_freeze import named
    M = webcam(); L = json.load(open(f'{M.W}/lag.json')); own = json.load(open(f'{D}/drop.json')) if os.path.exists(f'{D}/drop.json') else {}
    det = cv2.FaceDetectorYN.create(f'{C.DATA}/models/yunet.onnx', '', (640, 360), 0.7); rec = cv2.FaceRecognizerSF.create(f'{C.DATA}/models/sface.onnx', ''); people = {}; talks = {}
    for q in json.load(open(f'{D}/chosen.json')):
        if len(people) == int(most): break
        if not all(os.path.exists(f'{M.W}/talks/{q[y]["id"]}.json') and q[y]['id'] in L for y in 'AB'): continue
        isname = named([q['name']]); days = {}
        for y in 'AB':
            t = q[y]; d, spread, n = L[t['id']]; d = d if abs(d) >= .06 else 0.0
            cl = [dict(c, name=f'{t["id"]}@{c["start"]}', same=c['err_asr'] == 0) for c in M.usable(t['id']) if not isname(c['text']) and c['start'] not in own.get(t['id'], [])]
            if n < 5 or spread > .2: print(t['id'], f'lag not steady ({spread} s on {n})'); break
            if not split(cl): print(t['id'], len(cl), 'clips: too few'); break
            ok = {c['name'] for c in cl}; cl = [c for c in M.cut(t, d, cl, det, rec) if c['name'] in ok]; s = split(cl)   # what was cut earlier can hold sentences dropped since
            if not s: print(t['id'], len(cl), 'clips after cutting: too few'); break
            days[y] = (t, d, [dict(c, split=s[c['name']]) for c in cl if c['name'] in s])
        if len(days) < 2: continue
        code = f'P{len(people) + 1:02d}'; people[code] = {}
        for y, (t, d, cl) in days.items():
            talks[code + y] = dict(date={'A': '2021-02', 'B': '2022-02'}[y], video=t['url'], page=t['page'], licence='CC BY 2.0 BE', lag=d)
            people[code][y] = [dict(name=f'{code}{y}_{int(round(c["start"] * 100)):07d}', **{k: c[k] for k in ('start', 'end', 'text', 'split', 'same', 'box', 'T', 'mean', 'face')}) for c in cl]
        print(code, q['A']['id'][:40], q['B']['id'][:40], {y: collections.Counter(c['split'] for c in people[code][y]) for y in 'AB'}, flush=True)
    out = dict(source='FOSDEM 2021 and 2022 online talks, video.fosdem.org, CC BY 2.0 BE (https://creativecommons.org/licenses/by/2.0/be/). Credit: the speaker named on each page.', talks=talks, people=people)
    json.dump(out, open(f'{D}/list.json', 'w')); print('fingerprint', hashlib.sha256(json.dumps(people, sort_keys=True).encode()).hexdigest()[:12])
    for v in people.values():
        for cl in v.values(): [c.update(sha=key(c['name'], c.pop('text'))) for c in cl]
    json.dump(out, open(PUBLIC, 'w'), indent=0)


def build(only=''):
    """Crops of every listed clip -> crops/NAME.npy"""
    import cv2
    from eval import cohort as C
    L = json.load(open(f'{D}/list.json')); os.makedirs(f'{D}/crops', exist_ok=True); bad = 0
    for k, t in L['talks'].items():
        if only and k[:-1] not in only.split(','): continue
        cl = [c for c in L['people'][k[:-1]][k[-1]] if not os.path.exists(f'{D}/crops/{c["name"]}.npy')]
        if not cl: continue
        v = C.Video(t['video'])
        for c in cl:
            fr, ts = v.frames(c['start'], c['end']); x, _ = C.crop_frames(fr, ts, C.track(fr, ts, c['box'])); ok = x is not None and len(x) == c['T'] and abs(float(x.mean()) - c['mean']) < 1; bad += not ok
            if x is not None: np.save(f'{D}/crops/{c["name"]}.npy', x)
            if not ok: print('CHECK', c['name'], None if x is None else (len(x), c['T'], float(x.mean()), c['mean']), flush=True)
        print(k, 'built', flush=True)
    print('done, clips that differ from the list:', bad)


if __name__ == '__main__': globals()[sys.argv[1]](*sys.argv[2:])
