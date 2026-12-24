"""Find candidate recordings for the open benchmark with few requests: look at a handful of frames of each video, keep
those that show one large frontal face, and choose up to two 110 s windows around such frames.

  python eval/r6_openbench_sources.py nasa      # NASA library search -> still pictures -> 8 frames of the promising ones
  python eval/r6_openbench_sources.py fosdem    # FOSDEM 2021 online talks: 8 frames each, read with HTTP seeks
  python eval/r6_openbench_sources.py write     # -> build/sources.json for eval/r6_openbench_build.py
Everything is resumable. Licences (checked on the makers' pages on 2026-12-23):
  NASA    nasa.gov/nasa-brand-center/images-and-media: "generally not subject to copyright in the United States"; credit NASA.
  FOSDEM  video.fosdem.org/2021 page footer: Creative Commons Attribution 2.0 Belgium; credit speaker and FOSDEM.
NASA astronauts are left out: branch r6/cohort uses them.
"""
import sys, os, re, json, time, itertools, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.openbench import UA, code
from eval.r6_openbench_build import B, DATA, jload, jdump, all_faces, mouth
AT = (.012, .05, .2, .35, .5, .65, .8, .93)
AST = re.compile(r'astronaut|expedition|crew.?\d|\biss0|flight engineer|artemis ii crew|jsc20\d\dm|cosmonaut|artemis team member|space ?station crew'
                 r'|poet laureate|nsync|spanish|español', re.I)   # astronauts, guests from outside, other languages
PEOPLE = {'4de7d59fd686', 'b0f617c6a58c', '27d9812ed83c', '64a37d09fb3d', '101f0771a4b0'}   # the same, by hash of the surname


def left_out(t): return bool(AST.search(t)) or any(code(w) in PEOPLE for w in re.findall(r'[a-z]+', t.lower()))
BROLL = re.compile(r'launch cover|time.?lapse|b-?roll|docking|undock|landing|rollout|spacewalk|animation|this week|nasa minute|\beva\b|isolated|flag shot|crowd|liftoff|hatch', re.I)
QUERIES = ('interview|interviews|live shots|We Asked a NASA|Ask NASA|NASA expert|explains|soundbites|career|careers|Surprisingly STEM|message|meet|profile|engineer|scientist|flight director|'
           'Women at NASA|Hispanic Heritage|Black History Month|Pride|disability|internship|reel|Mars Report|What\'s Up|NASA Science Live|podcast|tech talk|why|how|AskNASA|'
           'deputy administrator message|resource reel|bio|I am Artemis|Johnson Space Center employee|Artemis generation|veterans|STEM|student|Black Marble|climate|Earth scientist|'
           'heliophysics|eclipse expert|James Webb interview|OSIRIS-REx interviews|Lucy interviews|DART interview|technologist|small business|X-59|Glenn employee|tips|thanks|greeting|'
           'welcome|introduction|briefing|news conference|panel|town hall|center director|project manager|principal investigator').split('|')


def session():
    import requests
    s = requests.Session(); s.headers['User-Agent'] = UA; return s


def look(im, height):
    """(mouth width in pixels once the video is at most 720 high, |yaw|, number of faces)"""
    from hush.quality import yaw
    F = all_faces(im)
    return (round(mouth(F[0]) * min(1, 720 / height) * height / im.shape[0], 1), round(abs(yaw(F[0])), 2), len(F)) if F else (0, 1, 0)


def frames(url):
    import av, cv2
    o = dict(user_agent=UA)
    if os.environ.get('SSL_CERT_FILE') or os.path.exists('/root/.ccr/ca-bundle.crt'): o['ca_file'] = os.environ.get('SSL_CERT_FILE') or '/root/.ccr/ca-bundle.crt'
    if os.environ.get('HTTPS_PROXY'): o['http_proxy'] = os.environ['HTTPS_PROXY']
    c = av.open(url, options=o, timeout=30); v = c.streams.video[0]; dur = c.duration / 1e6; r = []
    for x in AT:
        c.seek(int(dur * x * 1e6)); im = next(c.decode(v)).to_ndarray(format='bgr24'); s = 960 / max(im.shape)
        r.append((x, *look(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im, min(v.height, 4320))))
    return dict(media=url, dur=dur, fps=float(v.average_rate), h=v.height, w=v.width, r=r)


def nasa_search(a):
    q, page = a
    try: return session().get('https://images-api.nasa.gov/search', params=dict(q=q, media_type='video', year_start=2020, page_size=100, page=page), timeout=40).json()['collection']['items']
    except Exception: return []


def nasa_stills(k):
    import cv2, numpy as np, requests
    s, q, r = session(), requests.utils.quote(k), []
    for i in range(1, 6):
        try: b = s.get(f'https://images-assets.nasa.gov/video/{q}/{q}~small_{i}.jpg', timeout=20)
        except Exception: break
        if b.status_code != 200: break
        im = cv2.imdecode(np.frombuffer(b.content, np.uint8), 1)
        if im is not None: m, y, n = look(im, im.shape[0]); r.append((round(m / im.shape[1] * 1920, 1), y, n))
    return k, r


def nasa_frames(k):
    import requests
    s, q = session(), requests.utils.quote(k)
    try:
        for size in ('medium', 'large', 'orig'):
            try: p = frames(f'https://images-assets.nasa.gov/video/{q}/{q}~{size}.mp4')
            except Exception as e: p = dict(err=str(e)[:80]); continue
            if min(p['h'], p['w']) >= 720: break
        if 'err' in p: return k, p
        c = s.get(f'https://images-assets.nasa.gov/video/{q}/{q}.srt', timeout=30)
        if c.status_code == 200 and '-->' in c.text:
            import hashlib
            p['srt'] = f'{DATA}/srt/{hashlib.md5(k.encode()).hexdigest()[:12]}.srt'; open(p['srt'], 'w').write(c.text)
        return k, p
    except Exception as e: return k, dict(err=str(e)[:80])


def fosdem_frames(k):
    try: return k, frames(session().head('https://video.fosdem.org/' + k, timeout=20, allow_redirects=True).url)
    except Exception as e: return k, dict(err=str(e)[:80])


def run(fn, keys, path, jobs=4):
    from multiprocessing import get_context
    P = {k: v for k, v in jload(path, {}).items() if not (isinstance(v, dict) and 'err' in v)}; keys = [k for k in keys if k not in P]; t = time.time()
    with get_context('spawn').Pool(jobs) as p:
        for n, (k, r) in enumerate(p.imap_unordered(fn, keys)):
            P[k] = r
            if n % 10 == 0: jdump(path, P); print(n, len(keys), round(time.time() - t), 's', flush=True)
    jdump(path, P); return P


def windows(p, width=110, most=2):
    d = p['dur']; hit = [x * d for x, m, y, n in p['r'] if m >= 25 and y < .25]
    if not hit: return []
    if d <= 260: return [[0, round(d, 2)]]
    out = []
    for h in hit:
        a = max(0, min(h - 60, d - width))
        if not out or a - out[-1][0] >= width: out.append([round(a, 2), round(min(d, a + width), 2)])
    return out if len(out) <= most else [out[round(i * (len(out) - 1) / (most - 1))] for i in range(most)]


def slug(s): return re.sub(r'[^A-Za-z0-9]+', '-', s).strip('-')[:48]


if __name__ == '__main__':
    os.makedirs(B, exist_ok=True); os.makedirs(f'{DATA}/srt', exist_ok=True); import requests
    if sys.argv[1] == 'nasa':
        from concurrent.futures import ThreadPoolExecutor
        D = jload(f'{B}/nasa_found.json', {})
        with ThreadPoolExecutor(3) as ex:
            for items in ex.map(nasa_search, itertools.product(QUERIES, (1, 2))):
                for i in items:
                    d = i['data'][0]; D.setdefault(d['nasa_id'], dict(title=d['title'], date=d['date_created'][:10], center=d.get('center')))
        jdump(f'{B}/nasa_found.json', D); keys = [k for k in D if not left_out(k + ' ' + D[k]['title']) and not BROLL.search(k + ' ' + D[k]['title'])]; print(len(D), 'found,', len(keys), 'to look at')
        T = run(nasa_stills, keys, f'{B}/nasa_stills.json'); good = {k: sum(m >= 45 and y < .22 and n == 1 for m, y, n in T.get(k, [])) for k in keys}
        run(nasa_frames, sorted((k for k in keys if good[k]), key=lambda k: -good[k]), f'{B}/nasa_frames.json')
    elif sys.argv[1] == 'fosdem':
        s = session(); K = []
        for d in re.findall(r'href="([A-Z]\.[^"]*/)"', s.get('https://video.fosdem.org/2021/').text):
            K += [f'2021/{d}{f}' for f in re.findall(r'href="([^"/]+\.mp4)"', s.get(f'https://video.fosdem.org/2021/{d}', timeout=30).text)]
        import random; K = sorted(set(K)); random.Random(1).shuffle(K); print(len(K), 'talks'); run(fosdem_frames, K, f'{B}/fosdem_frames.json')
    else:
        import xml.etree.ElementTree as ET
        A, Z, D = [], [], jload(f'{B}/nasa_found.json', {})
        for k, p in jload(f'{B}/nasa_frames.json', {}).items():
            if 'err' in p or p['fps'] < 24.9 or left_out(k + ' ' + D[k]['title']) or not windows(p): continue
            Z.append(dict(key='nasa-' + slug(k), source='NASA Image and Video Library', media=p['media'], page='https://images.nasa.gov/details/' + requests.utils.quote(k), licence='Public domain (NASA media usage guidelines)',
                          date=D[k]['date'], credit='NASA' + ('/' + D[k]['center'] if D[k]['center'] else ''), title=D[k]['title'], kind='studio or field', windows=windows(p), srt=p.get('srt'), hits=sum(m >= 25 and y < .25 for _, m, y, _ in p['r'])))
        x = f'{B}/fosdem21.xml'
        if not os.path.exists(x): open(x, 'wb').write(session().get('https://archive.fosdem.org/2021/schedule/xml', timeout=60).content)
        ev = {l.get('href').split('fosdem.org/')[1]: e for e in ET.parse(x).iter('event') for l in e.iter('link') if l.get('href').endswith('.mp4')}
        for k, p in jload(f'{B}/fosdem_frames.json', {}).items():
            if 'err' in p or p['fps'] < 24.9 or not windows(p): continue
            e = ev.get(k); sp = [q.text for q in e.iter('person')] if e is not None else []; sl = e.findtext('slug') if e is not None else k.split('/')[-1][:-4]
            A.append(dict(key='fosdem21-' + slug(sl), source='FOSDEM 2021 (online)', media='https://video.fosdem.org/' + k, page=f'https://archive.fosdem.org/2021/schedule/event/{sl}/', licence='CC BY 2.0 BE', date='2021-02',
                          credit=', '.join(sp + ['FOSDEM']), title=e.findtext('title') if e is not None else sl, kind='webcam', windows=windows(p), speakers=sp, hits=sum(m >= 25 and y < .25 for _, m, y, _ in p['r'])))
        for L in (A, Z): L.sort(key=lambda s: -s['hits'])
        for L in (A, Z):   # keys are cut to 48 characters: make equal ones different
            n = collections.Counter(s['key'] for s in L)
            for s in L:
                if n[s['key']] > 1: s['key'] += '-' + code(s['page'])[:6]
        old = {s['key']: s for s in jload(f'{B}/sources.json', []) if os.path.exists(f"{B}/scan/{s['key']}.0.json")}   # scanned ones keep their windows
        A, Z = ([old.get(s['key'], s) for s in L] for L in (A, Z))
        S = [x for q in itertools.zip_longest(A, Z) for x in q if x]; jdump(f'{B}/sources.json', S); print(collections.Counter(s['kind'] for s in S), 'recordings')
