"""The Round 6 cohort: people talking to a camera, rebuilt the same way on any machine, for personal-training work.

Source: in-flight and ground interviews published by NASA in its own library (images.nasa.gov), 2020 and later. NASA
content is generally not subject to copyright in the United States, so this list (recording ids, times, text; no names) may be
published; the video itself stays outside the repository. How the list was made: docs/research/r6_cohort.md and
eval/r6_cohort_find.py. This file only rebuilds and serves it.

  python eval/cohort.py list                     # speakers, groups, clips per split, licence and dates
  python eval/cohort.py build all                # or: build tune | test | background | S01 S02 ... (safe to re-run)
  python eval/cohort.py build webcam             # the second list: people at home webcams (also webcam-tune, webcam-test)
  python eval/cohort.py check                    # are the crops complete and the same as everywhere else?

  from eval import cohort
  cohort.speakers('tune')                        # ['S01', ...]   groups: tune, test, background
  cohort.load('S01', 'test')                     # [(name, crops (T,96,96) uint8, text)]   splits: test, rec20, train
  cohort.pairs('S01', 'rec20')                   # [(crops, text)], what hush.adapt.adapt() takes
  cohort.face('S01_R003_0012345')                # the whole face at 30 fps: frames, times, landmarks
  cohort.identical({name: hyp})                  # webcam list: only clips with a word-for-word sure reference; report both
  cohort.compare({name: hyp}, {name: hyp})       # WER of both, the change, bootstrap intervals (sentences; speakers too)

Splits, per speaker: test = 50 clips from recordings that no training clip comes from; rec20 = the 20 "recorded" clips;
train = up to 150 more. No text of a test clip is in rec20 or train. Tune on 'tune' speakers, report on 'test'.
"""
import sys, os, io, re, json, time, hashlib, argparse, collections, functools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, 'r6_cohort_clips.json')          # speakers S..: NASA interviews
WEBCAM = os.path.join(HERE, 'r6_cohort_webcam.json')        # speakers W..: conference talks on home webcams
DATA = os.environ.get('HUSH_COHORT', '/home/user/data/cohort')
SPLITS = ('test', 'rec20', 'train')
GROUPS = ('all', 'tune', 'test', 'background', 'webcam', 'webcam-tune', 'webcam-test')
AGENT = 'cohort-builder/1.0 (research script; python-requests)'


# ------------------------------------------------------------------ the list
TEXTS = os.path.join(DATA, 'private', 'texts.json')   # {clip name: text}. What people say is personal: it stays on the machine unless it was read and passed


def cohort(path=LIST):
    if not os.path.exists(path): return dict(speakers={}, recordings={}, complete=False)
    return _cohort(path, os.path.getmtime(path), os.path.getmtime(TEXTS) if os.path.exists(TEXTS) else 0)


@functools.lru_cache(4)
def _cohort(path, *when):
    d = json.load(open(path, encoding='utf-8')); t = json.load(open(TEXTS, encoding='utf-8')) if os.path.exists(TEXTS) else {}
    for v in d['speakers'].values():
        for c in v['clips']:
            if 'text' not in c and c['name'] in t: c['text'] = t[c['name']]
    return d


def save(path, d, public=()):
    """Write a list. Texts go to the machine's private file; only those of the clips named in `public` go into the list as well."""
    t = json.load(open(TEXTS, encoding='utf-8')) if os.path.exists(TEXTS) else {}; clips = [c for v in d['speakers'].values() for c in v['clips']]
    t.update({c['name']: c['text'] for c in clips if 'text' in c}); os.makedirs(os.path.dirname(TEXTS), exist_ok=True)
    json.dump(t, open(TEXTS + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False); os.replace(TEXTS + '.tmp', TEXTS)
    d = json.loads(json.dumps(d)); [c.pop('text', None) for v in d['speakers'].values() for c in v['clips'] if c['name'] not in public]
    for v in d['speakers'].values(): v['clips'] = [json.dumps(c, ensure_ascii=False) for c in v['clips']]
    d['recordings'] = {k: json.dumps(v, ensure_ascii=False) for k, v in d['recordings'].items()}   # one line per clip and per recording
    out = re.sub(r'"((?:[^"\\]|\\.)*)"(?=,?\n|$)', lambda m: json.loads(m.group(0)) if m.group(1).startswith('{') else m.group(0), json.dumps(d, indent=0, ensure_ascii=False))
    with open(path + '.tmp', 'w', encoding='utf-8') as f: f.write(out + '\n')
    os.replace(path + '.tmp', path)


def _list(speaker):
    """The list a speaker belongs to."""
    return cohort(WEBCAM if speaker.startswith('W') else LIST)


def speakers(group=None):
    """group: tune, test, background or all (NASA); webcam-tune, webcam-test or webcam (home webcams)."""
    g = group or 'all'; path = WEBCAM if g.startswith('webcam') else LIST; g = 'all' if g == 'webcam' else g.removeprefix('webcam-')
    return [s for s, v in sorted(cohort(path)['speakers'].items()) if g in ('all', v['group'])]


def clips(speaker, split=None):
    """[{'name', 'rec', 'start', 'end', 'text', 'split', 'box', 'T', 'mean'}]; split None: all of them."""
    return [c for c in _list(speaker)['speakers'][speaker]['clips'] if split in (None, c['split'])]


def text(name):
    return next(c['text'] for c in clips(name.split('_')[0]) if c['name'] == name)


def crop_path(name):
    return os.path.join(DATA, 'crops', name.split('_')[0], name + '.npy')


def face_path(name):
    return os.path.join(DATA, 'faces', name.split('_')[0], name + '.npz')


def ready(name):
    return os.path.exists(crop_path(name)) and os.path.exists(face_path(name))


def stale(c):
    """A repaired clip (eval/r6_cohort_repair.py: narrower search window) that was built with the old window."""
    if 'repaired' not in c: return False
    z = np.load(face_path(c['name'])); return 'box' not in z or list(z['box']) != c['box']


def load(speaker, split):
    out = []
    for c in clips(speaker, split):
        if not os.path.exists(crop_path(c['name'])):
            raise FileNotFoundError(f'{c["name"]} is not built: python eval/cohort.py build {speaker}')
        if 'text' not in c: raise KeyError(f'the text of {c["name"]} is not on this machine ({TEXTS}); see docs/research/r6_cohort.md')
        out.append((c['name'], np.load(crop_path(c['name'])), c['text']))
    return out


def identical(results):
    """Of {clip name: text read}, only the clips whose reference two recognizers heard word for word alike (all NASA clips; most webcam
    test clips). Give webcam results twice: for all test clips and for these."""
    keep = {c['name'] for s in {n.split('_')[0] for n in results} for c in clips(s) if c.get('same', True)}
    return {n: h for n, h in results.items() if n in keep}


def pairs(speaker, split):
    return [(c, t) for _, c, t in load(speaker, split)]


def norm(t):
    """Upper case, words and apostrophes only, zero to twelve spelled out."""
    num = dict(zip(map(str, range(13)), 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE'.split()))
    t = re.sub(r"[^A-Z0-9' ]+", ' ', t.upper().replace('\u2019', "'"))
    return ' '.join(num.get(w, w) for w in t.split())


def rank(name):
    """The hash order every random choice in the cohort is made by."""
    return hashlib.sha256(('hush-r6:' + name).encode()).hexdigest()


def make_splits(cl, n_test=50, n_rec=20, n_train=150, min_train=60):
    """cl: [{'name', 'rec', 'text'}] of one speaker -> {name: split}. Whole recordings go to test, in hash order, until
    they hold n_test different sentences; then clips are taken in hash order. Everything else may be trained on, except
    clips that say a test sentence. Clips not needed are left out of the result."""
    order = sorted(cl, key=lambda c: rank(c['name'])); recs = sorted({c['rec'] for c in cl}, key=rank)
    for k in range(1, len(recs)):   # every k recordings in a row, in hash order; the first group that leaves enough to train on
        for i in range(len(recs)):
            tr = {recs[(i + j) % len(recs)] for j in range(k)}
            test, seen = [], set()
            for c in order:
                if c['rec'] in tr and c['text'] not in seen and len(test) < n_test:
                    test.append(c); seen.add(c['text'])
            rest, used = [], set()
            for c in order:
                if c['rec'] not in tr and c['text'] not in seen and c['text'] not in used:
                    rest.append(c); used.add(c['text'])
            if len(test) == n_test and len(rest) >= n_rec + min_train:
                out = {c['name']: 'test' for c in test}
                out.update({c['name']: 'rec20' for c in rest[:n_rec]})
                out.update({c['name']: 'train' for c in rest[n_rec:n_rec + n_train]})
                return out
    return None


# ------------------------------------------------------------------ video
SEARCH = ('astronaut', 'SpaceX Crew', 'Expedition interview', 'in-flight event', 'space station crew', 'interview', 'crew interview', 'discusses life in space')


def short_id(nasa_id):
    """iss071m261631527_Somebody_Talks_With_... -> iss071m261631527 (unique; the rest often names the person)."""
    m = re.match(r'[A-Za-z]+\d+m\d+', nasa_id); return m[0].lower() if m else None


def video_url(nasa_id):
    return f'https://images-assets.nasa.gov/video/{nasa_id}/{nasa_id}~medium.mp4'.replace(' ', '%20')


def digest(url):
    return hashlib.sha256(url.encode()).hexdigest()[:20]


def addresses(recs):
    """{recording: address of its video}. NASA's file names often hold the person's name, so the list has only the short id, the date
    and a hash of the address. The address is looked up in NASA's own search by year and checked against the hash; answers are kept
    in DATA/addresses.json, so this happens once (about 30 small requests for everybody)."""
    import requests
    p = os.path.join(DATA, 'addresses.json'); known = json.load(open(p)) if os.path.exists(p) else {}
    info = cohort()['recordings']; open_ = {r: v['video'] for r, v in cohort(WEBCAM)['recordings'].items()}   # those addresses hold no names
    done = {r: open_[r] for r in recs if r in open_}; recs = [r for r in recs if r not in open_]; ok = lambda r: r in known and digest(known[r]) == info[r]['sha']
    years = collections.defaultdict(dict)
    for r in recs:
        if not ok(r): years[info[r]['date'][:4]][info[r]['id']] = r
    s = requests.Session(); s.headers['User-Agent'] = AGENT
    for y, need in sorted(years.items()):
        for q in SEARCH:
            for page in range(1, 7):
                if not need: break
                for k in range(4):
                    a = s.get('https://images-api.nasa.gov/search', params=dict(q=q, media_type='video', year_start=y, year_end=y, page=page, page_size=100), timeout=60)
                    if a.ok: break
                    time.sleep(2 ** k)
                items = a.json()['collection']['items'] if a.ok else []
                for i in items:
                    n = i['data'][0]['nasa_id']; r = need.get(short_id(n))
                    if r and digest(video_url(n)) == info[r]['sha']:
                        known[r] = video_url(n); del need[info[r]['id']]
                if len(items) < 100: break
        if need:
            raise SystemExit(f'not found in NASA\'s search any more: {sorted(need)}. The list needs an update; please report it.')
    if years:
        os.makedirs(DATA, exist_ok=True); json.dump(known, open(p + '.tmp', 'w'), indent=0); os.replace(p + '.tmp', p)
    return done | {r: known[r] for r in recs}


class RangeIO(io.RawIOBase):
    """Read-only seekable file over HTTPS range requests, so that only the seconds a clip needs are downloaded."""
    def __init__(self, url, block=1 << 19, keep=24):
        import requests
        self.s = requests.Session(); self.s.headers['User-Agent'] = AGENT
        self.url, self.block, self.keep, self.pos, self.bytes = url, block, keep, 0, 0
        self.cache = collections.OrderedDict()
        self.size = int(self._get(0, 0).headers['Content-Range'].split('/')[1])

    def _get(self, a, b):
        for k in range(5):
            try:
                r = self.s.get(self.url, headers={'Range': f'bytes={a}-{b}'}, timeout=60); r.raise_for_status()
                if len(r.content) == b - a + 1:
                    return r
            except Exception:
                if k == 4:
                    raise
            time.sleep(2 ** k)
        raise OSError(f'short read of {self.url}')

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            d = self._get(i * self.block, min(self.size, (i + 1) * self.block) - 1).content
            self.cache[i] = d; self.bytes += len(d)
            if len(self.cache) > self.keep:
                self.cache.popitem(last=False)
        self.cache.move_to_end(i)
        return self.cache[i]

    def read(self, n=-1):
        n = max(0, min(n if n >= 0 else self.size, self.size - self.pos)); out = []
        while n > 0:
            i, o = divmod(self.pos, self.block); d = self._block(i)[o:o + n]
            out.append(d); self.pos += len(d); n -= len(d)
        return b''.join(out)


class Video:
    """One recording. frames(a, b): BGR frames of the seconds a..b at about 30 a second, with their times. box = (x, y, w, h):
    only that part of the picture (ten seconds of whole 1280x720 frames are 800 MB)."""
    def __init__(self, url):
        import av
        self.io = RangeIO(url); self.c = av.open(self.io); self.s = self.c.streams.video[0]
        self.s.codec_context.thread_type = 'AUTO'

    def frames(self, a, b, fps=30.5, box=None):
        self.c.seek(max(0, int((a - 0.05) / self.s.time_base)), stream=self.s)
        out, ts = [], []
        for f in self.c.decode(self.s):
            t = float(f.pts * self.s.time_base)
            if t > b:
                break
            if t >= a and (not ts or t - ts[-1] >= 1 / fps - 0.002):   # 50 and 60 fps video: like a 30 fps webcam
                im = f.to_ndarray(format='bgr24'); ts.append(t)
                out.append(im if box is None else im[box[1]:box[1] + box[3], box[0]:box[0] + box[2]].copy())
        return out, ts


def track(frames, ts, box=None):
    """68 landmarks per frame (None where no face was found), as the app does it. box = (x, y, w, h): look only there. The
    tracker does not find a face that is under a tenth of the picture wide; the window stands for a camera that is closer.
    Landmarks are returned in the full picture's pixels, and crops are cut from the full picture, so nothing is resampled twice."""
    import cv2
    from hush.landmarks import FaceLandmarks68
    fl = FaceLandmarks68(video_mode=True)   # a new tracker per clip, as eval/e2e_cremad.py
    x, y, w, h = box or (0, 0, *frames[0].shape[1::-1])
    out = [fl.track(cv2.cvtColor(f[y:y + h, x:x + w], cv2.COLOR_BGR2RGB), (t - ts[0]) * 1000)[0] for f, t in zip(frames, ts)]
    fl.close()
    return [None if l is None else l + [x, y] for l in out]


def crop_frames(frames, ts, lms=None):
    """The app's own steps (hush/landmarks.py, hush/roi.py) -> (crops (T,96,96) at 25 fps, landmarks per 25 fps frame) or (None, None)."""
    import cv2
    from hush.roi import mouth_crops, resample_to_25fps
    if len(frames) < 10:
        return None, None
    lms = lms or track(frames, ts)
    sel = resample_to_25fps(ts)
    lm = [lms[i] for i in sel]
    if sum(l is None for l in lm) > 0.1 * len(lm):
        return None, None
    return mouth_crops([cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY) for i in sel], lm), lm


def save_face(path, frames, ts, lms, size=224, box=()):
    """The whole face at the camera's rate: one square per clip, 1.6 times the face, colour, size x size, as JPEG frames."""
    import cv2
    ok = np.stack([l for l in lms if l is not None]); lo, hi = ok.min(1), ok.max(1)
    side = 1.6 * float(np.median((hi - lo).max(1))); c = np.median((lo + hi) / 2, 0) - [0, 0.08 * side]   # the landmarks stop at the brows
    M = np.array([[size / side, 0, size / 2 - c[0] * size / side], [0, size / side, size / 2 - c[1] * size / side]])
    j = [cv2.imencode('.jpg', cv2.warpAffine(f, M, (size, size), flags=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
                      [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel() for f in frames]
    lm = np.stack([np.full((68, 2), np.nan) if l is None else l * size / side + M[:, 2] for l in lms]).astype(np.float32)
    np.savez(path + '.tmp.npz', jpg=np.concatenate(j), n=[len(x) for x in j], t=np.array(ts) - ts[0], landmarks=lm, face_px=side / 1.6, box=box)
    os.replace(path + '.tmp.npz', path)


def face(name):
    """-> (frames (N,224,224,3) uint8 RGB at about 30 a second, seconds from the clip's start (N,), 68 landmarks per frame
    (N,68,2) in the picture's pixels, NaN where not found). The mouth crops start at the same moment, at 25 a second."""
    import cv2
    z = np.load(face_path(name)); e = np.cumsum(z['n']); j = z['jpg']
    return np.stack([cv2.imdecode(j[b - n:b], 1)[:, :, ::-1] for b, n in zip(e, z['n'])]), z['t'], z['landmarks']


def _build_rec(job):
    """All missing clips of one recording (one process per recording)."""
    import cv2
    cv2.setNumThreads(1)
    url, todo = job; v = Video(url); n = 0
    for c in sorted(todo, key=lambda c: c['start']):
        fr, ts = v.frames(c['start'], c['end'], box=c['box']); lms = track(fr, ts); crops, _ = crop_frames(fr, ts, lms)
        p, q = crop_path(c['name']), face_path(c['name']); [os.makedirs(os.path.dirname(x), exist_ok=True) for x in (p, q)]
        if crops is None:
            print('no face:', c['name'], flush=True); continue
        save_face(q, fr, ts, lms, box=c['box'])
        np.save(p + '.tmp.npy', crops); os.replace(p + '.tmp.npy', p); n += 1
    return n, v.io.bytes


def build(names, workers=None):
    import concurrent.futures as cf, multiprocessing as mp
    who = sorted({s for n in names for s in (speakers(n) if n in GROUPS else [n])})
    todo = [c for s in who for c in clips(s) if not ready(c['name']) or stale(c)]; url = addresses(sorted({c['rec'] for c in todo})); jobs = collections.defaultdict(list)
    for c in todo:
        jobs[url[c['rec']]].append(c)
    t0 = time.time(); done = got = 0; total = sum(map(len, jobs.values()))
    print(f'{len(who)} speakers, {total} clips to build from {len(jobs)} recordings', flush=True)
    with cf.ProcessPoolExecutor(min(workers or 4, 4), mp_context=mp.get_context('spawn')) as ex:
        for f in cf.as_completed([ex.submit(_build_rec, j) for j in sorted(jobs.items(), key=lambda j: -len(j[1]))]):
            n, b = f.result(); done += n; got += b
            print(f'  {done}/{total} clips, {got / 1e9:.2f} GB read, {time.time() - t0:.0f}s', flush=True)
    return check(who)


# ------------------------------------------------------------------ the same everywhere?
def fingerprint(names=None):
    """Of the list itself: which clips, times, texts and splits."""
    if any('text' not in c for s in (names or speakers()) for c in clips(s)): return 'unknown (the texts are not on this machine)'
    d = [[c['name'], c['rec'], c['start'], c['end'], c['text'], c['split'], c['box']] for s in (names or speakers()) for c in clips(s)]
    return hashlib.sha256(json.dumps(d).encode()).hexdigest()[:12]


def check(names=None):
    """Compares every crop with the frame count and mean brightness recorded in the list. True if all is well."""
    ok = True; h = hashlib.sha256()
    for s in names or speakers():
        miss, off, n = [], [], 0
        for c in clips(s):
            if not ready(c['name']):
                miss.append(c['name']); continue
            x = np.load(crop_path(c['name'])); n += 1; h.update(x.tobytes())
            if stale(c) or len(x) != c['T'] or abs(float(x.mean()) - c['mean']) > 0.5:
                off.append(c['name'])
        ok &= not miss and not off
        print(f'{s}: {n} clips' + (f', {len(miss)} missing' if miss else '') + (f', {len(off)} differ from the list: {off[:3]}' if off else ', same as the list'))
    print(f'list {fingerprint(names)}   crops {h.hexdigest()[:12]} (the list must match between machines; crops may differ in the last bit)   {"OK" if ok else "NOT OK"}')
    return ok


# ------------------------------------------------------------------ scoring
def errors(ref, hyp):
    from hush.trainer import word_errors
    return word_errors(norm(ref), norm(hyp))


def bootstrap(groups, draws=4000, seed=0, by_speaker=False):
    """groups: per speaker an array (clips, 3) of reference words, errors A, errors B. -> 95% interval of WER B - WER A,
    each speaker weighing the same. Sentences are drawn within each speaker; by_speaker also draws the speakers."""
    rng = np.random.default_rng(seed); d = []
    per = []
    for g in groups:
        i = rng.integers(0, len(g), (draws, len(g))); s = g[i].sum(1); per.append((s[:, 2] - s[:, 1]) / s[:, 0])
    per = np.stack(per, 1)
    if by_speaker:
        per = np.take_along_axis(per, rng.integers(0, per.shape[1], per.shape), 1)
    d = per.mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def compare(a, b, refs=None, draws=4000):
    """a, b: {clip name: text read}. Same clips in both. -> dict with WER per speaker and overall (mean over speakers),
    the change B - A, and its paired bootstrap 95% intervals: 'ci' over sentences, 'ci_speakers' over speakers as well."""
    if set(a) != set(b):
        raise ValueError(f'{len(set(a) ^ set(b))} clips are in only one of the two results')
    by = collections.defaultdict(list)
    for n in sorted(a):
        r = refs[n] if refs else text(n); by[n.split('_')[0]].append((len(norm(r).split()), errors(r, a[n]), errors(r, b[n])))
    g = {s: np.array(v, float) for s, v in by.items()}; w = {s: v.sum(0) for s, v in g.items()}
    A = {s: x[1] / x[0] for s, x in w.items()}; B = {s: x[2] / x[0] for s, x in w.items()}
    return dict(speakers={s: (A[s], B[s]) for s in g}, a=float(np.mean(list(A.values()))), b=float(np.mean(list(B.values()))),
                change=float(np.mean([B[s] - A[s] for s in g])), ci=bootstrap(list(g.values()), draws),
                ci_speakers=bootstrap(list(g.values()), draws, by_speaker=True), better=sum(B[s] < A[s] for s in g), n=len(a))


def show(r, a='A', b='B'):
    f = lambda c: f'[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]'
    return (f'{a} {r["a"]:.1%} -> {b} {r["b"]:.1%}: {100 * r["change"]:+.1f} points, 95% {f(r["ci"])} over sentences, '
            f'{f(r["ci_speakers"])} over speakers too; better for {r["better"]} of {len(r["speakers"])} ({r["n"]} clips)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['build', 'list', 'check']); ap.add_argument('who', nargs='*'); ap.add_argument('--workers', type=int)
    a = ap.parse_args()
    if a.step == 'build':
        sys.exit(not build(a.who or ['all'], a.workers))
    if a.step == 'check':
        sys.exit(not check(sorted({s for n in a.who for s in (speakers(n) if n in GROUPS else [n])}) or None))
    for g, path in (('all', LIST), ('webcam', WEBCAM)):
        for s in speakers(g):
            v = _list(s)['speakers'][s]; n = {k: len(clips(s, k)) for k in SPLITS}; rs = {k: {c['rec'] for c in clips(s, k)} for k in SPLITS}
            dates = sorted(_list(s)['recordings'][r]['date'] for r in set().union(*rs.values()))
            print(f'{s} {v["group"]:10} {v.get("sex", " ")}  ' + '  '.join(f'{k} {n[k]:3} clips from {len(rs[k])}' for k in SPLITS)
                  + f'  | {sum(c["end"] - c["start"] for c in clips(s)) / 60:.0f} min, {dates[0]} to {dates[-1]}')
        if speakers(g): print('list' if g == 'all' else 'webcam list', fingerprint(speakers(g)), '' if cohort(path)['complete'] else '(a first part: more speakers are being added; the people listed stay)')

if __name__ == '__main__':
    main()
