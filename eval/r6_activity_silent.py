"""Does the detector work on silent mouthing, and does joining takes (--join-pauses) help at real pauses?

  uv run python eval/r6_activity_silent.py record                   # your own recording, about 8 minutes, never more than 10
  ... read                                                          # read it again
  ... record --clean                                                # delete it

`record` shows 34 short sentences to mouth silently, 28 of them with a //: stop there for a moment. Both detectors run on the same video, through
the app's own code; then the takes are read with joining off and on, and one block of numbers is printed to paste. Kept, only on this
computer (~/.cache/hush-silent-session): the takes' 96x96 grey mouth crops and their times. No video, no sound, nothing is sent, ~/.hush is only
read (your adapter and vocabulary, as the app uses them), and nothing trains on it.
In 18 sentences the stop is inside a sentence, in 10 it is between two whole sentences, where joining can only do harm.

JOINING, criteria fixed on 2026-12-23 before any such recording was seen, for hush/joining.py as it is, today's rule detector:
  NO CONCLUSION  if fewer than 10 of the sentences with a stop inside were cut into two takes
  PASS           if, over all sentences, fewer words are wrong with joining on, the 95% interval (over sentences) is wholly below 0,
                 and the sentences without a stop inside have at most 2 more words wrong
  NOT SHOWN      otherwise
The detectors' counts from this recording are information; they are judged on SoniSpeech, below.

=== SoniSpeech: to be run where those recordings are; prints counts, saves nothing else.

  uv run python eval/r6_activity_silent.py zip                      # ~/Downloads/SoniSpeech_05_of_09.zip, or give a path
  ... zip PATH --sessions silent_eval_013,voiced_eval_016           # chosen sessions
  ... zip --clean                                                   # delete the counts it saved

The best test: SoniSpeech's whole session videos, with the rests between sentences. Default: up to four silent and two spoken
sessions. One video at a time is unpacked to a temporary folder, which is deleted at the end, after Ctrl-C and after an error (what
a power cut leaves is deleted at the next start). Only counts are kept (~/.cache/hush-sonispeech/activity), so a stopped run goes
on with the next session. Nothing is sent; no picture, crop, landmark or word is stored; ~/.hush is never touched.

PASS, fixed on 2026-12-23 before any silent recording was seen, for the frozen weights only (version 2, afadcf4c5ca9e3e7; version 1 was
replaced before anybody ran this), over all silent sessions read:
  1. false starts: no more than today's rule
  2. missed sentences: at most today's rule plus 2 in 100
Both or it fails. Everything else in the table (own take, late, early, wait) is information, not a criterion. The frozen
model is judged once: if it fails, a changed model needs other silent recordings.

If only mouth crops (96x96 grey, 25 a second) of the spoken spans are left, `run` tells whether a take starts at all; there
is no rest in them, so nothing about false starts.

MediaPipe usually finds a face in a mouth crop once the crop sits in a wide plain border, so the shipped detector can run
on landmarks from the crops. They are worse than from the whole face: the same is done with CREMA-D crops to see how much
(`check`). Each clip is played after 1.5 s of its own first frame held still, so that the network starts from rest.

  python eval/r6_activity_silent.py check                 # CREMA-D: whole-face landmarks against landmarks from crops
  python eval/r6_activity_silent.py run FILES...          # .npy (T,96,96), or .npz with v0, v1, .. or `crops`; prints totals only
"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('GLOG_minloglevel', '3')
import numpy as np, cv2
from hush.activity import make_activity
from hush.segmenter import MouthActivity


def landmarks(crops):
    from hush.landmarks import FaceLandmarks68
    fl = FaceLandmarks68(); out = []
    for i, c in enumerate(crops):
        x = cv2.copyMakeBorder(np.asarray(c, np.uint8), 144, 48, 96, 96, cv2.BORDER_CONSTANT, value=110)
        lm, _ = fl.track(cv2.cvtColor(cv2.resize(x, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB), i * 40); out.append(lm)
    fl.close(); return out


def noticed(lms, make, hold=38):
    """-> (a take started, seconds until it did, share of the clip after that during which it went on)"""
    first = next((l for l in lms if l is not None), None)
    if first is None: return None
    a = make(); start = None; stop = None
    for i, l in enumerate([first] * hold + list(lms)):
        ev = a.update(l, i / 25)
        if ev == 'start' and start is None: start = i
        if ev in ('stop', 'discard') and start is not None and stop is None: stop = i
    n = hold + len(lms)
    return start is not None, max(0, (start or n) - hold) / 25, 1.0 if start is None or stop is None else (stop - start) / (n - start)


def session(video, U):
    """A whole session video and its sentences [(start, end)] -> one line per detector."""
    from hush.landmarks import FaceLandmarks68
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; fl = FaceLandmarks68(); L, n = [], 0
    while True:
        ok, x = cap.read()
        if not ok: break
        if x.shape[0] > 720: x = cv2.resize(x, (round(x.shape[1] * 720 / x.shape[0]), 720), interpolation=cv2.INTER_AREA)
        L.append(fl.track(cv2.cvtColor(x, cv2.COLOR_BGR2RGB), len(L) / fps * 1000)[0])
    fl.close(); out = {}; dur = len(L) / fps; rest = dur - sum(b - a for a, b in U); gaps = [b[0] - a[1] for a, b in zip(U, U[1:])]
    print(f'   {len(U)} sentences in {dur:.0f} s, rest between them: median {np.median(gaps) if gaps else 0:.1f} s; no face in {100 * np.mean([l is None for l in L]):.0f}% of frames')
    for name, make in (('rule', MouthActivity), ('learned', make_activity)):
        a = make(); on = None; T = []
        for i, l in enumerate(L):
            ev = a.update(l, i / fps)
            if ev == 'start' and on is None: on = max(max(0, i - getattr(a, 'PRE_ROLL', 18) + 1) / fps, T[-1][1] if T else 0)   # as hush/app.py
            elif ev in ('stop', 'discard') and on is not None:
                e = min(i / fps, a.t_last_active + 0.3)
                if ev == 'stop' and e - on >= 0.6: T.append((on, e, i / fps))
                on = None
        if on is not None: T.append((on, dur, dur))
        has = lambda t, u: min(t[1], u[1]) - max(t[0], u[0]) > 0.5 * (u[1] - u[0])
        hit = [[j for j, t in enumerate(T) if has(t, u)] for u in U]; held = [[k for k, u in enumerate(U) if has(t, u)] for t in T]
        o = dict(sentences=len(U), own=sum(len(h) == 1 and len(held[h[0]]) == 1 for h in hit), missed=sum(not h for h in hit), takes=len(T), rest=rest,
                 false=sum(all(min(t[1], u[1]) - max(t[0], u[0]) < 0.2 for u in U) for t in T), late=sum(bool(h) and T[h[0]][0] > u[0] for h, u in zip(hit, U)),
                 cut=sum(bool(h) and T[h[-1]][1] < u[1] - 0.3 for h, u in zip(hit, U)), wait=[T[h[-1]][2] - u[1] for h, u in zip(hit, U) if h])
        out[name] = o; show(name, o)
    return out


def show(name, o):
    print(f"      {name:8s} own take {o['own']}/{o['sentences']}  missed {o['missed']}  takes {o['takes']}  false starts {o['false']} ({60 * o['false'] / max(1, o['rest']):.2f} per minute of rest)  "
          f"starts late {o['late']}  ends early {o['cut']}  wait {np.median(o['wait']) if o['wait'] else 9:.2f} s", flush=True)


KEEP = os.path.expanduser('~/.cache/hush-sonispeech/activity')
FROZEN = 'afadcf4c5ca9e3e7'        # sha256 of hush/activity_weights.npz, first 16 digits
PREFIX = 'hush-activity-'


def verdict(total):
    """The two criteria above, on the counts of all silent sessions."""
    r, l = total['silent', 'rule'], total['silent', 'learned']; miss = lambda o: 100 * o['missed'] / max(1, o['sentences'])
    return [('false starts no more than today', l['false'] <= r['false'], f"{l['false']} against {r['false']}"),
            ('missed at most today + 2 in 100', miss(l) <= miss(r) + 2 + 1e-9, f"{miss(l):.1f} against {miss(r):.1f} in 100")]


def zipped(path, names):
    import hashlib, json, re, shutil, signal, tempfile, time, zipfile
    from hush.activity import WEIGHTS
    if not os.path.exists(path): sys.exit(f'Not found: {path}. Give the path of a SoniSpeech zip after "zip".')
    sha = hashlib.sha256(open(WEIGHTS, 'rb').read()).hexdigest()[:16]
    if sha != FROZEN: sys.exit(f'hush/activity_weights.npz is not the frozen model ({sha}, not {FROZEN}): this test is for that one only.')
    def stop(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)      # so the temporary folder goes then too
    for d in glob.glob(os.path.join(tempfile.gettempdir(), PREFIX + '*')): shutil.rmtree(d, ignore_errors=True)
    P = re.compile(r'(?:^|/)SoniSpeech_(voiced|silent)_(train|eval)/session_(\d+)/(video\.mp4|transcript\.json)$'); S, total = {}, {}; os.makedirs(KEEP, exist_ok=True)
    with zipfile.ZipFile(path) as f:
        for i in f.infolist():
            m = None if '__MACOSX' in i.filename else P.search(i.filename)
            if m: S.setdefault(f'{m[1]}_{m[2]}_{m[3]}', {})[m[4]] = i
        S = {k: v for k, v in sorted(S.items()) if len(v) == 2}
        if [n for n in names if n not in S]: sys.exit(f'Not in this zip: {", ".join(n for n in names if n not in S)}. It has: {", ".join(S)}')
        names = names or [k for m, n in (('silent', 4), ('voiced', 2)) for k in [k for k in S if k.startswith(m)][:n]]
        if not names: sys.exit('No SoniSpeech session in this zip.')
        need, free = max(S[k]['video.mp4'].file_size for k in names), shutil.disk_usage(tempfile.gettempdir()).free
        if free < need + 1e9: sys.exit(f'Not enough free disk: the largest video needs {need / 1e9:.1f} GB plus 1 GB to spare, {free / 1e9:.1f} GB are free.')
        print(f'{len(names)} sessions: {", ".join(names)}\nCtrl-C is safe: run the same command again to go on.', flush=True)
        for k in names:
            keep = f'{KEEP}/{k}_{sha}.json'
            if os.path.exists(keep): R = json.load(open(keep)); print(f'{k}: done before')
            else:
                U = sorted((float(v['start']), float(v['end'])) for v in json.loads(f.read(S[k]['transcript.json'])).values()); print(k, flush=True); t = time.time()
                with tempfile.TemporaryDirectory(prefix=PREFIX) as tmp:
                    with f.open(S[k]['video.mp4']) as a, open(f'{tmp}/v.mp4', 'wb') as b: shutil.copyfileobj(a, b, 1 << 22)
                    R = session(f'{tmp}/v.mp4', U)
                print(f'   took {time.time() - t:.0f} s', flush=True); json.dump(R, open(keep + '.tmp', 'w')); os.replace(keep + '.tmp', keep)
            for n, o in R.items():
                t = total.setdefault((k.split('_')[0], n), {})
                for q, v in o.items(): t[q] = t.get(q, [] if q == 'wait' else 0) + v
    print(f'\n----- copy from here -----\nr6_activity_silent, weights {sha}, {len(names)} sessions: {", ".join(names)}')
    for (m, n), o in sorted(total.items()): show(f'{m[:6]} {n}', o)
    if ('silent', 'rule') in total:
        V = verdict(total)
        for what, ok, n in V: print(f'      {"ok  " if ok else "FAIL"} {what}: {n}')
        print('      ' + ('PASS' if all(ok for _, ok, _ in V) else 'FAIL') + ' (silent sessions, criteria fixed on 2026-12-23)')
    print('----- to here -----')


# ---------------------------------------------------------------- your own recording
OWN = os.path.expanduser('~/.cache/hush-silent-session')
QUIET_S, REST_S, LIMIT_S = 30.0, 2.5, 600.0
CUT_MIN, HARM_MAX = 10, 2
INSIDE = """I left my keys // on the kitchen table
Can you tell me // where the station is
She wants to buy // a small red car
We should leave early // because the roads are busy
My brother works // in a hospital near the river
I would like to change // my appointment to Friday
The book you gave me // was really good
Please send me the file // before the end of the day
He forgot to water // the plants in the garden
They moved to a house // with a big garden
I think the meeting // will be over soon
If it rains tomorrow // we can stay at home
The woman next door // has a very friendly dog
I need to finish this letter // before I go to bed
Do you know how long // the trip will take
We had dinner with friends // at the new place in town
The teacher asked us // to read the first chapter
I will call you back // when I get to the office""".split('\n')
BETWEEN = """The shop is closed // I will go tomorrow
Thank you for your help // It was very kind
The coffee is cold // Please make some more
I am very tired // Good night everyone
The train is late // We have to wait
That is a good idea // Let us try it
My phone is broken // I need a new one
Dinner is ready // Come and sit down
It is getting dark // Turn on the light
I found your jacket // It was in the car""".split('\n')
PLAIN = """The weather was nice all weekend
Could you open the window please
My sister is learning to drive
I have never been to that museum
We need more milk and some bread
He told me a funny story""".split('\n')


def prompts():
    import random
    P = [(k, t) for k, T in (('inside', INSIDE), ('between', BETWEEN), ('plain', PLAIN)) for t in T]; random.Random(6).shuffle(P); return P


def bare(text):
    import re
    return ' '.join(re.sub(r"[^A-Z' ]", ' ', text.upper()).split())


def light_app(**a):
    """hush.app.Hush without camera, models or window: its own step(), stop(), _crops(), _process() and Typist."""
    import queue, threading, types
    from hush import app
    h = app.Hush.__new__(app.Hush); h.a = types.SimpleNamespace(video='', min_confidence=-99, no_preview=True, learn=False, tta=False, keep_history=False, reread=False, **a)
    h.lock = threading.Lock(); h.jobs = queue.Queue(); h.vocab_dirty = h.key_down = h.recording = False; h.forms = None
    h.train = h.rescorer = h.ollama = h.pending = h.last = h.take = h.streamer = h.held = h.stop_at = None
    h.history = []; h.preroll = []; h.buf = []; h.stages = []; h.dark_frames = 0; h.status = ''; h.say = lambda *x: None; return h


class Seen:
    """The face tracker, asked once a frame for both detectors."""
    def __init__(self): self.now = None
    def track(self, rgb, ms): return self.now, None


def window(frame, lm, title, text, note):
    """The default screen: camera picture, what to do, the sentence. -> the key pressed, or -1."""
    from hush.trainer import wrap
    x = cv2.flip(frame, 1); h, w = x.shape[:2]; x[h - 230:] = (x[h - 230:] * 0.25).astype(x.dtype); y = h - 195
    cv2.putText(x, title, (14, y), 0, 0.75, (0, 165, 255), 2)
    for line in wrap(text, w - 28, 1.0, 2)[:3]: y += 42; cv2.putText(x, line, (14, y), 0, 1.0, (255, 255, 255), 2)
    cv2.putText(x, note + ('' if lm is not None else '   NO FACE SEEN'), (14, h - 14), 0, 0.55, (180, 220, 255), 1)
    cv2.imshow('Hush silent test (q to stop)', x); return cv2.waitKey(1)


def record(cam, screen=window, P=None):
    """Show the sentences, let both detectors find takes, keep each take's mouth crops. -> whether anything was recorded"""
    import json, threading
    from hush.landmarks import FaceLandmarks68
    P = P or prompts(); fl = FaceLandmarks68(video_mode=True); seen = Seen(); apps = {}; T = []; E = []; os.makedirs(OWN, exist_ok=True)
    for n, act in (('rule', MouthActivity()), ('learned', make_activity())): h = apps[n] = light_app(); h.act = act; h.lm = seen

    def keep(n, h):
        while True:
            fr = h.jobs.get()
            if fr is None: return
            try: c = h._crops(fr)[0]
            except Exception as e: print('   one take could not be cropped:', e); c = None
            f = f'{n}_{sum(x["by"] == n for x in T):03d}.npy'
            if c is not None: np.save(f'{OWN}/{f}', c)
            T.append(dict(by=n, t0=fr[0][0], t1=fr[-1][0], file=f if c is not None else None))
    W = [threading.Thread(target=keep, args=x, daemon=True) for x in apps.items()]; [w.start() for w in W]
    seq = 0; begun = None; phase = 'ready'; i = 0; ts = []; since = 0.0
    while True:
        try: seq, t, frame = cam.read(seq)
        except KeyboardInterrupt: break      # as q: what was recorded is kept
        if frame is None:
            if getattr(cam, 'done', False): break
            continue
        if begun is not None:
            seen.now = fl.track(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t * 1000)[0]; ts.append(t)
            for h in apps.values(): h.step(t, frame)
        title, text = dict(ready=('Press SPACE to begin', 'About 8 minutes. No sound at all, only move your lips.'),
                           quiet=(f'First {QUIET_S:.0f} seconds without words', 'Sit as usual: look around, swallow, smile. Do not mouth words.'),
                           show=('Mouth it silently' + (', stop for a moment at //' if '//' in P[min(i, len(P) - 1)][1] else ''), P[min(i, len(P) - 1)][1]),
                           rest=('Rest', '')).get(phase)
        k = screen(frame, seen.now if begun is not None else True, title, text, f'{min(i + (phase == "show"), len(P))} of {len(P)}   SPACE = done   r = again   q = stop here'); k = -1 if k is None or k < 0 else k & 0xFF
        if k == ord('q'): break
        if phase == 'ready':
            if k == ord(' '): phase, since, begun = 'quiet', t, t
        elif phase == 'quiet':
            if t - since >= QUIET_S: phase, since = 'show', t
        elif phase == 'show':
            if k == ord(' ') and t - since > 0.5: E.append(dict(i=i, a=since, b=t, ok=True)); i += 1; phase, since = 'rest', t
            elif k == ord('r'): E.append(dict(i=i, a=since, b=t, ok=False)); since = t
        elif k == ord('r') and E: E[-1]['ok'] = False; i = E[-1]['i']; phase, since = 'show', t
        elif t - since >= REST_S:
            if i >= len(P) or t - begun > LIMIT_S - 15: break
            phase, since = 'show', t
    end = ts[-1] if ts else 0.0
    for h in apps.values():
        if h.recording: h.stop()
        h.jobs.put(None)
    [w.join() for w in W]; fl.close(); getattr(cam, 'close', lambda: None)()
    if not any(e['ok'] for e in E): return False
    json.dump(dict(prompts=P, events=E, takes=T, begun=begun, end=end, fps=float(1 / np.median(np.diff(ts))) if len(ts) > 2 else 0.0), open(f'{OWN}/session.json', 'w')); return True


def assign(S, by):
    """-> ({sentence: its takes in order}, takes in which nothing was to be mouthed)"""
    out, false = {e['i']: [] for e in S['events'] if e['ok']}, 0
    for t in sorted((t for t in S['takes'] if t['by'] == by), key=lambda t: t['t0']):
        ov, e = max(((min(t['t1'], e['b']) - max(t['t0'], e['a']), n) for n, e in enumerate(S['events'])), default=(0, 0))
        if ov < 0.2: false += 1
        elif S['events'][e]['ok']: out[S['events'][e]['i']].append(t)
    return out, false


def type_all(rec, takes, join):
    """The app's own _process on one sentence's takes, with a text field it can read. -> what was typed, seconds"""
    import contextlib, io, time, types
    from hush import app, cursor

    class Field:
        text = ''
        def type(self, x): self.text += x
        def press(self, k): self.text = self.text[:-1]
        def release(self, k): pass
    h = light_app(join_pauses=join); h.rec = rec; t = h.typist = app.Typist.__new__(app.Typist); t.copy_only = False; t.last_len = 0; t.kb = Field(); t.Key = types.SimpleNamespace(backspace=8)
    old = cursor.text_before_cursor, app.quality.read_spans; cursor.text_before_cursor = lambda *a: t.kb.text; u = time.time()
    try:
        for x in takes:
            c = np.load(f'{OWN}/{x["file"]}'); h._crops = lambda fr: (c, None); app.quality.read_spans = lambda l: [(0, len(c))]
            with contextlib.redirect_stdout(io.StringIO()): h._process([(x['t0'], None), (x['t1'], None)])
    finally: cursor.text_before_cursor, app.quality.read_spans = old
    return h.history, time.time() - u


def judge_joining(R):
    """R: per sentence dict(kind, cut, words, off, on: words wrong). -> (verdict, change in points, low, high)"""
    a, b, w = (np.array([r[k] for r in R], float) for k in ('off', 'on', 'words')); i = np.random.default_rng(0).integers(0, len(R), (10000, len(R)))
    q = 100 * (b - a)[i].sum(1) / w[i].sum(1); d, lo, hi = 100 * (b - a).sum() / w.sum(), *np.percentile(q, [2.5, 97.5]); harm = sum(r['on'] - r['off'] for r in R if r['kind'] != 'inside')
    v = 'NO CONCLUSION' if sum(r['cut'] for r in R if r['kind'] == 'inside') < CUT_MIN else 'PASS' if d < 0 and hi < 0 and harm <= HARM_MAX else 'NOT SHOWN'; return v, d, lo, hi


def read_own(rec):
    import hashlib, json
    from eval.bound_lib import sentence_errors
    from hush import joining
    from hush.activity import WEIGHTS
    S = json.load(open(f'{OWN}/session.json')); P = S['prompts']; out = []; total = {}; rest = S['end'] - S['begun'] - sum(e['b'] - e['a'] for e in S['events'])
    print('Reading what you mouthed. This takes a few minutes and does not need you.', flush=True)
    for by in ('rule', 'learned'):
        A, false = assign(S, by); R = []; sec = {False: 0.0, True: 0.0}; joins = {}
        for n, (i, T) in enumerate(sorted(A.items())):
            kind, text = P[i]; ref = bare(text); T = [t for t in T if t['file']]; e = {}; H = {}
            for j in (False, True):
                if j and len(T) < 2: e[j], H[j] = e[False], H[False]; continue
                H[j], s = type_all(rec, T, j); sec[j] += s if len(T) > 1 else 0; e[j] = sum(sentence_errors([ref], [bare(x) for x in H[j]]))
            joins[kind] = joins.get(kind, 0) + len(H[False]) - len(H[True]); R.append(dict(kind=kind, cut=len(T) > 1, words=len(ref.split()), off=e[False], on=e[True]))
            if n % 5 == 4: print(f'   {by}: {n + 1} of {len(A)}', flush=True)
        o = total['silent', by] = dict(sentences=len(A), missed=sum(not t for t in A.values()), false=false)
        out.append(f"{by}: takes for {len(A) - o['missed']}/{len(A)} sentences; {false} takes without words ({60 * false / max(1, rest):.1f} a minute, {rest:.0f} s); cut at the stop: "
                   + ', '.join(f"{k} {sum(r['cut'] for r in R if r['kind'] == k)}/{sum(r['kind'] == k for r in R)}" for k in ('inside', 'between', 'plain')))
        for k in ('inside', 'between', 'plain'):
            q = [r for r in R if r['kind'] == k]
            if q: out.append(f"   {k:8s} words wrong, joining off {sum(r['off'] for r in q)}, on {sum(r['on'] for r in q)}, of {sum(r['words'] for r in q)}; joined {joins[k]}")
        v, d, lo, hi = judge_joining(R); out.append(f"   joining changes {d:+.1f} points (95% interval {lo:+.1f} to {hi:+.1f}); {(sec[True] - sec[False]) / max(1, sum(r['cut'] for r in R)):.1f} s more per cut sentence")
        if by == 'rule': say = f'   JOINING: {v} (rule detector, criteria fixed on 2026-12-23)'
    out.append(say); V = verdict(total)
    out += [f"   information, detectors: {what}: {'yes' if ok else 'no'}, {n}" for what, ok, n in V]
    sha = hashlib.sha256(open(WEIGHTS, 'rb').read()).hexdigest()[:16]; block = f"r6 silent session: {len(S['events'])} recorded, {sum(e['ok'] for e in S['events'])} used of {len(P)}, {(S['end'] - S['begun']) / 60:.1f} min, {S['fps']:.0f} frames a second; " \
        f"detector {sha}; language model weight {rec.cfg['lm_weight']}, joining {joining.UNFINISHED}/{joining.GAIN}; adapter {'yes' if rec.adapter_loaded else 'no'}\n" + '\n'.join(out)
    print(f'\n----- copy from here -----\n{block}\n----- to here -----', flush=True); return block


def load_recognizer():
    """The lip models as the app sets them up, with your adapter and vocabulary if you have them."""
    from hush.study import HOME, build
    a = os.path.join(HOME, 'adapter.pt'); rec = build(a if os.path.exists(a) else None); rec.depth, rec.small_conformers = 8.0, True; rec.warm_up(); return rec


def own_session(cam=None, screen=window, P=None, rec=None):
    import shutil
    from hush.activity import WEIGHTS
    import hashlib
    if hashlib.sha256(open(WEIGHTS, 'rb').read()).hexdigest()[:16] != FROZEN: sys.exit('hush/activity_weights.npz is not the frozen model: this test is for that one only.')
    if os.path.exists(f'{OWN}/session.json'): sys.exit('There is a recording already. Read it again: read   Delete it: record --clean')
    shutil.rmtree(OWN, ignore_errors=True)     # what a stopped recording left
    print('This takes about 8 minutes, never more than 10, and then reads for a few minutes on its own.\nYou mouth 34 short sentences without any sound; at a // stop for a moment, then go on. SPACE after each one.\n'
          f'Kept only on this computer: small grey pictures of your mouth, in {OWN}. No video, no sound, nothing is sent.\nDelete them any time: record --clean\n', flush=True)
    rec = rec or load_recognizer()           # before the recording: a missing model file must not cost you 8 minutes
    if cam is None:
        from hush.capture import Camera
        cam = Camera(0, 1280, 720)
    if not record(cam, screen, P): shutil.rmtree(OWN, ignore_errors=True); sys.exit('Nothing was recorded; nothing is kept.')
    if screen is window: cv2.destroyAllWindows()
    return read_own(rec)


def clips(files):
    for f in files:
        z = np.load(f, allow_pickle=False)
        if isinstance(z, np.ndarray): yield z
        else:
            for k in z.files:
                if z[k].ndim == 3 and z[k].shape[1:] == (96, 96): yield z[k]


def tell(name, R):
    R = [r for r in R if r is not None]; s = [r for r in R if r[0]]
    print(f'   {name:46s} {len(s)}/{len(R)} clips start a take ({100 * len(s) / max(1, len(R)):.0f}%), median {np.median([r[1] for r in s]) if s else 9:.2f} s into the clip; '
          f'{100 * np.mean([r[2] < 1 for r in s]) if s else 0:.0f}% of those stop before the clip ends', flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    if sys.argv[1] == 'zip':
        import argparse, shutil
        ap = argparse.ArgumentParser(); ap.add_argument('path', nargs='?', default='~/Downloads/SoniSpeech_05_of_09.zip'); ap.add_argument('--sessions', default=''); ap.add_argument('--clean', action='store_true'); q = ap.parse_args(sys.argv[2:])
        if q.clean: shutil.rmtree(KEEP, ignore_errors=True); sys.exit('Deleted the saved counts.')
        try: zipped(os.path.expanduser(q.path), [n for n in q.sessions.split(',') if n])
        except KeyboardInterrupt: sys.exit('\nStopped; the temporary folder is deleted. Run the same command again to go on.')
        sys.exit()
    if sys.argv[1] in ('record', 'read'):
        import shutil
        if '--clean' in sys.argv: shutil.rmtree(OWN, ignore_errors=True); sys.exit('Deleted your recording.')
        if sys.argv[1] == 'record': own_session(); sys.exit()
        if not os.path.exists(f'{OWN}/session.json'): sys.exit('No recording yet: record')
        read_own(load_recognizer()); sys.exit()
    kinds = (('learned', make_activity), ('rule', MouthActivity))
    if sys.argv[1] == 'check':
        from eval import r6_activity_lib as A
        W, C, seen = [], [], []
        for k in [k for k in A.keys('cremad', 'val') if 'NEU' in k][::int(sys.argv[2]) if len(sys.argv) > 2 else 3]:
            z = A.load('cremad', k); r = z['runs']; a, b = r[0][0], r[-1][1]; i = (np.arange(int(a * 25), int(b * 25)) / 25 * z['fps']).round().astype(int).clip(0, len(z['lm']) - 1)
            W.append([None if np.isnan(l[0, 0]) else l.astype(float) for l in z['lm'][i]]); C.append(landmarks(np.asarray(z['crops'][int(a * 25):int(b * 25)]))); seen.append(np.mean([l is not None for l in C[-1]]))
        print(f'CREMA-D validation speakers, sentences only ({len(W)}); face found in {100 * np.mean(seen):.0f}% of the crops')
        for n, m in kinds: tell(f'{n}, landmarks of the whole face', [noticed(x, m) for x in W]); tell(f'{n}, landmarks from the crops', [noticed(x, m) for x in C])
    else:
        L = [landmarks(c) for c in clips(sum((sorted(glob.glob(a)) for a in sys.argv[2:]), []))]
        print(f'{len(L)} clips; face found in {100 * np.mean([l is not None for x in L for l in x]):.0f}% of the crops, in none of {sum(all(l is None for l in x) for x in L)} clips')
        for n, m in kinds: tell(n, [noticed(x, m) for x in L])
