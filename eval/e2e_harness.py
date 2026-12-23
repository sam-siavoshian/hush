"""Drive the real Hush app (hush/app.py) headlessly, end to end: camera -> landmarks -> takes -> worker -> typing.

What is real: the Hush class and its run() loop, step(), start()/release()/stop(), the worker, _crops (MediaPipe
landmarks, mouth crops, the face/fps checks), _recognize, autolearn, alternatives and teach, training/study sessions,
hush.capture.VideoFileCamera reading a real video file (optionally at real-time pace).

What is replaced, and only at the edges:
  * pynput: a fake keyboard module. The talk-key handlers the app registers with its Listener are called at chosen
    camera times (the same closures the real key listener calls), and its Controller records keystrokes into a
    Screen instead of typing anything.
  * the preview window: cv2.imshow draws nowhere; cv2.waitKey returns the window keys scheduled for that moment
    (1-3, t, Enter, Esc, ...), so run()'s own key dispatch is exercised.
  * input(): answers for the `t` (teach) question come from a list.
  * hush.app.Camera: a ScriptedCamera around VideoFileCamera that can drop frames (low frame rate) or black out a
    stretch (face lost), and that fires the scheduled key events.
  * optionally the Recognizer (tests use a fake one so they run in seconds; eval/e2e_run.py uses the real models).

Privacy: isolate_home() points HOME (and every ~/.hush path the hush modules already computed) at a temporary
directory, and an audit hook records any attempt to open or list anything under the real ~/.hush.
No network: Hugging Face is put in offline mode and reads only its existing cache.
"""
import os, sys, time, json, enum, types, queue, threading, builtins, contextlib, pwd, glob, faulthandler
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import cv2

REAL_HOME = pwd.getpwuid(os.getuid()).pw_dir
REAL_HUSH = os.path.join(REAL_HOME, '.hush')
CREMAD = '/home/user/data/cremad'
ALIGN = '/home/user/data/bound/align.json'
SENT = {'IEO': "IT'S ELEVEN O'CLOCK", 'TIE': 'THAT IS EXACTLY WHAT HAPPENED', 'IOM': "I'M ON MY WAY TO THE MEETING",
        'IWW': 'I WONDER WHAT THIS IS ABOUT', 'TAI': 'THE AIRPLANE IS ALMOST FULL', 'MTI': 'MAYBE TOMORROW IT WILL BE COLD',
        'IWL': 'I WOULD LIKE A NEW ALARM CLOCK', 'ITH': "I THINK I HAVE A DOCTOR'S APPOINTMENT", 'DFA': "DON'T FORGET A JACKET",
        'ITS': "I THINK I'VE SEEN THIS BEFORE", 'TSI': 'THE SURFACE IS SLICK', 'WSI': "WE'LL STOP IN A COUPLE OF MINUTES"}


# ---------------------------------------------------------------------------------------------------- privacy
_GUARD = dict(on=False, hits=[], installed=False)
_WATCHED = {'open', 'os.listdir', 'os.scandir', 'os.mkdir', 'os.remove', 'os.rename', 'os.replace', 'os.rmdir',
            'shutil.rmtree', 'glob.glob', 'os.chmod', 'os.utime', 'os.truncate', 'shutil.copyfile', 'shutil.move'}


def _audit(event, args):
    if not _GUARD['on'] or event not in _WATCHED:
        return
    for a in args[:2]:
        if isinstance(a, (str, bytes, os.PathLike)):
            try:
                p = os.path.abspath(os.fsdecode(a))
            except Exception:
                continue
            if p == REAL_HUSH or p.startswith(REAL_HUSH + os.sep):
                _GUARD['hits'].append((event, p))


def privacy_violations():
    return list(_GUARD['hits'])


def _swap(v, old, new):
    if isinstance(v, str) and (v == old or v.startswith(old + os.sep)):
        return new + v[len(old):], True
    return v, False


def _rewrite_function(fn, old, new, undo):
    d = getattr(fn, '__defaults__', None)
    if d:
        nd = tuple(_swap(x, old, new)[0] for x in d)
        if nd != d:
            undo.append(lambda fn=fn, d=d: setattr(fn, '__defaults__', d)); fn.__defaults__ = nd
    kd = getattr(fn, '__kwdefaults__', None)
    if kd:
        nk = {k: _swap(x, old, new)[0] for k, x in kd.items()}
        if nk != kd:
            undo.append(lambda fn=fn, kd=kd: setattr(fn, '__kwdefaults__', kd)); fn.__kwdefaults__ = nk


def _rewrite_module(mod, old, new, undo):
    for k, v in list(vars(mod).items()):
        nv, changed = _swap(v, old, new)
        if changed:
            undo.append(lambda mod=mod, k=k, v=v: setattr(mod, k, v)); setattr(mod, k, nv)
        elif isinstance(v, types.FunctionType) and v.__module__ == mod.__name__:
            _rewrite_function(v, old, new, undo)
        elif isinstance(v, type) and v.__module__ == mod.__name__:
            for kk, vv in list(vars(v).items()):
                f = vv.__func__ if isinstance(vv, (staticmethod, classmethod)) else vv
                if isinstance(f, types.FunctionType):
                    _rewrite_function(f, old, new, undo)
                nv2, ch2 = _swap(vv, old, new)
                if ch2:
                    undo.append(lambda c=v, kk=kk, vv=vv: setattr(c, kk, vv)); setattr(v, kk, nv2)


def isolate_home(home):
    """Point HOME and every ~/.hush path already computed by imported hush modules at `home`. Returns undo()."""
    undo = []
    old_env = {k: os.environ.get(k) for k in ('HOME', 'HF_HOME', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    os.environ['HOME'] = home
    if not old_env['HF_HOME']:  # the model cache stays where it is (read only); nothing is downloaded
        os.environ['HF_HOME'] = os.path.join(REAL_HOME, '.cache', 'huggingface')
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    new = os.path.join(home, '.hush')
    for name, mod in list(sys.modules.items()):
        if mod is not None and (name == 'hush' or name.startswith('hush.')):
            _rewrite_module(mod, REAL_HUSH, new, undo)
    if not _GUARD['installed']:
        sys.addaudithook(_audit); _GUARD['installed'] = True
    _GUARD['on'] = True

    def restore():
        _GUARD['on'] = False
        for u in reversed(undo):
            u()
        # modules first imported during the run computed their paths from the temporary HOME: point them back at
        # ~/.hush, as if imported normally, so the next isolate_home() moves them to its own directory
        for name, mod in list(sys.modules.items()):
            if mod is not None and (name == 'hush' or name.startswith('hush.')):
                _rewrite_module(mod, new, REAL_HUSH, [])
        for k, v in old_env.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    return restore


# ---------------------------------------------------------------------------------------------------- keyboard
class Key(enum.Enum):
    alt_l = 'alt_l'; alt_r = 'alt_r'; ctrl_l = 'ctrl_l'; ctrl_r = 'ctrl_r'; cmd = 'cmd'; cmd_r = 'cmd_r'
    shift = 'shift'; shift_r = 'shift_r'; f8 = 'f8'; f9 = 'f9'; backspace = 'backspace'; enter = 'enter'; space = 'space'


class Screen:
    """What would have been typed into the frontmost app. Every keystroke is logged with its wall time and whether
    the talk key was down at that moment (Alt+letters would have typed symbols)."""

    def __init__(self):
        self.text = ''; self.log = []; self.listeners = []; self.app = None; self.lock = threading.Lock()

    def _held(self):
        return bool(self.app is not None and getattr(self.app, 'key_down', False))

    def type(self, text):
        with self.lock:
            self.text += text; self.log.append((time.monotonic(), 'type', text, self._held()))

    def press(self, k):
        with self.lock:
            if k == Key.backspace:
                self.text = self.text[:-1]
            self.log.append((time.monotonic(), 'press', k, self._held()))

    def release(self, k):
        pass

    def typed(self):
        return [(t, s, held) for t, kind, s, held in self.log if kind == 'type']


def fake_pynput(screen):
    """sys.modules entries for a pynput whose Controller types into `screen` and whose Listener just keeps its
    callbacks in screen.listeners."""
    kb = types.ModuleType('pynput.keyboard')
    kb.Key = Key

    class Controller:
        def type(self, text): screen.type(text)
        def press(self, k): screen.press(k)
        def release(self, k): screen.release(k)

    class Listener:
        def __init__(self, on_press=None, on_release=None, daemon=True, **kw):
            self.on_press, self.on_release = on_press, on_release

        def start(self):
            screen.listeners.append(self)

        def stop(self):
            pass

    kb.Controller, kb.Listener = Controller, Listener
    pkg = types.ModuleType('pynput'); pkg.keyboard = kb; pkg.__path__ = []
    return {'pynput': pkg, 'pynput.keyboard': kb}


# ---------------------------------------------------------------------------------------------------- video
def cremad_keys(speaker='1001'):
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{CREMAD}/{speaker}_*.flv'))


def reference(key):
    return SENT[key.split('_')[1]]


def _read(path):
    cap = cv2.VideoCapture(path); out = []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    while True:
        ok, f = cap.read()
        if not ok: break
        out.append(f)
    cap.release()
    return out, fps


TAKES = '/home/user/data/bound/takes'   # MediaPipe landmarks of every CREMA-D take (eval/bound_prep.py)


def _rest_run(key, n, fps, from_end, limit_s):
    """Frame indices of the stillest run of 3-10 frames of a take that touches its last (from_end) or first frame
    and stays clear of the sentence (limit_s: the sound's end + 0.3 s, or start - 0.3 s), by lip movement - as
    eval/bound_lib.cremad_stream does. Without cached landmarks: the last / first 4 frames."""
    try:
        from hush.quality import lip_motion
        lm = np.load(f'{TAKES}/{key}.npz')['lm']
        mot = lip_motion([None if np.isnan(l).any() else l for l in lm])
    except Exception:
        return list(range(n - 4, n)) if from_end else list(range(4))
    if from_end:
        k_max = int(np.clip(n - np.ceil(limit_s * fps), 3, 10))
        k = min(range(3, k_max + 1), key=lambda k: (round(float(mot[n - k + 1:].mean()), 4), -k))
        return list(range(n - k, n))
    k_max = int(np.clip(np.floor(limit_s * fps), 3, 10))
    k = min(range(3, k_max + 1), key=lambda k: (round(float(mot[1:k].mean()), 4), -k))
    return list(range(k))


def _rest(frames, key, n_out, fps, from_end, limit_s):
    """n_out frames of rest: the take's stillest end frames played back and forth (real frames, real landmark
    jitter, no jump: it starts next to the take's last frame, or ends next to its first)."""
    run = _rest_run(key, len(frames), fps, from_end, limit_s)
    if from_end:
        loop = run[-2::-1] + run[1:]                    # b-1 .. a, a+1 .. b, repeated
        return [frames[loop[i % len(loop)]] for i in range(n_out)]
    loop = run[1:] + run[-2::-1]                        # a+1 .. b, b-1 .. a, repeated; reversed to end at a+1
    return [frames[loop[i % len(loop)]] for i in range(n_out)][::-1]


def build_stream(path, keys, lead_s=1.0, rest_s=1.6, tail_s=1.5, trim=None):
    """Write the takes `keys` one after another to a lossless video file (FFV1), as one continuous camera stream:
    lead_s of rest before the first sentence, at least rest_s of rest after each sentence's last sound, tail_s
    after the last. Returns dict(path, fps, duration, sentences=[dict(key, ref, start, on, off, end)]) with times in
    seconds of stream time (on/off: the sentence's first/last sound, from /home/user/data/bound/align.json).
    trim=(before, after): keep only that much of each take around its sound (someone talking without pauses)."""
    al = json.load(open(ALIGN)) if os.path.exists(ALIGN) else {}
    out, sents, fps = [], [], None
    for j, k in enumerate(keys):
        frames, f_fps = _read(f'{CREMAD}/{k}.flv')
        fps = fps or f_fps
        dur = len(frames) / fps
        a = al.get(k, {})
        on, off = a.get('on', 0.3), a.get('off', dur - 0.3)
        if trim:
            i0, i1 = max(0, int((on - trim[0]) * fps)), min(len(frames), int(np.ceil((off + trim[1]) * fps)))
            frames = frames[i0:i1]; on, off = on - i0 / fps, off - i0 / fps; dur = len(frames) / fps
        if j == 0:
            out += _rest(frames, k, int(round(lead_s * fps)), fps, False, max(0.0, on - 0.3))
        start = len(out) / fps
        out += frames
        need = (tail_s if j == len(keys) - 1 else rest_s) - (dur - off)
        if need > 0:
            out += _rest(frames, k, int(np.ceil(need * fps)), fps, True, off + 0.3)
        sents.append(dict(key=k, ref=reference(k), start=start, on=start + on, off=start + off, end=len(out) / fps))
    h, w = out[0].shape[:2]
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'FFV1'), fps, (w, h))
    for f in out:
        wr.write(f)
    wr.release()
    return dict(path=path, fps=fps, duration=len(out) / fps, sentences=sents)


# ---------------------------------------------------------------------------------------------------- camera
class Event:
    def __init__(self, t, fn, name, wait=None):
        self.t, self.fn, self.name, self.wait = t, fn, name, wait


class ScriptedCamera:
    """hush.capture.VideoFileCamera with a script: what the user does (talk key, window keys) at what camera time.

    every=k delivers every k-th frame only (a camera at 1/k of the file's rate); blackout=[(t0, t1)] replaces the
    frames in that span by black ones (the face is lost). Times are seconds from the first frame.
    Events with `wait` (a condition, e.g. "the sentence has been typed") fire on the first frame at or after their
    time when the condition holds; without real-time pacing the camera waits for it (up to wait_s), as a user
    would look at the result before pressing 1-3 or t.
    threaded=True fires talk-key events from a separate thread at their wall-clock time (needs realtime), the way
    pynput's listener thread does.
    live=True (implies realtime) behaves like hush.capture.Camera: when the app falls behind, it gets the newest
    frame and the ones in between are lost (counted in .dropped), instead of every frame late."""

    def __init__(self, path, realtime=False, every=1, blackout=(), threaded=False, wait_s=60.0, start_after=None,
                 live=False):
        realtime = realtime or live
        self.live, self.dropped, self.delivered = live, 0, 0
        self.path, self.realtime, self.every, self.blackout = path, realtime, every, list(blackout)
        self.threaded, self.wait_s, self.start_after = threaded, wait_s, start_after
        self.cam = None; self.done = False; self.now = 0.0; self.t0 = None
        self.events, self.keys, self.fired = [], [], []
        self.lock = threading.Lock(); self.error = None

    # --- script
    def at(self, t, fn, name='', wait=None):
        self.events.append(Event(t, fn, name, wait)); return self

    def key_at(self, t, k, wait=None):
        code = k if isinstance(k, int) else ord(k)
        self.keys.append(Event(t, code, f'key {k!r}', wait)); return self

    # --- camera interface used by Hush.run()
    def _open(self):
        if self.start_after is not None:  # e.g. wait for the model warm-up, so the first sentence is timed fairly
            self.start_after()
        from hush.capture import VideoFileCamera
        self.cam = VideoFileCamera(self.path, realtime=self.realtime)
        self.t0 = self.cam.t0
        if self.threaded:
            threading.Thread(target=self._thread_events, daemon=True).start()

    def _due(self, ev):
        if ev.t > self.now:
            return False
        if ev.wait is None or ev.wait():
            return True
        if self.realtime:
            return False
        t = time.monotonic()
        while time.monotonic() - t < self.wait_s:
            if ev.wait():
                return True
            time.sleep(0.01)
        self.error = f'timed out waiting before {ev.name} at {ev.t:.2f}s'
        return True

    def _fire_due(self, items, call):
        while True:
            with self.lock:
                due = next((e for e in sorted(items, key=lambda e: e.t) if e.t <= self.now), None)
            if due is None or not self._due(due):
                return
            with self.lock:
                items.remove(due)
            self.fired.append((self.now, time.monotonic(), due.name))
            call(due)

    def _thread_events(self):
        while True:
            with self.lock:
                if not self.events: return
                ev = min(self.events, key=lambda e: e.t)
            delay = self.t0 + ev.t - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, 0.05)); continue
            if ev.wait is not None and not ev.wait():
                time.sleep(0.01); continue
            with self.lock:
                self.events.remove(ev)
            self.fired.append((time.monotonic() - self.t0, time.monotonic(), ev.name))
            ev.fn()

    def read(self, last_seq=0, timeout=1.0):
        if self.cam is None:
            self._open()
        while True:
            seq, t, f = self.cam.read(last_seq)
            if f is None:
                self.done = True
                return last_seq, 0.0, None
            if (self.cam.i - 1) % self.every:
                continue
            if self.live:  # a newer frame is already there: this one was never seen
                nxt = -(-self.cam.i // self.every) * self.every
                if time.monotonic() >= self.t0 + nxt / self.cam.fps and nxt < self.cam.cap.get(cv2.CAP_PROP_FRAME_COUNT):
                    self.dropped += 1; continue
            break
        self.delivered += 1
        self.now = t - self.t0
        if any(a <= self.now < b for a, b in self.blackout):
            f = np.zeros_like(f)
        if not self.threaded:
            self._fire_due(self.events, lambda e: e.fn())
        return seq, t, f

    def wait_key(self, delay=1):
        """Stands in for cv2.waitKey in Hush.run(): the scheduled window key that is due, else -1."""
        got = []
        self._fire_due_one(got)
        return got[0] if got else -1

    def _fire_due_one(self, got):
        with self.lock:
            due = next((e for e in sorted(self.keys, key=lambda e: e.t) if e.t <= self.now), None)
        if due is None or not self._due(due):
            return
        with self.lock:
            self.keys.remove(due)
        self.fired.append((self.now, time.monotonic(), due.name))
        got.append(due.fn)

    def close(self):
        if self.cam is not None:
            self.cam.close()


# ---------------------------------------------------------------------------------------------------- recognizers
def _knows(parse_args, flag):
    import io
    err = sys.stderr; sys.stderr = io.StringIO()
    try:
        parse_args([flag]); return True
    except SystemExit:
        return False
    finally:
        sys.stderr = err


class FakeRecognizer:
    """Stands in for hush.recognizer.Recognizer: an n-best list that says how many frames it was given, so tests can
    see exactly which video reached the model. conf: average log-prob per token (quality.confidence)."""
    fake = True
    flare = None      # as Recognizer: FLARE is off
    conf = -0.2
    ntok = 5

    def __init__(self, *a, **k):
        self.calls = []; self.voting = False; self.adapter_loaded = False; self.vocab = None; self.accel = None
        self.model2 = None; self.words = k.get('vocabulary') or []
        self.warm = threading.Event()

    def enable_accel(self, **k):
        return False

    def warm_up(self):
        self(np.zeros((40, 96, 96), np.uint8), nbest=1)

    def models(self):
        return []

    def set_vocabulary(self, words, weight=1.0):
        self.words = words

    def load_adapter(self, path):
        return True

    def __call__(self, crops, nbest=10, tta=False, **kw):
        n = len(crops)
        self.calls.append(n)
        if not self.warm.is_set():
            self.warm.set()
        sc = self.conf * (self.ntok + 1)
        hyps = [dict(text=f'TAKE OF {n} FRAMES', score=-1.0, scores=dict(decoder=sc), ntok=self.ntok)]
        for i in range(1, 5):
            hyps.append(dict(text=f'OTHER GUESS {i} OF {n}', score=-1.0 - i, scores=dict(decoder=sc - i), ntok=self.ntok))
        return hyps[:nbest]


def timed(cls):
    """A Recognizer subclass that records how long every call took and signals when the warm-up call returned."""
    class Timed(cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.calls = []; self.warm = threading.Event()

        def __call__(self, crops, nbest=10, tta=False, **kw):
            t = time.perf_counter()
            try:
                return super().__call__(crops, nbest=nbest, tta=tta, **kw)
            finally:  # counted even when it fails, so nothing waits forever for a warm-up that went wrong
                self.calls.append((len(crops), nbest, time.perf_counter() - t, time.monotonic()))
                self.warm.set()
    Timed.__name__ = 'Timed' + cls.__name__
    return Timed


# ---------------------------------------------------------------------------------------------------- the run
class Run:
    """One headless session of the app. Use as a context manager:

        with Run(argv, cam, recognizer=FakeRecognizer) as r:
            cam.at(2.0, r.press).at(4.0, r.release)
            r.go()
        r.screen.text, r.takes, r.messages ...
    """

    def __init__(self, argv, camera, home, recognizer=None, answers=(), timeout=600.0):
        self.argv, self.cam, self.home = list(argv), camera, home
        self.recognizer, self.answers, self.timeout = recognizer, list(answers), timeout
        self.screen = Screen(); self.messages = []; self.takes = []; self.questions = []
        self.releases = []; self.presses = []; self.results = []
        self.app = None; self._undo = []; self.hung = False; self.crash = None

    def __enter__(self):
        self.t_created = time.monotonic()
        self._undo.append(isolate_home(self.home))
        saved = {k: sys.modules.get(k) for k in ('pynput', 'pynput.keyboard')}
        sys.modules.update(fake_pynput(self.screen))
        self._undo.append(lambda: [sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v)
                                   for k, v in saved.items()])
        import hush.app as happ
        self.happ = happ

        def patch(obj, name, value):
            old = getattr(obj, name)
            setattr(obj, name, value); self._undo.append(lambda: setattr(obj, name, old))
        patch(happ, 'Camera', lambda *a, **k: self.cam)
        if self.recognizer is not None:
            patch(happ, 'Recognizer', self.recognizer)
        patch(cv2, 'imshow', lambda *a, **k: None)
        patch(cv2, 'waitKey', self.cam.wait_key)
        patch(builtins, 'input', self._input)
        argv = self.argv
        if self.recognizer is not None and getattr(self.recognizer, 'fake', False):
            # a stand-in model has no encoder for hush/stream.py to run during the take: read takes the offline way
            argv = argv + ['--no-stream'] if _knows(happ.parse_args, '--no-stream') else argv
        self.app = app = happ.Hush(happ.parse_args(argv))
        self.screen.app = app
        say, process = app.say, app._process

        def rec_say(msg, secs=4.0):
            self.messages.append((self.cam.now, msg)); say(msg, secs)

        def rec_process(frames):
            self.takes.append(dict(t0=frames[0][0] - (self.cam.t0 or 0), t1=frames[-1][0] - (self.cam.t0 or 0),
                                   n=len(frames), times=[f[0] - (self.cam.t0 or 0) for f in frames]))
            take = self.takes[-1]
            n_typed = len(self.screen.typed())
            process(frames)
            new = self.screen.typed()[n_typed:]
            take['typed'] = [s for _, s, _ in new]; take['typed_at'] = [t for t, _, _ in new]
        app.say, app._process = rec_say, rec_process
        return self

    def __exit__(self, *exc):
        for u in reversed(self._undo):
            try:
                u()
            except Exception:
                pass
        return False

    def _input(self, prompt=''):
        self.questions.append(prompt)
        if not self.answers:
            raise EOFError
        a = self.answers.pop(0)
        return a() if callable(a) else a  # a callable: the user takes a while to answer

    # --- the talk key, through the handlers the app gave its (fake) pynput Listener
    def _listener(self):
        return self.screen.listeners[-1]

    def _cam_time(self, wall):
        return wall - self.cam.t0 if self.cam.t0 is not None else self.cam.now

    def press(self):
        t = time.monotonic(); self.presses.append((t, self._cam_time(t)))
        self._listener().on_press(Key[self.app.a.key])

    def release(self):
        t = time.monotonic(); self.releases.append((t, self._cam_time(t)))
        self._listener().on_release(Key[self.app.a.key])

    def wait_warm(self, timeout=300):
        """Until this app's worker has made its warm-up call to the (timed) recognizer."""
        t = time.monotonic()
        while time.monotonic() - t < timeout:
            rec = getattr(self.app, 'rec', None)
            if rec is not None and any(c[-1] >= self.t_created for c in list(getattr(rec, 'calls', []))):
                return True
            time.sleep(0.05)
        return False

    def typed_count(self, n):
        return lambda: len(self.screen.typed()) >= n

    def go(self):
        """Hush.run() until the video ends (it then finishes the take, waits for the worker and returns)."""
        done = threading.Event()

        def target():
            try:
                self.app.run()
            except BaseException as e:
                import traceback
                self.crash = traceback.format_exc()
            finally:
                done.set()
        th = threading.Thread(target=target, daemon=True); th.start()
        if not done.wait(self.timeout):
            self.hung = True
            app, cam = self.app, self.cam
            self.hang_state = dict(camera_started=cam.cam is not None, camera_time=round(cam.now, 2),
                                   frames=cam.delivered, recording=app.recording, buffered=len(app.buf),
                                   queued=app.jobs.unfinished_tasks, model_calls=len(getattr(app.rec, 'calls', [])),
                                   status=app.status, events_left=len(cam.events), keys_left=len(cam.keys))
            print('HANG', self.hang_state, flush=True)
            faulthandler.dump_traceback(all_threads=True)
            return self
        # a teach question runs on its own thread: give it a moment to type the correction
        t = time.monotonic()
        while getattr(self.app, '_asking', False) and time.monotonic() - t < 10:
            time.sleep(0.02)
        time.sleep(0.05)
        return self

    # --- summaries
    def latencies(self):
        """Per take that typed something: seconds from the talk-key release that ended it (the last release within
        its video) to its text being typed; None for takes no release ended (hands-free, the 30 s limit)."""
        out = []
        for tk in self.takes:
            if not tk.get('typed_at'):
                continue
            rel = [w for w, c in self.releases if tk['t0'] - 0.05 <= c <= tk['t1'] + 0.05]
            out.append(tk['typed_at'][0] - rel[-1] if rel else None)
        return out

    def speech_latencies(self, sentences):
        """Per take that typed something: seconds from the last sound of the last sentence in it to its text."""
        out = []
        for tk in self.takes:
            offs = [s['off'] for s in sentences if tk['t0'] <= s['off'] <= tk['t1']]
            if tk.get('typed_at') and offs and self.cam.t0 is not None:
                out.append(tk['typed_at'][0] - (self.cam.t0 + max(offs)))
        return out

    def typed_while_held(self):
        return [s for _, s, held in self.screen.typed() if held]
