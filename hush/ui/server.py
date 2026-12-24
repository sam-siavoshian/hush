"""Hush's app window: a local server for the hub (history, dictionary, training, settings) and the floating bar.

  python -m hush.ui                 # opens Hush; any option of python -m hush.app works too (--camera 1, --single-model, ...)
  python -m hush.ui --browser       # use the browser even if pywebview is installed
  python -m hush.ui --no-window     # only serve http://127.0.0.1:<port> (tests)

The window opens at once; the lip-reading model loads behind it. The talk key, typing, alternatives, learning,
training and the vocabulary are the same code as the OpenCV app (hush.app, hush.trainer, hush.bias): this file only
wires them to a page. Everything stays on this computer: the server answers 127.0.0.1 only.
"""
import os, re, sys, json, time, shutil, threading, collections, tempfile, subprocess, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

import numpy as np
import cv2

from hush import app as happ
from hush import quality

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
SETTINGS_FILE = os.path.join(happ.HOME, 'ui_settings.json')
HISTORY_FILE = os.path.join(happ.HOME, 'ui_history.json')
HISTORY_MAX = 200
MIME = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
        '.svg': 'image/svg+xml', '.png': 'image/png', '.woff2': 'font/woff2', '.woff': 'font/woff', '.json': 'application/json',
        '.ico': 'image/x-icon', '.mp3': 'audio/mpeg'}

# The app's messages were written for a terminal. Here they read in the window's voice.
MESSAGES = [
    (r'^Too short - mouth a whole sentence', 'Too short. Mouth a whole sentence.'),
    (r'^Face lost during recording', 'Lost your face. Keep it in view.'),
    (r'^Face the camera directly', 'Face the camera for better results.'),
    (r'^No face found', 'Can’t see your face.'),
    (r'^Nothing recognized', 'Couldn’t read that. Try again, with bigger lip movements.'),
    (r'^Your face is very dark', 'Too dark. Add light in front of you.'),
    (r'^Learned: (.*)', r'Added to your dictionary: \1.'),
    (r'^Saved as training data|^Thanks - saved for training', None),
    (r'^Too short for that sentence', 'Too short for that sentence. Mouth all of it.'),
    (r'^That took much longer', 'That took too long. Try it again in one go.'),
    (r'^(\d+) clips - press t', r'\1 clips. Train now, or keep going.'),
    (r'^Record at least 10 clips first.*you have (\d+)', r'Record at least 10 sentences first. You have \1.'),
    (r'^Already training', 'Already training.'),
    (r'^Your new model is active', 'Training done. Hush now reads your lips with your personal model.'),
    (r'^Kept your previous model', 'Kept your current model. The new one wasn’t better yet. Record more and train again.'),
    (r'^Could not load the new model', 'Couldn’t switch to the new model. Restart Hush to use it.'),
    (r'^Training failed', 'Training didn’t finish. Try again.'),
    (r'^error: ', 'Couldn’t read that. Try again.'),
]
PROBLEMS = ('Too short', 'Lost your face', 'Can’t see', 'Couldn’t', 'Too dark', 'That took', 'Record at least', 'Training didn’t')


def ui_message(msg):
    for pat, rep in MESSAGES:
        if re.search(pat, msg):
            return None if rep is None else re.sub(pat + '.*', rep, msg, count=1)
    return msg


def key_label(key):
    mac = sys.platform == 'darwin'
    names = {'alt_r': 'Right Option' if mac else 'Right Alt', 'alt_l': 'Left Option' if mac else 'Left Alt',
             'ctrl_r': 'Right Control', 'ctrl_l': 'Left Control', 'cmd_r': 'Right Command', 'cmd': 'Command',
             'shift_r': 'Right Shift'}
    return names.get(key, key.upper() if re.fullmatch(r'f\d+', key) else key)


def load_json(path, default):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    os.replace(tmp, path)


# ---------------------------------------------------------------- vocabulary (hush.bias owns the file format)
def read_vocabulary(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path, encoding='utf-8'):
            word, _, note = line.partition('#')
            word = word.strip()
            if word:
                out.append(dict(word=word, learned=bool(re.search(r'correction|writing', note))))
    return out


def remove_word(path, word):
    if not os.path.exists(path):
        return False
    lines = open(path, encoding='utf-8').readlines()
    keep = [l for l in lines if l.split('#')[0].strip().upper() != word.strip().upper()]
    if len(keep) == len(lines):
        return False
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.writelines(keep)
    os.replace(tmp, path)
    return True


def import_writing(text, vocab_path):
    """Your own writing: its sentences become training prompts, its repeated rare words go into your vocabulary.
    The same rules as `python -m hush.train --import FILE`."""
    from hush.prompts import import_text, read_lines, MY_SENTENCES
    from hush.bias import rare_words, add_words
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(text); tmp = f.name
    try:
        n = import_text(tmp)
    finally:
        os.remove(tmp)
    counts = collections.Counter(w for line in read_lines(MY_SENTENCES) for w in rare_words(line))
    words = add_words([w for w, c in counts.most_common(100) if c >= 2], vocab_path, source='from your writing')
    return n, words


# ---------------------------------------------------------------- typing
class FocusAwareTypist(happ.Typist):
    """Types into the focused app. While Hush's own window has focus, typing would land in Hush, so it copies instead."""
    def __init__(self, copy_only, hub):
        super().__init__(copy_only)
        self.hub = hub; self.copied = False

    def _forced(self):
        return self.hub.window_focused and not self.copy_only

    def type(self, text):
        forced = self._forced()
        self.copied = forced or self.copy_only or self.kb is None
        if forced: self.copy_only = True
        try:
            super().type(text)
        finally:
            if forced: self.copy_only = False

    def replace_last(self, text):
        if self._forced():
            self.last_len = 0
        super().replace_last(text)

    def replace_tail(self, old, new):
        """A word was fixed. Elsewhere, only the changed tail is retyped. From Hush's own window (where words are
        fixed) no key can reach the app the sentence was typed in, and Hush cannot tell which app comes to the front
        next: backspaces sent there later could delete text in the wrong place. So the fixed sentence is copied."""
        if self._forced():
            return self.replace_last(new)
        super().replace_tail(old, new)


class HushUI(happ.Hush):
    """The app, reporting to the window instead of drawing an OpenCV preview."""
    def __init__(self, a, hub):
        self.hub = hub
        super().__init__(a)
        self.typist = FocusAwareTypist(a.copy, hub)
        if a.video:
            self.cam.realtime = True

    def say(self, msg, secs=4.0):
        super().say(msg, secs)
        self.hub.on_message(msg)

    def step(self, t, frame):
        lm = super().step(t, frame)
        self.hub.on_frame(frame, lm)
        return lm

    def _process(self, frames):
        if self.vocab_dirty and not self.a.learn:  # the app rebuilds only while learning; edits in the window count too
            from hush.bias import load_words
            self.vocab_dirty = False; self.rec.set_vocabulary(load_words(self.vocab_file), self.a.vocab_weight)
        super()._process(frames)

    def _type_result(self, result):
        super()._type_result(result)
        self.hub.on_result(result, copied=self.typist.copied)

    def _settle_repeat(self, old, new):
        super()._settle_repeat(old, new)
        if old.get('ui_id'): self.hub.on_repeat(old, self.last)

    def _read_rest(self, target):
        new = super()._read_rest(target)
        if new: self.hub.on_reread(target)
        return new


# ---------------------------------------------------------------- the hub: state shared by the window and the bar
class Hub:
    def __init__(self, a):
        self.a = a
        self.app = None
        self.phase, self.error = 'loading', None
        self.window_focused = False
        self.frame = None; self.frame_seq = 0; self.lm = None
        self.level = collections.deque([0.0] * 24, maxlen=24)
        self.message = None   # dict(id, text, tone, until)
        self.done_until = 0.0
        self.session = None   # hush.trainer.TrainingSession, kept while training runs in the background
        self.training_open = False
        self.windows = 0      # open hub pages (the bar doesn't count)
        self.history = load_json(HISTORY_FILE, [])
        self.results = {}     # id -> the app's result dict (with the clip), this session only
        self.lock = threading.RLock(); self.chose_at = 0.0
        s = load_json(SETTINGS_FILE, {})
        a.handsfree = a.handsfree or bool(s.get('handsfree', False))
        a.copy = a.copy or bool(s.get('copy', False))
        if a.learn: a.learn = bool(s.get('learn', True))
        a.min_confidence = -99.0  # like any dictation app: always type, mark the unsure ones in the history

    # ---------- start-up (behind the open window)
    def load(self):
        try:
            self.app = HushUI(self.a, self)
            self.phase = 'ready'
        except Exception as e:
            import traceback; traceback.print_exc()
            self.phase, self.error = 'error', str(e) or e.__class__.__name__
            return
        self._esc_cancels()
        threading.Thread(target=self._camera_loop, daemon=True).start()
        threading.Thread(target=self._close_training_when_unseen, daemon=True).start()

    def _close_training_when_unseen(self):
        # Training takes over the camera. If its window went away without saying so (a closed tab), go back to typing.
        unseen = 0
        while True:
            time.sleep(1)
            unseen = unseen + 1 if self.training_open and self.windows == 0 else 0
            if unseen >= 5:
                self.open_training(False); unseen = 0

    def _esc_cancels(self):
        if self.a.video:
            return
        try:
            from pynput import keyboard
        except Exception:
            return
        def on_press(k):
            if k == keyboard.Key.esc and self.app.recording:
                self.app.stop(discard=True); self.on_message('Stopped. Nothing was typed.')
        try:
            keyboard.Listener(on_press=on_press, daemon=True).start()
        except Exception as e:
            print('Esc to cancel is off:', e)

    def _camera_loop(self):
        app, seq = self.app, 0
        while True:
            seq, t, frame = app.cam.read(seq)
            if frame is None:
                if getattr(app.cam, 'done', False):  # a test video: play it again
                    if app.recording: app.stop()
                    app.jobs.join(); app.cam.close()
                    app.cam = happ.VideoFileCamera(self.a.video, realtime=True); seq = 0
                continue
            try:
                app.step(t, frame)
            except Exception:
                import traceback; traceback.print_exc(); time.sleep(0.1)

    # ---------- events from the app
    def on_frame(self, frame, lm):
        self.frame, self.lm = frame, lm; self.frame_seq += 1
        v = 0.0
        if lm is not None:
            from hush.segmenter import MouthActivity
            v = min(1.0, MouthActivity.features(lm)[0] / 0.35)
        self.level.append(round(float(v), 3))

    def on_message(self, msg):
        text = ui_message(msg)
        if text:
            tone = 'problem' if text.startswith(PROBLEMS) else 'info'
            self.message = dict(id=int(time.time() * 1000), text=text, tone=tone, until=time.time() + 5)

    def on_result(self, result, copied):
        with self.lock:
            rid = str(int(time.time() * 1000))
            result['ui_id'] = rid
            self.results[rid] = result
            for old in list(self.results)[:-30]:
                self.results.pop(old, None)
            self.history.append(dict(id=rid, time=time.time(), text=result['text'], alts=result['alts'][:3],
                                     unsure=bool(result['conf'] < quality.LOW_CONF), copied=bool(copied)))
            self.history = self.history[-HISTORY_MAX:]
            save_json(HISTORY_FILE, self.history)
        self.done_until = time.time() + 1.6
        if copied:
            self.on_message('Copied. Paste it where you want it.')

    def _keep_fix(self, rid, result, again=False):
        with self.lock:
            h = next((x for x in self.history if x['id'] == rid), None)
            if h is not None:
                h['text'] = result['text']; h['alts'] = result['alts'][:3]; h['fixed'] = True
                h['again'] = again   # alts were made knowing the fix: worth showing
                save_json(HISTORY_FILE, self.history)

    def on_repeat(self, old, result):
        """The last sentence was mouthed again: one line in the history, with the reading that was kept."""
        with self.lock:
            rid = result['ui_id'] = old['ui_id']
            h = next((x for x in self.history if x['id'] == rid), None)
            if h is not None:
                self.results[rid] = result
                h.update(text=result['text'], alts=result['alts'][:3], unsure=bool(result['conf'] < quality.LOW_CONF))
                save_json(HISTORY_FILE, self.history)

    def on_reread(self, result):
        """After a word fix the rest was read again: the page offers the new sentences."""
        self._keep_fix(result.get('ui_id'), result, again=True)

    # ---------- what the page sees
    def face(self):
        lm = self.lm
        if self.phase != 'ready' or self.frame is None: return None
        if lm is None: return 'none'
        if np.linalg.norm(lm[36:42].mean(0) - lm[42:48].mean(0)) < 35: return 'far'
        if abs(quality.yaw(lm)) > 0.22: return 'turned'
        return 'ok'

    def status(self):
        app = self.app
        if self.phase != 'ready': return self.phase
        if app.recording: return 'listening'
        if app.jobs.unfinished_tasks: return 'reading'
        if time.time() < self.done_until: return 'done'
        if self.training_open and self.session is not None and self.session.paused: return 'paused'
        return 'idle'

    def live(self):
        m = self.message if self.message and time.time() < self.message['until'] else None
        return dict(phase=self.phase, status=self.status(), face=self.face(), level=list(self.level),
                    message=None if m is None else {k: m[k] for k in ('id', 'text', 'tone')})

    def settings(self):
        return dict(handsfree=bool(self.a.handsfree), copy=bool(self.a.copy), learn=bool(self.a.learn),
                    key=key_label(self.a.key), video=bool(self.a.video))

    def state(self):
        app = self.app
        with self.lock:
            hist = [dict(h, canTeach=h['id'] in self.results) for h in self.history[-60:]][::-1]
            # the sentence whose words can be fixed one by one: the last one typed (hush/wordnet.py)
            target = app._word_target() if app else None
            for h in hist:
                if target is not None and target.get('ui_id') == h['id']:
                    h['words'] = app.word_view(target, emptied=True)
            words = sum(len(h['text'].split()) for h in self.history)
            today = time.strftime('%Y-%m-%d')
            words_today = sum(len(h['text'].split()) for h in self.history
                              if time.strftime('%Y-%m-%d', time.localtime(h['time'])) == today)
        vocab_path = app.vocab_file if app else (self.a.vocab or os.path.join(happ.HOME, 'vocabulary.txt'))
        return dict(self.live(), error=self.error, settings=self.settings(), history=hist,
                    stats=dict(words=words, wordsToday=words_today, sentences=len(self.history)),
                    vocab=read_vocabulary(vocab_path)[::-1], training=self.training_state(),
                    model=dict(personal=bool(app and app.rec.adapter_loaded), voting=bool(app and app.rec.voting)))

    def training_state(self):
        from hush.trainer import clip_count, load_report, GOALS
        n = clip_count(); goal = next((g for g in GOALS if g > n), GOALS[-1])
        s = self.session
        out = dict(open=self.training_open, clips=n, goal=goal, canTrain=n >= 10, running=False, progress='',
                   prompt=None, pack=None, lastRead=None, sessionClips=0, accuracy=None, paused=False,
                   report=load_report())
        if s is not None:
            out.update(running=s.proc is not None, progress=s.train_line if s.proc is not None else '',
                       prompt=s.prompt, pack=s.pack, sessionClips=len(s.saved), paused=s.paused,
                       accuracy=(s.right / s.total) if s.total else None)
            if s.read:
                p, hyp, errs, nw = s.read
                out['lastRead'] = dict(prompt=p, heard=hyp.lower(), wrong=errs, words=nw)
        return out

    # ---------- what the page asks for
    def set_settings(self, d):
        app = self.app
        if 'handsfree' in d:
            self.a.handsfree = bool(d['handsfree'])
            if app and not self.training_open:
                if app.recording and not self.a.handsfree: app.stop(discard=True)
                from hush.activity import make_activity
                app.act = make_activity(self.a) if self.a.handsfree else None
        if 'copy' in d:
            self.a.copy = bool(d['copy'])
            if app: app.typist.copy_only = self.a.copy
        if 'learn' in d:
            self.a.learn = bool(d['learn'])
        save_json(SETTINGS_FILE, dict(handsfree=self.a.handsfree, copy=self.a.copy, learn=self.a.learn))

    def toggle(self):
        app = self.app
        if not app: return
        if app.recording: app.stop()
        else: app.start()

    def use_text(self, rid, text):
        """A better sentence for one in the history: an alternative or your own words. Hush learns from it."""
        text = happ.finish(str(text))
        if len(text) < 2:
            return 'Write the sentence you meant.'
        with self.lock:
            h = next((x for x in self.history if x['id'] == rid), None)
            if h is None:
                return 'That sentence is gone. Mouth it again.'
            old = h['text']
            h['alts'] = [old] + [x for x in h['alts'] if x != text][:2]
            h['text'] = text; h['fixed'] = True; h['again'] = False
            save_json(HISTORY_FILE, self.history)
            result = self.results.get(rid)
        if result is not None and self.app is not None:
            result['text'] = text; result['words'] = None   # pasted over by you: Hush no longer knows what stands there
            if self.a.learn and result.get('crops') is not None:
                self.app._save_correction(result, text)   # replaces an earlier fix of this clip: never two texts
                self.app._learn_words(text)
        return None

    def choosing(self, on, at=None):
        """The page: a word's menu or text field opened or closed. at: when, by the page's clock; requests can overtake
        each other, and only the latest counts."""
        at = at if isinstance(at, (int, float)) else self.chose_at
        with self.lock:
            if self.app is not None and at >= self.chose_at:
                self.chose_at = at
                self.app.choosing = time.time() + 60 if on else 0.0      # ends by itself if the page goes away

    def fix_word(self, rid, slot, text, was=None, at=None):
        """One word of the last sentence swapped for another guess or for typed text (hush.app.Hush.word_fix: the
        same change, retyping and training pair as Tab / x / e in the preview window)."""
        app = self.app
        with self.lock:
            result = self.results.get(rid)
        if app is None or result is None or result is not app._word_target():
            return 'Only the last sentence can be fixed word by word. Use Fix for this one.'
        try:
            slot = int(slot)
        except (TypeError, ValueError):
            return 'Couldn’t change that word. Pick it again.'
        self.choosing(False, at)
        if not app.word_fix(result, slot, str(text)[:60], was if isinstance(was, str) else None):
            return 'Couldn’t change that word. Pick another guess or type it.'
        self._keep_fix(rid, result)
        if app.typist.copied:
            self.on_message('Copied. Paste it over the old sentence.')
        return None

    def remove_history(self, rid):
        with self.lock:
            self.history = [h for h in self.history if h['id'] != rid]
            save_json(HISTORY_FILE, self.history)

    def vocab_path(self):
        return self.app.vocab_file if self.app else (self.a.vocab or os.path.join(happ.HOME, 'vocabulary.txt'))

    def vocab_changed(self):
        if self.app: self.app.vocab_dirty = True

    def add_words(self, text):
        from hush.bias import add_words
        words = [w.strip() for w in re.split(r'[,\n]', str(text)) if w.strip()]
        new = add_words(words, self.vocab_path(), source='added by you', keep_case=True)  # DB stays DB
        if new: self.vocab_changed()
        return new

    def open_training(self, on):
        app = self.app
        if not app: return
        from hush.activity import make_activity
        if app.recording: app.stop(discard=True)
        if on:
            if self.session is None:
                from hush.trainer import TrainingSession
                self.session = TrainingSession(app, self.a)
            self.session.paused = False
            app.act = make_activity(self.a, wait_for_commas=True)  # sentences may have commas: wait longer before deciding it is over
            app.train = self.session
        else:
            app.train = None
            app.act = make_activity(self.a) if self.a.handsfree else None
        self.training_open = bool(on)


# ---------------------------------------------------------------- the server
class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):      # the window closed or reloaded: nothing went wrong
            super().handle_error(request, client_address)


def make_handler(hub, port):
    allowed_hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def _ok_origin(self):
            # Only this window may talk to Hush: other sites on this computer can't (DNS rebinding, cross-site posts).
            if self.headers.get('Host') not in allowed_hosts:
                return False
            origin = self.headers.get('Origin')
            return origin in (None, 'null') or urlparse(origin).netloc in allowed_hosts

        def _send(self, code, body, ctype='application/json', extra=None):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._ok_origin():
                return self._send(403, {'error': 'forbidden'})
            path = urlparse(self.path).path
            if path == '/api/state':
                return self._send(200, hub.state())
            if path == '/api/events':
                return self._events()
            if path == '/camera.mjpg':
                return self._camera()
            if path == '/favicon.ico':
                return self._send(204, b'')
            if path in ('/', '/index.html'):
                path = '/index.html'
            elif path in ('/bar', '/bar.html'):
                path = '/bar.html'
            full = os.path.realpath(os.path.join(STATIC, path.lstrip('/')))
            if not full.startswith(os.path.realpath(STATIC) + os.sep) or not os.path.isfile(full):
                return self._send(404, {'error': 'not found'})
            with open(full, 'rb') as f:
                body = f.read()
            ctype = MIME.get(os.path.splitext(full)[1], 'application/octet-stream')
            cache = {'Cache-Control': 'public, max-age=31536000, immutable'} if '/assets/' in path else None
            self.send_response(200)
            self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', (cache or {}).get('Cache-Control', 'no-cache'))
            self.end_headers(); self.wfile.write(body)

        def _events(self):
            hub_window = 'bar' not in (urlparse(self.path).query or '')
            if hub_window:
                hub.windows += 1
            try:
                self._stream_events()
            finally:
                if hub_window:
                    hub.windows -= 1

        def _stream_events(self):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            last_live = last_state = None; tick = 0
            try:
                while True:
                    live = json.dumps(hub.live())
                    if live != last_live:
                        self.wfile.write(f'event: live\ndata: {live}\n\n'.encode()); last_live = live
                    if tick % 5 == 0:
                        st = json.dumps(hub.state())
                        if st != last_state:
                            self.wfile.write(f'event: state\ndata: {st}\n\n'.encode()); last_state = st
                    if tick % 25 == 0:
                        self.wfile.write(b': keep-alive\n\n')  # also notices a closed window
                    self.wfile.flush()
                    tick += 1; time.sleep(0.08)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def _camera(self):
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            seq = -1
            try:
                while True:
                    if hub.frame is None or hub.frame_seq == seq:
                        time.sleep(0.03); continue
                    seq, frame = hub.frame_seq, hub.frame
                    h, w = frame.shape[:2]; s = 480.0 / w
                    small = cv2.flip(cv2.resize(frame, (480, int(h * s)), interpolation=cv2.INTER_AREA), 1)
                    ok, jpg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 72])
                    if not ok: continue
                    data = jpg.tobytes()
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                     + str(len(data)).encode() + b'\r\n\r\n' + data + b'\r\n')
                    self.wfile.flush()
                    time.sleep(1 / 15)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_POST(self):
            if not self._ok_origin() or not self.headers.get('Content-Type', '').startswith('application/json'):
                return self._send(403, {'error': 'forbidden'})
            try:
                n = int(self.headers.get('Content-Length') or 0)
                d = json.loads(self.rfile.read(n) or b'{}') if n else {}
            except Exception:
                return self._send(400, {'error': 'bad request'})
            path = urlparse(self.path).path
            err = None; extra = {}
            try:
                if path == '/api/focus':
                    hub.window_focused = bool(d.get('focused'))
                elif path == '/api/retry':
                    if hub.phase == 'error':
                        hub.phase, hub.error = 'loading', None
                        threading.Thread(target=hub.load, daemon=True).start()
                elif path == '/api/quit':
                    self._send(200, {'ok': True}); threading.Timer(0.2, lambda: os._exit(0)).start(); return
                elif hub.app is None and path != '/api/settings':
                    err = 'Hush is still getting ready. Try again in a moment.'
                elif path == '/api/settings':
                    hub.set_settings(d)
                elif path == '/api/toggle':
                    hub.toggle()
                elif path == '/api/history/use':
                    err = hub.use_text(str(d.get('id')), d.get('text', ''))
                elif path == '/api/history/word':
                    err = hub.fix_word(str(d.get('id')), d.get('slot'), d.get('text', ''), d.get('was'), d.get('at'))
                elif path == '/api/history/choosing':
                    hub.choosing(bool(d.get('on')), d.get('at'))
                elif path == '/api/history/remove':
                    hub.remove_history(str(d.get('id')))
                elif path == '/api/vocab/add':
                    extra['added'] = hub.add_words(d.get('words', ''))
                elif path == '/api/vocab/remove':
                    if remove_word(hub.vocab_path(), str(d.get('word', ''))): hub.vocab_changed()
                elif path == '/api/vocab/import':
                    n_sent, words = import_writing(str(d.get('text', '')), hub.vocab_path())
                    if words: hub.vocab_changed()
                    if hub.session is not None and hub.session.proc is None:
                        from hush.prompts import PromptBank
                        hub.session.bank = PromptBank(packs=set(hub.a.packs.split(',')) if hub.a.packs else None)
                    extra.update(sentences=n_sent, added=words)
                elif path == '/api/training/open':
                    hub.open_training(bool(d.get('open')))
                elif path in ('/api/training/redo', '/api/training/skip', '/api/training/train', '/api/training/pause'):
                    s = hub.session
                    if s is None:
                        err = 'Open Training first.'
                    elif path.endswith('redo'): s.redo()
                    elif path.endswith('skip'): s.skip()
                    elif path.endswith('train'): s.start_training()
                    else: s.paused = not s.paused
                else:
                    return self._send(404, {'error': 'not found'})
            except Exception as e:
                import traceback; traceback.print_exc()
                err = f'Couldn’t do that. {e}'
            body = hub.state(); body.update(extra)
            if err: body['error'] = err
            self._send(200 if not err else 409, body)

    return Handler


def serve(hub, port=None):
    """Serve on 127.0.0.1 only: port 8765 if free (so the window's address stays the same), else another."""
    for p in ([port] if port is not None else [8765, 8766, 8767, 0]):
        try:
            httpd = Server(('127.0.0.1', p), None)
            break
        except OSError:
            continue
    httpd.RequestHandlerClass = make_handler(hub, httpd.server_address[1])
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f'http://127.0.0.1:{httpd.server_address[1]}'


# ---------------------------------------------------------------- windows
def open_native(url):
    """A real app window and the floating bar over every app (pywebview). Returns False if it can't run here."""
    try:
        import webview
    except Exception:
        return False
    try:
        hub = webview.create_window('Hush', url + '/', width=1000, height=720, min_size=(720, 520))
        x = y = None
        try:
            sc = webview.screens[0]; x, y = sc.width // 2 - 180, sc.height - 140
        except Exception:
            pass
        # the bar never takes focus: keys and typing stay in the app you're writing in
        bar = webview.create_window('Hush bar', url + '/bar', width=360, height=64, x=x, y=y, frameless=True,
                                    on_top=True, transparent=True, focus=False, resizable=False, easy_drag=False,
                                    shadow=False, background_color='#000000')
        hub.events.closed += lambda: bar.destroy()
        webview.start()
        return True
    except Exception as e:
        print('Native window unavailable, using the browser:', e)
        return False


def open_browser(url):
    """An app-style browser window if Chrome or Edge is installed, else the default browser."""
    candidates = ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'microsoft-edge', 'msedge',
                  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
                  '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge']
    for c in candidates:
        exe = shutil.which(c) or (c if os.path.isfile(c) else None)
        if exe:
            try:
                subprocess.Popen([exe, f'--app={url}/', '--window-size=1000,720'], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
                return
            except Exception:
                pass
    webbrowser.open(url + '/')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = {f: f in argv for f in ('--browser', '--no-window')}
    port = None
    if '--port' in argv:
        i = argv.index('--port'); port = int(argv[i + 1]); del argv[i:i + 2]
    argv = [x for x in argv if x not in flags]
    a = happ.parse_args(argv)
    if not os.path.exists(os.path.join(STATIC, 'index.html')):
        raise SystemExit('The window files are missing (hush/ui/static). Rebuild them: cd ui && npm install && npm run build')
    happ.prepare_keyboard()  # must run here, on the main thread: the app itself is built on a loader thread
    hub = Hub(a)
    httpd, url = serve(hub, port)
    print(f'Hush is at {url}  (only this computer can open it)', flush=True)
    threading.Thread(target=hub.load, daemon=True).start()
    if flags['--no-window']:
        pass
    elif flags['--browser'] or not open_native(url):
        open_browser(url)
    else:
        return  # the native window was closed: quit
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
