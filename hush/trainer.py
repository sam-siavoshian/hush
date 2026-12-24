"""Training mode: mouth the sentence on screen, Hush saves it, shows how the current model read it, and moves on.

Hands-free by default: start mouthing and it records; pause for a moment and it saves and shows the next sentence.
Keys: r = redo the last one, s = skip this sentence for good, space = pause, t = train now, q = quit.
Training runs in the background; when it finishes, the new model is checked on clips it never saw and, if it is
better, used right away.
"""
import os, sys, json, time, threading, subprocess
import cv2

from hush.prompts import PromptBank, key, CALIB_DIR, HOME

GOALS = [30, 60, 100, 200, 400, 800, 1500, 3000]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = os.path.join(HOME, 'training_report.json')


def word_errors(ref, hyp):
    """Word-level edit distance (substitutions + insertions + deletions)."""
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)]


def wrap(text, width, scale, thick=1):
    lines, cur = [], ''
    for w in text.split():
        t = (cur + ' ' + w).strip()
        if cv2.getTextSize(t, 0, scale, thick)[0][0] > width and cur:
            lines.append(cur); cur = w
        else:
            cur = t
    return lines + ([cur] if cur else [])


def ascii_only(s):
    return s.replace('’', "'").replace('—', '-').encode('ascii', 'ignore').decode()


def clip_count():
    if not os.path.isdir(CALIB_DIR):
        return 0
    return sum(f.endswith('.txt') for f in os.listdir(CALIB_DIR))


def load_report():
    try:
        return json.load(open(REPORT))
    except Exception:
        return None


def describe_report(r):
    if not r:
        return 'not trained yet'
    if r.get('heldout'):
        s = f"check on {r['heldout']} unseen clips: original {r['original_wer']:.0%} -> yours {r['new_wer']:.0%} words wrong, same days only"
        return s + ('' if r.get('installed') else ' (kept the previous model)')
    if r.get('mode') == 'voice':
        c = r.get('voice_check') or {}
        return (f"learned from {r.get('from_voice', 0)} voice clips" + (f" and {r['clips']} recorded" if r.get('clips') else '')
                + (f": {c['before']:.0%} -> {c['after']:.0%} words wrong on {c['clips']} unseen voice clips" if c else '')
                + ('' if r.get('installed') else ' (kept the previous model)') + '; silent mouthing is not checked yet')
    if r.get('mode') == 'from_use':
        return (f"learned from {r.get('trained_on', 0)} sentences of normal use {r.get('time', '')}"
                + ('' if r.get('installed') else ' (not installed: it looked broken)') + '; recording 20 sentences helps more')
    return f"trained on {r['clips']} clips {r.get('time', '')} - NOT CHECKED (the check starts at about 60-80 clips)"


def model_options(app, a):
    """The options that make hush.adapt train the models the app runs."""
    flare = getattr(a, 'flare', '')
    if getattr(a, 'three_models', False): return ['--three-models', '--flare', flare]
    # One model in the app: train just that one. But where FLARE only took the second model's place, FLARE must still beat both Hush models.
    single = app.rec.model2 is None and not (flare and getattr(app.rec, 'second_path', ''))
    return ['--single-model'] * single + (['--flare', flare] if flare else [])


class TrainingSession:
    fit_args = []  # extra hush.adapt options (tests use a single quick epoch)

    def __init__(self, app, a):
        self.app, self.a = app, a
        os.makedirs(CALIB_DIR, exist_ok=True)
        self.bank = PromptBank(packs=set(a.packs.split(',')) if a.packs else None)
        self.prompt, self.pack = self.bank.next()
        self.saved = []            # (file key, prompt, pack) recorded this session
        self.read = None           # (prompt, model's reading, word errors, words) for the last clip
        self.right = self.total = 0
        self.last_stop = 0.0; self.paused = False
        self.proc = None; self.train_line = ''
        self.report = load_report()
        st = self.bank.stats()
        print(f"Training mode: {clip_count()} clips so far, {st['prompts']} prompts available "
              f"({st['mine']} of your own), {st['words_mouthed']} of {st['words_in_library']} words mouthed.", flush=True)

    # ---------- recording ----------
    def can_start(self):
        return not self.paused and self.proc is None and self.prompt is not None and time.time() - self.last_stop > 0.8

    def on_stop(self):
        self.last_stop = time.time()

    def on_missed(self):
        """A sentence was mouthed from start to end while can_start() said no (the app retries a refused start for a
        moment, see Hush.step): it was not recorded, and the user is told rather than left to wonder."""
        if self.paused or self.prompt is None:
            return
        self.app.say('Training is running - recording starts again when it is done' if self.proc is not None
                     else 'That one was not recorded - mouth the sentence again', 5)

    def on_clip(self, crops):
        """Worker thread: a recording of the current prompt is ready."""
        from hush.app import save_training_pair
        app, prompt, pack = self.app, self.prompt, self.pack
        if prompt is None:
            return
        words = len(key(prompt).split()); secs = len(crops) / 25.0
        if secs < max(0.8, words / 5.0):
            app.status = 'ready'; app.say('Too short for that sentence - mouth all of it, at a natural pace'); return
        if secs > 3.0 + 1.5 * words:
            app.status = 'ready'; app.say('That took much longer than the sentence - try it again in one go'); return
        k = save_training_pair(crops, prompt, 'cal')
        self.bank.mark_done(prompt); self.saved.append((k, prompt, pack))
        self.prompt, self.pack = self.bank.next()
        n = clip_count()
        app.status = f'saved ({n} clips)'
        if n in GOALS:
            app.say(f'{n} clips - press t to train on them now (or keep going)', 6)
        try:  # how does the current model read it? Wrong readings are the clips that teach it the most.
            nb = app.rec(crops, nbest=1)
            hyp = key(nb[0]['text']) if nb else ''
            errs = word_errors(key(prompt), hyp)
            self.read = (prompt, hyp, errs, words)
            print(f'saved #{n}: "{prompt}"  model read: "{hyp.lower()}" ({errs}/{words} words off)', flush=True)
            self.right += max(0, words - errs); self.total += words
        except Exception as e:
            print('could not check the clip:', e)

    def redo(self):
        if not self.saved:
            return
        k, prompt, pack = self.saved.pop()
        for ext in ('.npy', '.txt'):
            try: os.remove(os.path.join(CALIB_DIR, k + ext))
            except OSError: pass
        self.bank.done.discard(key(prompt))
        if self.read and self.read[0] == prompt:
            r = self.read; self.right -= max(0, r[3] - r[2]); self.total -= r[3]; self.read = None
        self.prompt, self.pack = prompt, pack
        self.app.status = 'redo: mouth it again'

    def skip(self):
        if self.prompt:
            self.bank.skip(self.prompt)
        self.prompt, self.pack = self.bank.next()

    # ---------- training ----------
    def start_training(self):
        if self.proc is not None:
            self.app.say('Already training'); return
        n = clip_count()
        if n < 10:
            self.app.say(f'Record at least 10 clips first (30+ to see a real gain); you have {n}'); return
        cmd = [sys.executable, '-u', '-m', 'hush.adapt'] + self.fit_args
        cmd += model_options(self.app, self.a)
        if self.a.adapter:
            cmd += ['--out', self.a.adapter]
        env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''))
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.train_line = f'training on {n} clips ...'
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        installed = False
        for line in self.proc.stdout:
            line = line.strip()
            if not line or 'Warning' in line or line.startswith(('warnings.', '  tot', 'Consider')):
                continue
            print('[train]', line, flush=True)
            self.train_line = line[:90]
            installed |= line.startswith('INSTALLED')
        code = self.proc.wait(); self.proc = None
        self.report = load_report()
        if code != 0:
            self.train_line = ''; self.app.say('Training failed - see the terminal', 6); return
        if installed:
            path = self.a.adapter or os.path.join(HOME, 'adapter.pt')
            with self.app.lock:
                ok = self.app.rec.load_adapter(path)
            self.app.say('Your new model is active. ' + describe_report(self.report) if ok else 'Could not load the new model', 8)
        else:
            self.app.say('Kept your previous model: the new one was not better on unseen clips. Record more!', 8)
        self.train_line = ''

    # ---------- UI ----------
    def on_key(self, k):
        if k == ord('r'): self.redo()
        elif k == ord('s'): self.skip()
        elif k == ord('t'): self.start_training()
        elif k == ord(' ') and self.app.act is not None:
            self.paused = not self.paused; self.app.status = 'paused (space to resume)' if self.paused else 'ready'
        else:
            return False
        return True

    def draw(self, frame):
        h, w = frame.shape[:2]
        n = clip_count(); goal = next((g for g in GOALS if g > n), GOALS[-1])
        top = h - 200
        overlay = frame[top:].copy(); overlay[:] = (overlay * 0.25).astype(overlay.dtype); frame[top:] = overlay
        y = top + 24
        how = 'just mouth it' if self.app.act is not None else 'hold the key and mouth it'
        cv2.putText(frame, f'[{self.pack}]  Mouth this sentence ({how}):', (12, y), 0, 0.5, (180, 220, 255), 1)
        if self.prompt is None:
            lines = ['You have recorded every prompt! Add your own: python -m hush.train --import FILE']
        else:
            lines = wrap(ascii_only(self.prompt), w - 24, 0.85, 2)[:3]
        for line in lines:
            y += 32; cv2.putText(frame, line, (12, y), 0, 0.85, (255, 255, 255), 2)
        y = h - 70
        if self.read:
            p, hyp, errs, words = self.read
            col = (80, 220, 80) if errs == 0 else (0, 200, 255)
            msg = 'Model read the last one right' if errs == 0 else f'Model read the last one as: "{hyp}" ({errs} of {words} words off)'
            cv2.putText(frame, ascii_only(msg)[:110], (12, y), 0, 0.5, col, 1)
        y += 22
        acc = f'   |   this session: {len(self.saved)} clips, model got {self.right / self.total:.0%} of words' if self.total else ''
        cv2.putText(frame, f'{n} clips (next goal {goal}){acc}', (12, y), 0, 0.5, (255, 255, 255), 1)
        bar_w = w - 24; filled = int(bar_w * min(1.0, n / goal))
        cv2.rectangle(frame, (12, y + 6), (12 + bar_w, y + 12), (90, 90, 90), -1)
        cv2.rectangle(frame, (12, y + 6), (12 + filled, y + 12), (80, 220, 80), -1)
        keys = 'r redo   s skip   t train now   q quit' + ('   space pause' if self.app.act is not None else '')
        cv2.putText(frame, keys, (12, h - 12), 0, 0.5, (180, 220, 255), 1)
        status = self.train_line or ('model: ' + describe_report(self.report))
        cv2.putText(frame, ascii_only(status)[:100], (12, 120), 0, 0.5, (255, 220, 120), 1)
