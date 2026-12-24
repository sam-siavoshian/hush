"""Voice training (opt-in, experimental): talk aloud with the camera on, and every sentence becomes a training clip.

  python -m hush.train --voice            # talk aloud, one sentence at a time; r = drop the last one, t = train now
  python -m hush.train --voice --video me.mp4   # the same from a video of yourself talking (its sound is read in memory)
  python -m hush.train --voice --list     # every voice clip kept, with the text that was heard
  python -m hush.train --voice --drop voice_1766400000000 [...]   # delete clips whose text is wrong
  python -m hush.train --voice --forget   # delete all voice clips and the opt-in

A recorded training sentence costs a prompt to read. A sentence said aloud costs nothing: a speech recognizer running
on this computer (Whisper, openai/whisper-base.en) writes its text from the microphone, so reading anything aloud for
ten minutes gives a couple of hundred labelled lip clips. Training (hush.adapt) learns from the voice clips first and
from your recorded silent sentences alone afterwards.

Measured on six MEAD speakers reading aloud (docs/research/voice_labels.md); the numbers are in the README. The limit
of that measurement: its test clips are voiced too. It shows that voice clips teach Hush your face and camera; it
does not show how much of that carries over to silent mouthing. So the recorded silent sentences stay the last
training stage and, when there are enough of them, the before/after check still decides on silent clips.

Privacy, by construction:
  * off unless you start it with --voice and answer yes once;
  * the microphone is open only while this mode runs; sound is held in memory (the last two minutes), handed to the
    recognizer, and dropped. No sound is ever written to disk, and nothing leaves this computer;
  * what is kept, in ~/.hush/voice, is what training mode keeps: the mouth crops (96x96 grey, no sound, no face) and
    the sentence text, which you see as it is heard and can drop.
Needs two optional packages: pip install sounddevice transformers (Linux also needs the PortAudio library, e.g.
apt install libportaudio2). The recognizer (290 MB) is downloaded from huggingface.co the first time.
"""
import os, re, sys, glob, time, threading, collections, subprocess
import numpy as np
import cv2

from hush.prompts import HOME
from hush.trainer import TrainingSession, ROOT, clip_count, load_report, describe_report, model_options, wrap, ascii_only
from hush.webcam_base import save_personal

VOICE_DIR = os.path.join(HOME, 'voice')
CONSENT = os.path.join(VOICE_DIR, 'opted_in.txt')
WHISPER = 'openai/whisper-base.en'
RATE = 16000
KEEP_S = 120.0        # sound held in memory, seconds
PAD_S = 0.35          # sound taken before and after the lips' take: the voice starts and ends a little outside it
MAX_FRAMES = 250      # 10 s: one sentence per clip; longer takes are not kept
MIN_WORDS = 3
MIN_CONF = -1.0       # the recognizer's average log-probability per token; below this the text is mostly wrong. Stricter (-0.6) lost more than it saved in the one test (voice_labels.md)
VOICE_MIN = 50        # voice clips that are enough to train on with fewer than 10 recorded clips (measured: about as good as 20 recorded)
VOICE_GOAL = 150      # what the window asks for: the number that beat 20 recorded clips in the measurement
VOICE_MAX = 300       # newest voice clips used by one training run (bounds its time; 300 were no better than 150 where tried)
SILENCE_RMS = 0.003   # quieter than this: nothing was said aloud (or the microphone is off)

SMALL_NUMBERS = 'zero one two three four five six seven eight nine ten eleven twelve'.split()

ABOUT = """Voice training is experimental and off by default. If you turn it on:
  - you talk ALOUD with the camera on, one sentence at a time, and Hush learns your lips from it;
  - the microphone is used only while voice training runs. Its sound stays in memory, is turned into text on this
    computer by a local speech recognizer, and is then dropped. Sound is never saved and nothing is sent anywhere;
  - Hush keeps only the mouth crops and the text of each sentence, in {dir}. You see each text as it is
    heard and can drop it (r), and `python -m hush.train --voice --forget` deletes everything again;
  - the first run downloads the recognizer ({model}, about 290 MB) from huggingface.co.
"""


def clean(text):
    """The recognizer's text -> a training label, or (None, why). Numbers and symbols are written differently from
    how they are said ("25", "$"): 0 to 12 standing alone are spelled out, any other such sentence is skipped rather
    than taught wrong."""
    from hush.adapt import normalize_text
    text = re.sub(r'(?<![\w.,:$])(\d|1[0-2])(?![\w:%]|[.,]\d)', lambda m: SMALL_NUMBERS[int(m.group(1))], text)   # "by 8" is said "by eight"
    if re.search(r'[0-9$%&@#+=/\\]', text):
        return None, 'it has a number or symbol'
    if re.search(r'[\[\(].*[\]\)]', text):   # "[BLANK_AUDIO]", "(music)": the recognizer heard no speech
        return None, 'no speech was heard'
    t = normalize_text(text)
    if len(t.split()) < MIN_WORDS:
        return None, 'it is too short'
    return t, ''


def plausible(n_words, secs):
    """Lips and text must fit: people say about 1 to 5 words a second. A long take with two words of text (the
    recognizer missed most of it) or a short one with twenty (it heard someone else) would teach the wrong thing."""
    return 0.8 <= n_words / max(secs, 0.1) <= 6.0


class Microphone:
    """The last KEEP_S seconds of microphone sound, in memory only, on the camera's clock (time.monotonic)."""

    def __init__(self, device=None):
        import sounddevice as sd   # optional dependency
        self.blocks = collections.deque(); self.lock = threading.Lock(); self.secs = 0.0
        self.stream = sd.InputStream(samplerate=RATE, channels=1, dtype='float32', device=device, callback=self._on_audio)
        self.stream.start()

    def _on_audio(self, indata, frames, t, status):
        self.push(time.monotonic(), indata[:, 0].copy())

    def push(self, t_end, samples):
        with self.lock:
            self.blocks.append((t_end, samples)); self.secs += len(samples) / RATE
            while self.secs > KEEP_S and len(self.blocks) > 1:
                self.secs -= len(self.blocks.popleft()[1]) / RATE

    def cut(self, t0, t1):
        """Samples heard between two camera times (None if the microphone has nothing from then)."""
        with self.lock:
            blocks = [(t, s) for t, s in self.blocks if t > t0 and t - len(s) / RATE < t1]
        out = []
        for t, s in blocks:
            a = max(0, int(round((t0 - (t - len(s) / RATE)) * RATE))); b = len(s) - max(0, int(round((t - t1) * RATE)))
            out.append(s[a:b])
        return np.concatenate(out) if out else None

    def close(self):
        try:
            self.stream.stop(); self.stream.close()
        except Exception:
            pass
        with self.lock:
            self.blocks.clear(); self.secs = 0.0


class VideoSound:
    """The sound track of a video file (python -m hush.train --voice --video FILE), read into memory with ffmpeg
    and cut by the file's own clock: train from a recording of yourself talking. Nothing is written."""

    def __init__(self, path, t0):
        raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-ac', '1', '-ar', str(RATE), '-f', 's16le', '-'],
                             capture_output=True, check=True).stdout
        self.samples, self.t0 = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0, t0

    def cut(self, t0, t1):
        a, b = max(0, int((t0 - self.t0) * RATE)), max(0, int((t1 - self.t0) * RATE))
        return self.samples[a:b].copy() if b > a else None

    def close(self):
        self.samples = None


class Transcriber:
    """Whisper on this computer: (samples at 16 kHz) -> (text, confidence). Loaded on first use."""

    def __init__(self, model=WHISPER):
        self.name, self.model, self.proc = model, None, None

    def load(self):
        if self.model is None:
            from transformers import WhisperProcessor, WhisperForConditionalGeneration   # optional dependency
            self.proc = WhisperProcessor.from_pretrained(self.name)
            self.model = WhisperForConditionalGeneration.from_pretrained(self.name).eval()
        return self

    def __call__(self, samples):
        import torch
        self.load()
        with torch.no_grad():
            feats = self.proc(samples, sampling_rate=RATE, return_tensors='pt').input_features
            out = self.model.generate(feats, max_new_tokens=100, num_beams=1, do_sample=False,
                                      return_dict_in_generate=True, output_scores=True)
            sc = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
        n0 = out.sequences.shape[1] - len(sc)
        pad = self.model.generation_config.pad_token_id
        keep = [float(s) for t, s in zip(out.sequences[0, n0:].tolist(), sc) if t != pad and torch.isfinite(s)]
        return self.proc.decode(out.sequences[0], skip_special_tokens=True).strip(), float(np.mean(keep)) if keep else -9.0


def voice_count(folder=None):
    return len(glob.glob(os.path.join(folder or VOICE_DIR, 'voice_*.txt')))


def save(crops, text, folder=None):
    """Keep one clip: mouth crops and text, nothing else. Returns its key."""
    folder = folder or VOICE_DIR
    os.makedirs(folder, exist_ok=True)
    k = f'voice_{int(time.time() * 1000)}'
    while os.path.exists(os.path.join(folder, k + '.txt')):
        k += '0'
    np.save(os.path.join(folder, k + '.npy'), crops)
    with open(os.path.join(folder, k + '.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    return k


def forget(key, folder=None):
    for ext in ('.npy', '.txt'):
        try:
            os.remove(os.path.join(folder or VOICE_DIR, key + ext))
        except OSError:
            pass


def training_clips(folder=None, limit=VOICE_MAX):
    """(name, crops, text) of the newest `limit` voice clips, for hush.adapt."""
    from hush.adapt import load_pairs
    folder = folder or VOICE_DIR
    named = load_pairs(folder, with_names=True) if os.path.isdir(folder) else []
    return [p for p in named if p[0].startswith('voice_')][-limit:]


class VoiceSession(TrainingSession):
    """Training mode without prompts: each sentence said aloud is cut by the lips (as in hands-free use), its sound
    is transcribed and dropped, and the mouth crops are kept with the text that was heard."""

    def __init__(self, app, a, mic=None, transcriber=None):
        self.app, self.a = app, a
        self.mic = mic if mic is not None else Microphone()
        self.transcriber = transcriber if transcriber is not None else Transcriber()
        self.prompt, self.pack = '', 'voice'
        self.saved = []; self.read = None; self.heard = ''; self.kept = True
        self.last_stop = 0.0; self.paused = False; self.proc = None; self.train_line = ''
        self.report = load_report()
        self.span = None
        # the take's time span is needed to cut the sound; the app hands a session only the crops, so note the span
        # where the crops are made (same worker thread, just before on_clip)
        inner = app._crops

        def crops_with_span(frames):
            self.span = (frames[0][0], frames[-1][0]) if len(frames) else None
            return inner(frames)
        app._crops = crops_with_span
        print(f'Voice training: {voice_count()} voice clips so far. Talk aloud, one sentence at a time, and pause '
              f'between sentences. Sound is never saved.', flush=True)

    def can_start(self):
        return not self.paused and self.proc is None and time.time() - self.last_stop > 0.3

    def on_missed(self):
        if not self.paused:
            self.app.say('Training is running - recording starts again when it is done' if self.proc is not None
                         else 'That one was not recorded - say it again', 5)

    def on_clip(self, crops):
        """Worker thread: the lips of one sentence are ready; hear what was said, keep crops + text."""
        app, span = self.app, self.span
        self.span = None
        app.status = 'ready'
        if span is None:
            return
        if len(crops) > MAX_FRAMES:
            self._skip('Too long - one sentence at a time, with a pause in between'); return
        sound = self.mic.cut(span[0] - PAD_S, span[1] + PAD_S)
        if sound is None or len(sound) < 0.5 * RATE:
            self._skip('No sound from the microphone for that sentence'); return
        if float(np.sqrt(np.mean(sound ** 2))) < SILENCE_RMS:
            self._skip('Heard nothing - talk aloud here (silent sentences: python -m hush.train)'); return
        try:
            text, conf = self.transcriber(sound)
        finally:
            del sound   # the sound is gone as soon as it has been read
        label, why = clean(text)
        if label is None:
            self._skip(f'Not kept: {why}', text); return
        if conf < MIN_CONF:
            self._skip('Not kept: not sure what was said', text); return
        if not plausible(len(label.split()), len(crops) / 25.0):
            self._skip('Not kept: the text does not fit the length of the take', text); return
        k = save(crops, label)
        self.saved.append(k); self.heard, self.kept = label, True
        n = voice_count()
        app.status = f'kept ({n} voice clips)'
        print(f'kept #{n}: "{label.lower()}"', flush=True)

    def _skip(self, msg, text=''):
        self.heard, self.kept = text, False
        self.app.say(msg, 4)

    def redo(self):
        """Drop the last kept clip (its text was wrong)."""
        if not self.saved:
            return
        forget(self.saved.pop())
        self.heard, self.kept = '', True
        self.app.status = 'dropped the last one'

    def skip(self):
        pass

    def start_training(self):
        if self.proc is not None:
            self.app.say('Already training'); return
        n, v = clip_count(), voice_count()
        if n < 10 and v < VOICE_MIN:
            self.app.say(f'Say at least {VOICE_MIN} sentences first (you have {v}), or record 10 silent ones'); return
        cmd = [sys.executable, '-u', '-m', 'hush.adapt'] + self.fit_args
        cmd += model_options(self.app, self.a)
        if self.a.adapter:
            cmd += ['--out', self.a.adapter]
        env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''))
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.train_line = f'training on {min(v, VOICE_MAX)} voice clips and {n} recorded clips ...'
        threading.Thread(target=self._watch, daemon=True).start()

    def on_key(self, k):
        if k == ord('s'):
            return True
        return super().on_key(k)

    def close(self):
        self.mic.close()

    def draw(self, frame):
        h, w = frame.shape[:2]
        top = h - 170
        overlay = frame[top:].copy(); overlay[:] = (overlay * 0.25).astype(overlay.dtype); frame[top:] = overlay
        y = top + 26
        cv2.putText(frame, 'VOICE TRAINING: talk ALOUD, one sentence at a time, pause between sentences', (12, y), 0, 0.55, (80, 220, 80), 2)
        y += 24
        cv2.putText(frame, 'Read anything aloud or just talk. Sound is turned into text here and never saved.', (12, y), 0, 0.5, (180, 220, 255), 1)
        if self.heard:
            y += 30
            head = 'Heard and kept: ' if self.kept else 'Heard, not kept: '
            for line in wrap(ascii_only(head + self.heard.lower()), w - 24, 0.6, 1)[:2]:
                cv2.putText(frame, line, (12, y), 0, 0.6, (255, 255, 255) if self.kept else (0, 200, 255), 1); y += 24
        cv2.putText(frame, f'{voice_count()} voice clips (aim for {VOICE_GOAL}; {VOICE_MIN} is the least to train on)', (12, h - 38), 0, 0.5, (255, 255, 255), 1)
        keys = 'r drop the last one (wrong text)   t train now   q quit' + ('   space pause' if self.app.act is not None else '')
        cv2.putText(frame, keys, (12, h - 12), 0, 0.5, (180, 220, 255), 1)
        status = self.train_line or ('model: ' + describe_report(self.report))
        cv2.putText(frame, ascii_only(status)[:100], (12, 120), 0, 0.5, (255, 220, 120), 1)


# ---------------------------------------------------------------- command line
def opted_in():
    return os.path.exists(CONSENT)


def ask_opt_in(ask=input):
    if opted_in():
        return True
    print(ABOUT.format(dir=VOICE_DIR, model=WHISPER))
    try:
        answer = ask('Turn voice training on? Type yes: ')
    except EOFError:
        answer = ''
    if answer.strip().lower() != 'yes':
        print('Voice training stays off.'); return False
    os.makedirs(VOICE_DIR, exist_ok=True)
    with open(CONSENT, 'w') as f:
        f.write(f'voice training turned on {time.strftime("%Y-%m-%d %H:%M")}\n')
    return True


def missing_packages():
    out = []
    try:
        import sounddevice  # noqa: F401
    except ImportError:
        out.append('sounddevice (pip install sounddevice)')
    except OSError:
        out.append('the PortAudio library for sounddevice (Linux: apt install libportaudio2)')
    try:
        import transformers  # noqa: F401
    except ImportError:
        out.append('transformers (pip install transformers)')
    return out


def list_clips():
    files = sorted(glob.glob(os.path.join(VOICE_DIR, 'voice_*.txt')))
    for f in files:
        print(os.path.basename(f)[:-4], '|', open(f, encoding='utf-8').read().strip().lower())
    print(f'{len(files)} voice clips in {VOICE_DIR}. Drop wrong ones: python -m hush.train --voice --drop NAME [NAME ...]')


def forget_all():
    n = 0
    for f in glob.glob(os.path.join(VOICE_DIR, 'voice_*')):
        os.remove(f); n += 1
    if os.path.exists(CONSENT):
        os.remove(CONSENT)
    print(f'Deleted {n // 2} voice clips; voice training is off again. (A personal model already trained on them is '
          f'not changed: retrain with python -m hush.train --fit, or delete ~/.hush/adapter.pt.)')


def main(rest):
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--list', action='store_true'); ap.add_argument('--drop', nargs='+', default=[]); ap.add_argument('--forget', action='store_true')
    v, rest = ap.parse_known_args(rest)
    if v.list:
        return list_clips()
    if v.forget:
        return forget_all()
    if v.drop:
        for k in v.drop:
            forget(k)
        print(f'{voice_count()} voice clips left'); return
    need = missing_packages()
    if '--video' in rest:   # a video file brings its own sound: no microphone needed
        need = [n for n in need if 'sounddevice' not in n]
    if need:
        raise SystemExit('Voice training needs: ' + '; '.join(need))
    if not ask_opt_in():
        return
    from hush import app
    app.prepare_keyboard()
    a = app.parse_args(['--train'] + rest)
    print(f'Loading the speech recognizer ({WHISPER}; the first time it is downloaded, about 290 MB) ...', flush=True)
    transcriber = Transcriber().load()
    h = app.Hush(a)
    h.train = VoiceSession(h, a, mic=VideoSound(a.video, h.cam.t0) if a.video else None, transcriber=transcriber)
    try:
        h.run()
    finally:
        h.train.close()


# ---------------------------------------------------------------- training (called by hush.adapt)
def fit_with_voice(a, named, voice_named, report_path):
    """Train when voice clips exist and the usual before/after check on recorded clips cannot run (fewer than 6
    recorded clips set aside): voice clips first, then the recorded silent clips alone, if there are any.
    The check here is on voice clips that were set aside (about 1 in 10, at least 6), so it shows that the model
    reads your voiced sentences better, with labels that are themselves partly wrong. It cannot show the effect on silent
    mouthing; record 60+ silent sentences and the usual check on those takes over."""
    import json, torch
    from hush import adapt as A
    held_names = {n for n, _, _ in voice_named if A.is_heldout(n)}
    if len(held_names) < 6:
        rest = sorted(n for n, _, _ in voice_named if n not in held_names)
        held_names |= set(rest[-(6 - len(held_names)):])
    held = [(c, t) for n, c, t in voice_named if n in held_names]
    voiced = [(c, t) for n, c, t in voice_named if n not in held_names]
    recorded = [(c, t) for _, c, t in named]
    print(f'{len(voiced)} voice clips (text heard by the speech recognizer), trained on first'
          + (f'; then your {len(recorded)} recorded clips alone' if recorded else '') + f'; {a.device}', flush=True)
    rec = A.training_recognizer(a)
    report = dict(time=time.strftime('%Y-%m-%d %H:%M'), clips=len(named), trained_on=len(recorded) + len(voiced), heldout=0,
                  heldout_rule=A.HELDOUT_RULE, models=len(rec.models()) + (rec.flare is not None), from_voice=len(voice_named), mode='voice')
    print(f'checking on {len(held)} voice clips that are not trained on ...', flush=True)
    before = A.word_error(rec, held)
    t0 = time.time()
    fit = dict(lr=a.lr, mode=a.mode, l2sp=a.l2sp, strong=a.strong_aug)
    stages = dict(pairs=recorded, first=voiced, epochs=a.epochs or None) if recorded else dict(pairs=voiced, epochs=a.epochs or 5)
    pairs, first, fit = stages['pairs'], stages.get('first'), dict(fit, epochs=stages['epochs'])
    all_three = getattr(a, 'three_models', False)
    if all_three:
        from hush import three
        rec = None; sd, rec, res = three.train(a, pairs, first, fit, lambda r: A.word_error(r, held))
        name, sd, why = three.keep(sd, res, 'set-aside voice clips'); report['compared'] = res
        if name == 'both': rec = None; return A.leave_flare_out(a, why, report_path, have=sd)
        if name == 'pair': report.update(models=2, second_out=why); print(f'The second model stays out of your personal model: {why}', flush=True)
    else:
        sd = A.train_models(a, rec, pairs, first, fit, have=getattr(a, 'have', None))
    report['minutes'] = round((time.time() - t0) / 60, 1)
    after = res[name] if all_three else A.word_error(rec, held)
    if not all_three and rec.flare is not None:      # FLARE votes only if it beats both trained Hush models, as in hush.adapt
        rec = None
        alone, parts = A.without_flare(a, sd, held, pairs, first, fit); report['without_flare'] = round(alone, 4)
        if after > alone:
            why = f'on your set-aside voice clips Hush without it reads you better ({alone:.1%} of words wrong against {after:.1%}). Training again with more clips may change that'
            return A.leave_flare_out(a, why, report_path, have=parts)
    report['voice_check'] = dict(clips=len(held), before=round(before, 4), after=round(after, 4))
    install = report['installed'] = bool(a.force or after <= before + 0.005)
    print(f'  on {len(held)} unseen voice clips: {before:.1%} -> {after:.1%} of words wrong (said aloud; silent '
          f'mouthing is not checked until you have 60+ recorded clips)', flush=True)
    if install:
        tmp = a.out + '.tmp'
        save_personal(sd, tmp); os.replace(tmp, a.out)
        print('INSTALLED', a.out, flush=True)
    else:
        print('NOT INSTALLED: the new model was not better on unseen voice clips, so nothing changes (--force installs it anyway).', flush=True)
    tmp = report_path + '.tmp'
    json.dump(report, open(tmp, 'w'), indent=1); os.replace(tmp, report_path)
