"""Hush: type by silently mouthing words.

Hold the talk key (default: right Alt / right Option), mouth a sentence, release. Text is typed at your cursor.
  python -m hush.app                 # push-to-talk
  python -m hush.app --handsfree     # starts/stops automatically when your lips move
  python -m hush.train               # training mode: mouth the sentences shown, then press t to train

Keys in the preview window:
  1-3     replace the last sentence with that alternative (also teaches Hush: saved as training data)
  t       teach: type the right sentence in the terminal; it replaces the last one and is saved for training
  Tab     fix one word: select the next word Hush doubts (underlined)    , .  select the word to the left / right
          x = that word's next other guess    e = type the word (Enter = done, Esc = cancel)
          (only what changes is retyped; the fixed sentence is saved as training data, like 1-3 and t)
  Enter   type a sentence Hush was unsure about (shown as "Not sure")      Esc  drop it
          (it waits until you do one of these, also while later sentences are typed)
  Space   start/stop recording (if the hotkey does not work)    c  copy-only mode    q  quit
Training mode (python -m hush.train): r = redo the last sentence, s = skip it, t = train now, space = pause.
"""
import os, sys, time, json, queue, argparse, threading
import numpy as np
import cv2
import torch

from hush.capture import Camera, VideoFileCamera
from hush.landmarks import FaceLandmarks68
from hush.roi import capture_fps, mouth_crops, resample_to_25fps, steady_fps
from hush.recognizer import LET_FLARE_LEARN, Recognizer
from hush.segmenter import MouthActivity
from hush.llm import to_sentence_case
from hush import quality, wordnet

HOME = os.path.expanduser('~/.hush')
CALIB_DIR = os.path.join(HOME, 'calib')

# Where a take is cut matters as much as the model (docs/research/boundaries.md): the lips start a sentence about
# 0.3 s before its first sound and finish about 0.3 s after its last, and a take cut right at the sound read 3-4
# times as many words wrong as one with 0.3 s to spare on each side. Extra still video beyond that did no harm.
PRE_ROLL = 9        # push-to-talk: camera frames kept from before the key press (0.3 s at 30 fps)
PRE_ROLL_HF = 18    # hands-free: frames kept from before the first lip movement that was noticed
POST_ROLL_S = 0.23  # push-to-talk: seconds recorded after the key is let go (people let go on the last syllable)
TAIL_S = 0.3        # hands-free: seconds kept after the last lip movement; the rest of the wait is not read
HELD_S = 2.5        # training mode: how much video of a sentence whose start was refused is held for a later start


SLOW_READ_S = 3.0  # a sentence that takes longer prints where the time went


def slow_report(video, waited, rebuilt, crops, took, cores, stages):
    """One line that tells why a reading was slow. No text and nothing personal, so it can be pasted into a bug report.
    cores: processor time over clock time of the whole app; load: programs wanting a core, against the cores there are."""
    import sys
    try: load = f'load {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores'
    except (AttributeError, OSError): load = f'{os.cpu_count()} cores'
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6)
        load += f', memory peak {peak:.1f} GB'
    except ImportError: pass
    return (f'Slow reading ({video:.1f}s of video in {took:.1f}s): queued {waited:.1f}s, new vocabulary {rebuilt:.1f}s, crops {crops:.1f}s; '
            + ' | '.join(stages) + f'; app used {cores:.1f} cores, {load}')


class Take(list):
    """A take's frames, as queued for decoding, with .stream: what hush/stream.py read during the take."""
    stream = None


def best_device():
    if torch.cuda.is_available(): return 'cuda'
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available(): return 'mps'
    return 'cpu'


def finish(text):
    text = text.strip()
    return text + ('' if not text or text[-1] in '.?!' else '.')


def save_training_pair(crops, text, prefix):
    """Store a clip + its true text where hush.adapt will find it."""
    os.makedirs(CALIB_DIR, exist_ok=True)
    k = f'{prefix}_{int(time.time() * 1000)}'
    np.save(os.path.join(CALIB_DIR, k + '.npy'), crops)
    with open(os.path.join(CALIB_DIR, k + '.txt'), 'w') as f:
        f.write(text.strip().rstrip('.?!'))
    return k


def prepare_keyboard():
    """Call once on the main thread, before any pynput Controller or Listener exists.

    On macOS, pynput reads the keyboard layout (TSMGetInputSourceProperty) each time a Controller is made and
    each time a Listener starts, on whatever thread that happens. Recent macOS versions stop the whole process
    when that is done off the main thread. Read the layout once here, and give pynput that copy from then on.
    """
    if sys.platform != 'darwin':
        return
    try:
        import contextlib
        from pynput._util import darwin as util
        from pynput.keyboard import _darwin as kb
        with util.keycode_context() as ctx:
            ctx = tuple(ctx)

        @contextlib.contextmanager
        def cached():
            yield ctx
        util.keycode_context = cached
        kb.keycode_context = cached
        # Each Listener checks this when it starts. PyObjC looks such names up lazily, and two listeners
        # starting at once can race on that lookup (KeyError: 'AXIsProcessTrusted'). Look it up now, once.
        util.HIServices.AXIsProcessTrusted
    except Exception as e:  # pynput missing or changed: typing falls back to the clipboard as before
        print('Keyboard setup skipped:', e)


class Typist:
    """Types text into the focused window (pynput), or copies to clipboard as a fallback."""
    def __init__(self, copy_only=False):
        self.copy_only = copy_only
        try:
            from pynput import keyboard
            self.kb = keyboard.Controller(); self.Key = keyboard.Key
        except Exception:
            self.kb = None
        self.last_len = 0

    def type(self, text):
        if self.copy_only or self.kb is None:
            try:
                import pyperclip; pyperclip.copy(text)
            except Exception:
                print('(clipboard unavailable)')
            self.last_len = 0
            return
        self.kb.type(text); self.last_len = len(text)

    def replace_last(self, text):
        if self.kb is not None and not self.copy_only:
            for _ in range(self.last_len):
                self.kb.press(self.Key.backspace); self.kb.release(self.Key.backspace)
        self.type(text)

    def replace_tail(self, old, new):
        """Change the text typed last from old to new and touch only what differs: the start they share stays, the
        rest is deleted and typed again (a key press can only delete from the end). Fixing one word of a sentence
        retypes from that word on, not the whole sentence."""
        if self.kb is None or self.copy_only or self.last_len != len(old):
            self.replace_last(new); return
        keep = 0
        while keep < min(len(old), len(new)) and old[keep] == new[keep]:
            keep += 1
        for _ in range(len(old) - keep):
            self.kb.press(self.Key.backspace); self.kb.release(self.Key.backspace)
        if new[keep:]:
            self.kb.type(new[keep:])
        self.last_len = len(new)


REPEAT_S = 60         # --repeats: a sentence mouthed later than this after the last one is a new one
CONTEXT_GAP_S = 600  # a pause this long (seconds) between sentences ends their use as context


class Reread:
    """A job for the worker: read the rest of this sentence again (its words up to the last fix are settled)."""
    def __init__(self, target): self.target = target


class Hush:
    streamer = None  # hush/stream.py: reads each take while it is recorded (None: --no-stream, training)
    choosing = 0.0   # until this time the user is choosing a word in the app window: nothing on the screen may change
    take = None      # the current take's TakeStream
    held = None      # training mode: the frames since a start that was refused (see step); [] once given up on
    typing = None    # the preview window: the letters typed so far for the selected word (e), None when not typing

    def __init__(self, a):
        self.a = a
        os.makedirs(HOME, exist_ok=True)
        dev = a.device or best_device()
        if dev == 'mps' and not a.device:
            # One short sentence at a time is faster and steadier on the CPU: the Mac GPU rebuilds its kernels for
            # each new clip length, and every sentence has a new length. Training still uses the GPU.
            dev = 'cpu'
        adapter = a.adapter or os.path.join(HOME, 'adapter.pt')
        print(f'Loading lip-reading model on {dev} ...')
        from hush.bias import load_words, VOCAB_FILE
        self.vocab_file = a.vocab or VOCAB_FILE; self.vocab_dirty = False
        words = load_words(self.vocab_file)
        from hush.bias import written_forms
        self.forms = written_forms(words)  # DB stays DB, OAuth stays OAuth when typed
        from hush.ensemble import SECOND_MODEL
        from hush.webcam_base import shipped
        second = SECOND_MODEL if a.ensemble else None
        if a.ensemble and not os.path.exists(SECOND_MODEL):
            print('Tip: ./setup_hush.sh downloads a second model; with both voting, about 6% fewer words come out wrong.')
        q8 = self._fast_settings(dev)
        # FLARE takes the second model's place, unless there is a personal model that was trained without it
        voter, three = None, getattr(a, 'three_models', False)
        if three and not os.path.exists(SECOND_MODEL):
            print('--three-models needs the second model (./setup_hush.sh downloads it): the main model and FLARE read without it'); three = a.three_models = False
        if three:  # the second model stays beside FLARE, if the personal model and the memory allow it (hush/three.py)
            from hush.flare_vote import open_voter
            from hush.three import plan
            both, flare, why = plan(adapter)
            if why: print(why)
            voter = open_voter(a.flare, q8) if flare else None
            second = SECOND_MODEL if both or voter is None else None
        elif a.flare and knows_flare(adapter):
            from hush.flare_vote import open_voter
            voter = open_voter(a.flare, q8)
        elif a.flare:
            print(f'--flare waits, and Hush reads with its own trained models: {why_no_flare(adapter)}')
        if voter is not None and not three:
            second = None
        self.rec = Recognizer(device=dev, beam=a.beam, vocabulary=words, vocab_weight=a.vocab_weight, second_model=second, quantize=q8, flare=voter,
                              base_adapter=shipped())
        self.rec.flare_path = a.flare
        if (voter is not None or three) and a.ensemble and os.path.exists(SECOND_MODEL): self.rec.second_path = SECOND_MODEL
        if os.path.exists(adapter):
            self.rec.load_adapter(adapter)
        self.rec.three = three      # from here on: a personal model trained while the app runs may bring the second model in
        # For speed, both checked in docs/research/r6_speed.md: sentences more than 8 points below the best one are not
        # followed to their end (the best one, and the words marked as doubtful, stay the same), and where 8-bit decoders are the
        # faster ones here, the conformer layers get 8-bit weights too (no more words wrong on 146 unseen clips).
        self.rec.depth, self.rec.small_conformers = 8.0, True
        if not getattr(a, 'no_accel', False):
            # run the video encoders with the engine hush.accel_bench found fastest here, if it ran (hush/accel.py)
            self.rec.enable_accel(verbose=True, explore=False)
        if three:
            from hush.three import who
            print('Reading with', who(self.rec), '(--three-models, experimental)')
        elif self.rec.flare is not None and self.rec.flare.active:
            print('FLARE votes along (experimental), in place of the second model')
        if self.rec.voting and not three:
            print('Two models voting (use --single-model for faster, slightly less accurate results)')
        if self.rec.adapter_loaded:
            print(f'Using your personal adapter {adapter}')
        if self.rec.vocab is not None:
            print(f'Favoring {len(self.rec.vocab)} words from {a.vocab or VOCAB_FILE}')
        self.rescorer = self.ollama = None
        lm_name = a.rescorer if a.rescorer != 'none' else ('Qwen/Qwen2.5-0.5B' if a.context else None)
        if lm_name:
            try:
                from hush.llm import NBestRescorer
                self.rescorer = NBestRescorer(lm_name)
                print(f'Using what you wrote before to pick between guesses ({lm_name})')
            except Exception as e:
                print('Context re-ranking off:', e, '(it needs: pip install transformers)')
        self.reader = None   # the same language model inside the beam search (hush/fusion.py)
        if self.rescorer and getattr(a, 'context_search', False):
            if self.rec.flare is not None: print('While FLARE votes, --context-search only picks between the finished guesses, as --context does')
            try:
                from hush.fusion import ContextReader
                self.reader = ContextReader(self.rescorer.lm, self.rescorer.tok, self.rec)
            except Exception as e:
                print('Context inside the search off, re-ranking only:', e)
        if self.rescorer and getattr(a, 'cursor_context', False):
            from hush import cursor
            print('Context: the text before your cursor' if cursor.available() else
                  'Cannot read the text before the cursor here (macOS with Accessibility permission only): using what Hush typed')
        if a.ollama:
            from hush.llm import OllamaCorrector
            o = OllamaCorrector(a.ollama); self.ollama = o if o.available() else None
            print('Ollama correction', 'on' if self.ollama else 'off (ollama not running)')
        self.cam = VideoFileCamera(a.video) if a.video else Camera(a.camera, a.width, a.height)
        self.lm = FaceLandmarks68(video_mode=True)
        self.typist = Typist(copy_only=a.copy)
        self.recording = False; self.key_down = False
        self.stop_at = None   # push-to-talk: the camera time at which a take whose key was let go ends
        self.buf = []; self.jobs = queue.Queue()
        self.history = []  # sentences typed this session, as finally accepted or corrected: the context
        self.history_where = []  # (app, time) each of those was typed into / at, for _recent_history
        self.last = None      # last typed result: text, alts, crops
        self.pending = None   # low-confidence result waiting for Enter / 1-3 / Esc
        self.status = 'ready'; self.warn = ''; self.warn_until = 0
        self.preroll = []; self.dark_frames = 0
        a.train = a.train or a.calibrate
        if a.train and not a.hold:
            a.handsfree = True
        # in training mode a sentence may have commas: wait longer before deciding it is over
        self.act = (MouthActivity(stop_after_s=1.3) if a.train else MouthActivity()) if a.handsfree else None
        self.train = None
        if a.train:
            if a.study:  # research recordings: measured, never trained on (hush/study.py)
                from hush.study import StudySession
                self.train = StudySession(self, a)
            else:
                from hush.trainer import TrainingSession
                self.train = TrainingSession(self, a)
        self.lock = threading.Lock()
        # read the video while you mouth: crops and the encoders' front-ends during the take (hush/stream.py)
        self.streamer = self.take = None
        if not getattr(a, 'no_stream', False) and self.train is None:
            from hush.stream import Streamer
            self.streamer = Streamer(self.rec)
        threading.Thread(target=self._worker, daemon=True).start()
        if not a.video:
            self._setup_hotkey()

    def say(self, msg, secs=4.0):
        self.warn, self.warn_until = msg, time.time() + secs
        print('!', msg, flush=True)

    # ---------- input ----------
    def _setup_hotkey(self):
        try:
            from pynput import keyboard
        except Exception:
            print('pynput unavailable: use SPACE in the preview window to start/stop.'); return
        key = getattr(keyboard.Key, self.a.key, None)
        if key is None:
            names = ', '.join(k.name for k in keyboard.Key if k.name.startswith(('alt', 'ctrl', 'cmd', 'shift', 'f'))[:24])
            print(f'Unknown --key {self.a.key!r}. Try one of: {names}. Using SPACE in the preview window for now.'); return

        def on_press(k):
            if k == key:
                self.key_down = True
                if not self.recording: self.start()
                else: self.stop_at = None   # pressed again within the post-roll: the same take goes on

        def on_release(k):
            if k == key:
                self.key_down = False
                if self.recording: self.release()
        keyboard.Listener(on_press=on_press, on_release=on_release, daemon=True).start()

    def start(self, frames=None):
        # keep a little video from before the trigger so the first syllable is not cut off (frames: start with these)
        self.buf = list(self.preroll[-(PRE_ROLL_HF if self.act else PRE_ROLL):] if frames is None else frames)
        self.stop_at = None
        if self.streamer is not None and self.train is None:  # training only keeps the crops
            self.take = self.streamer.begin(self.buf)
        self.recording = True; self.status = 'listening'

    def release(self):
        """The talk key was let go: record a moment longer, so the end of the last word is not cut off. step() ends
        the take once the camera has delivered that much more video (POST_ROLL_S, --post-roll)."""
        post = getattr(self.a, 'post_roll', POST_ROLL_S)
        buf = self.buf  # runs on the key listener's thread: the camera thread may end the take and swap buf meanwhile
        if not self.recording:
            return
        if post <= 0 or not buf:
            self.stop(); return
        self.stop_at = buf[-1][0] + post

    def stop(self, discard=False, keep_until=None):
        """End the take. keep_until: drop the frames after this camera time (hands-free: the still wait)."""
        self.recording = False; self.stop_at = None
        frames = self.buf; self.buf = []
        take, self.take = self.take, None
        if self.streamer is not None:
            self.streamer.end(take)
        if keep_until is not None:
            frames = [f for f in frames if f[0] <= keep_until]
        if discard:
            self.status = 'ready'; return
        if len(frames) < 2 or frames[-1][0] - frames[0][0] < 0.6:
            self.status = 'ready'; self.say('Too short - mouth a whole sentence'); return
        frames = Take(frames); frames.queued = time.time()
        if take is not None:  # what was read during the take goes along (without it, the take is read the offline way)
            frames.stream = take
        self.jobs.put(frames); self.status = 'reading lips...'

    # ---------- recognition ----------
    @staticmethod
    def _fast_settings(dev):
        if dev != 'cpu':
            return True
        try:
            from hush import tune
            return tune.choose()
        except Exception as e:
            print('Speed check skipped:', e); return True

    def _worker(self):
        try:
            from hush import tune; tune.apply_threads()
        except Exception:
            pass
        try:  # pay the one-time costs now, not on your first sentence (the camera is already running)
            self.rec.warm_up()
            if self.rec.accel is not None:  # each clip-length bucket once, so no sentence waits for a compile
                for m in self.rec.models():
                    self.rec.accel.warm(m.encoder)
        except Exception as e:
            print('Warm-up failed:', e)
        while True:
            frames = self.jobs.get()
            try:
                if isinstance(frames, Reread):
                    try: self._read_rest(frames.target)
                    except Exception: import traceback; traceback.print_exc()      # the old guesses are still there
                    continue
                self._process(frames)
            except Exception as e:
                import traceback; traceback.print_exc(); self.status = 'ready'; self.say(f'error: {e}')
            finally:
                self.jobs.task_done()

    def _crops(self, frames):
        sel = resample_to_25fps([f[0] for f in frames])
        lms = [frames[i][2] for i in sel]
        cover = quality.face_coverage(lms)
        if cover < 0.6:
            self.say('Face lost during recording - keep your whole face in view'); return None, None
        if quality.mostly_turned(lms):
            self.say('Face the camera directly for best results')
        fps = capture_fps([f[0] for f in frames])
        if 0 < fps < 23.5:  # measured on MEAD: a camera at 20 fps instead of 30 added 4.7 points of word errors, 15 fps 7.8 (eval/roi_results.log)
            self.say(f'Only {fps:.0f} frames per second from the camera (25 needed) - add light on your face', 6)
        elif 0 < (even := steady_fps([f[0] for f in frames], [f[1] for f in frames])) < 21:  # freezes and repeated pictures, which the median rate does not show
            self.say(f'The camera picture stuttered (as bad as {even:.0f} frames per second) - close other apps that use the camera or the processor', 6)
        stream = getattr(frames, 'stream', None)  # the same crops, mostly made during the take (hush/stream.py)
        crops = (stream.mouth_crops if stream is not None else mouth_crops)([frames[i][1] for i in sel], lms)
        if crops is None:
            self.say('No face found'); return None, None
        return crops, lms  # measured: re-normalizing dim clips did not help (eval/edge_cases.py)

    def _recognize(self, crops, lms, stream=None):
        """Decode; long recordings are cut at pauses into pieces the model handles well, each read on its own (only
        pieces that were read and gave text count for the take's text and confidence). stream: the take's
        TakeStream, whose front-end rows the encoders reuse."""
        # A pause's still video is not read: it used to come out as invented words, and the least confident piece
        # sets the take's confidence, so one such piece held the whole take back as "Not sure" (quality.read_spans)
        bounds = quality.read_spans(lms)
        def read(s, e):
            f = stream.features(s, e) if stream is not None else None
            out = self.rec(crops[s:e], nbest=max(10, wordnet.DEPTH), tta=self.a.tta, **({'features': f} if f is not None else {}))
            try: self.stages.append(self.rec.describe())
            except Exception: pass  # only a report
            return out
        nbests, encs = [], []
        for s, e in bounds:
            if e - s < 10: continue
            nb = read(s, e)
            if nb and nb[0]['text']: nbests.append(nb); encs.append(getattr(self.rec, 'last_enc', None))
        self.take_enc = encs[0] if len(nbests) == 1 else None
        if not nbests:
            return None
        if len(nbests) == 1:
            return nbests[0]
        # join pieces: the best of each piece, plus alternatives that vary the least confident piece
        best = [nb[0] for nb in nbests]
        text = '. '.join(h['text'] for h in best)
        conf = min(quality.confidence(h) for h in best)
        weak = int(np.argmin([quality.confidence(h) for h in best]))
        total = sum(h['score'] for h in best)
        alts = []  # an alternative's score is the joined best's with the weak piece's score swapped (--context adds to it)
        for h in nbests[weak][1:6]:
            alts.append(('. '.join(h['text'] if i == weak else b['text'] for i, b in enumerate(best)),
                         total - best[weak]['score'] + h['score']))
        head = dict(text=text, score=total, scores=dict(decoder=conf), ntok=0)
        return [head] + [dict(text=t, score=s, scores=dict(decoder=conf), ntok=0) for t, s in alts]

    def _process(self, frames):
        t0 = time.time(); cpu0 = time.process_time(); self.stages = []
        if self.vocab_dirty and self.a.learn:  # words learned from a correction: rebuild the decoder between sentences
            from hush.bias import load_words
            from hush.bias import written_forms
            words = load_words(self.vocab_file)
            self.vocab_dirty = False; self.rec.set_vocabulary(words, self.a.vocab_weight); self.forms = written_forms(words)
        t1 = time.time()
        crops, lms = self._crops(frames)
        t2 = time.time()
        if crops is None:
            self.status = 'ready'; return
        jumped = quality.face_jump(lms) > quality.MAX_JUMP   # part of the crops shows something else: never train on them
        if self.train is not None:
            if jumped: self.status = 'ready'; self.say('Hush lost your mouth for a moment, so this was not kept - do the sentence again', 5); return
            self.train.on_clip(crops); return
        if jumped: self.say('Hush lost your mouth for a moment - check the text', 5)
        context = self.rerank_context() if self.rescorer else ''
        searched = self._use_context(context)
        try:
            nbest = self._recognize(crops, lms, getattr(frames, 'stream', None))
        finally:
            if searched: self.rec.fusion = None
        if not nbest:
            self.status = 'ready'; self.say('Nothing recognized - try again, mouthing more clearly'); return
        if self.rescorer and not searched:   # a search that had the context has nothing left to re-rank
            nbest = self.rescorer.rerank(nbest, context)
        conf = quality.confidence(nbest[0])
        text = self.format(nbest[0]['text'])
        if self.ollama:
            try: text = finish(self.ollama.correct(nbest[:10], self.context))
            except Exception as e: print('ollama error:', e)
        alts = [self.format(h['text']) for h in nbest[1:6]]
        alts = [x for x in dict.fromkeys(alts) if x != text]
        result = dict(text=text, alts=alts, crops=crops, conf=conf, jumped=jumped)
        result['cands'] = [(self._words(h['text']), h['score']) for h in nbest] if '. ' not in nbest[0]['text'] else []
        result['words'] = self._word_edit(result, text)
        result['enc'] = self.take_enc if getattr(self.a, 'reread', True) else None   # to read the rest again after a word fix
        if getattr(self.a, 'repeats', False) and self.take_enc is not None:
            result['take'] = (self.rec.weights_version, self.take_enc, nbest[:10]); result['read'] = text
        took = time.time() - t0
        result['timing'] = f'{len(crops) / 25:.1f}s of video, read in {took:.1f}s'
        waited = t0 - getattr(frames, 'queued', t0)
        if took + waited > SLOW_READ_S:
            print(slow_report(len(crops) / 25, waited, t1 - t0, t2 - t1, took, (time.process_time() - cpu0) / max(took, 1e-3), self.stages), flush=True)
        result['at'] = time.time()
        if result.get('take') and (old := self._repeated(result)) is not None:
            self._settle_repeat(old, result); return
        if conf < self.a.min_confidence and not self.a.no_preview:  # without a window there are no keys to confirm with
            with self.lock:
                old, self.pending = self.pending, result
            if old is not None:  # only one unsure sentence can wait: say which one went, never drop it silently
                self.say(f'Dropped the earlier unsure sentence: {old["text"]}', 6)
            self.status = f'not sure ({took:.1f}s)'
            print(f'? {text}    [Enter: type it | 1-3: alternative | Esc: drop]  alts: ' + ' | '.join(alts[:3]), flush=True)
            return
        if self.a.learn and not jumped:  # confident and typed as read: a training clip (see hush/autolearn.py)
            from hush import autolearn
            result['auto'] = autolearn.save(crops, text)
        self._type_result(result)
        if self.rescorer:  # read the new context now, while the next sentence is being mouthed
            (getattr(self, 'reader', None) or self.rescorer).prime(self.rerank_context())
        self.status = f'done in {took:.1f}s' + ('  (low confidence)' if conf < quality.MID_CONF else '')

    def _use_context(self, context):
        """Give the beam search the context for this take (hush/fusion.py). False: it could not, or there is none."""
        reader = getattr(self, 'reader', None)
        if reader is None:
            return False
        if self.rec.flare is not None and self.rec.flare.active:     # the context would lift Hush's own sentences only, not FLARE's: re-rank instead
            return False
        try:
            self.rec.fusion = reader.fusion(context)
            return self.rec.fusion is not None
        except Exception as e:
            print('Context inside the search off, re-ranking only:', e)
            self.reader = None; self.rec.fusion = None
            return False

    # ---------- the same sentence mouthed again (--repeats, hush/retake.py, docs/research/r6_retake.md) ----------
    def _repeated(self, new):
        """The sentence before this one, if the new take repeats it and you have not corrected it since. Else None."""
        old = max((r for r in (self.pending, self.last) if r), key=lambda r: r.get('at', 0), default=None)
        if (old is None or not old.get('take') or old['take'][0] != new['take'][0] or new['at'] - old['at'] > REPEAT_S
                or old['text'] != old['read'] or old.get('fix')):
            return None
        try:
            from hush import retake
            return old if retake.alike(self.rec, old['take'][1:], new['take'][1:], retake.SAME) > retake.SAME else None
        except Exception as e:   # never lose a sentence to this check
            print('repeat check skipped:', e); return None

    def _settle_repeat(self, old, new):
        """Two readings of one sentence: keep the more confident one, the other is the first alternative. Typed text is
        replaced only when it can be seen to stand right before the cursor still; otherwise the new reading is offered."""
        best, other = (new, old) if new['conf'] > old['conf'] else (old, new)
        self._forget_auto(old)   # you said it again, so it was probably wrong: no training clip
        waiting = old is self.pending
        self._wait_for_key()
        stays = best is new and not waiting and not self._still_there(old)
        if stays or new['text'] == old['text']:
            best, other = old, new
        with self.lock:
            best['alts'] = [t for t in dict.fromkeys([other['text']] + best['alts'] + other['alts']) if t != best['text']][:5]
            best['at'] = new['at']
            if waiting:
                self.pending = best
            elif best is new:
                self.typist.replace_tail(old['text'] + ' ', new['text'] + ' ')
                self._fix_history(new['text']); self.last = new
        if waiting and best['conf'] >= self.a.min_confidence:
            self._type_result(best)
        self.status = 'heard twice'
        self.say('The same sentence again? Both times it read the same' if new['text'] == old['text'] else
                 'The same sentence again? The new reading is the first alternative' if stays else
                 'The same sentence again? Kept the surer reading, the other one is the first alternative', 6)
        print(f'= {best["text"]}    [said twice]  alts: ' + ' | '.join(best['alts'][:3]), flush=True)

    def _still_there(self, result):
        """Does the typed sentence stand right before the cursor? Only what the system shows counts (macOS): you may have
        clicked elsewhere or typed since, and backspaces would then delete something else."""
        t = self.typist
        if t.kb is None or t.copy_only or t.last_len != len(result['text']) + 1:
            return False
        from hush import cursor
        return (cursor.text_before_cursor() or '').endswith(result['text'] + ' ')

    def format(self, raw):
        """Model output (upper case, no punctuation) -> the text to type."""
        from hush.bias import apply_casing
        return finish(apply_casing(to_sentence_case(raw), getattr(self, 'forms', None)))

    # ---------- word-level correction (hush/wordnet.py, docs/research/word_correction.md) ----------
    def _words(self, raw):
        """Model output -> its words as they are typed, without the sentence's capital letter and full stop."""
        from hush.bias import apply_casing
        t = to_sentence_case(raw)
        if t and not (t == 'I' or t.startswith(('I ', "I'"))):
            t = t[0].lower() + t[1:]
        return apply_casing(t, getattr(self, 'forms', None)).split()

    def _sentence(self, words):
        """Words (as edited) -> the sentence to type."""
        from hush.bias import apply_casing
        t = ' '.join(words)
        return finish(apply_casing(t[:1].upper() + t[1:], getattr(self, 'forms', None)))

    def _word_edit(self, result, text):
        """Word slots for a result whose text is one of its candidates, with that candidate as the first guess.
        None when there is nothing to build from: a long take read in pieces, a text from --ollama, a taught text."""
        cands = result.get('cands') or []
        try:
            i = next((i for i, (w, _) in enumerate(cands) if self._sentence(w) == text), None)
            if i is None:
                return None
            t0 = time.perf_counter()
            order = [cands[i]] + cands[:i] + cands[i + 1:]
            we = wordnet.WordEdit([w for w, _ in order], [s for _, s in order])
            result['words_ms'] = (time.perf_counter() - t0) * 1000   # a few ms; shown by eval/wc_time.py
            return we if self._sentence(we.words()) == text else None
        except Exception as e:  # never lose a sentence to its word slots
            print('word slots skipped:', e); return None

    def _word_target(self):
        target = self.pending or self.last
        return target if target and target.get('words') is not None else None

    def word_select(self, how):
        """Tab: the next word in doubt. ',' and '.': one word left / right."""
        target = self._word_target()
        if target is None: return
        we = target['words']
        if how == 'tab':
            if we.tab() is None and not any(s['flag'] for s in we.slots):
                self.say('No word in doubt here: , and . select any word', 3)
        else:
            we.move(how)

    def word_cycle(self):
        target = self._word_target()
        if target is None or target['words'].sel is None:
            return self.say('Select a word first: Tab, or , and .', 3)
        with self.lock: changed = target['words'].cycle()
        if changed:
            self._apply_words(target)
        else:
            self.say('No other guess for this word: e types it', 3)

    def word_key(self, k):
        """A key while a word is being typed in the preview window (after e)."""
        target = self._word_target()
        if target is None or target['words'].sel is None or k == 27:
            self.typing = None
        elif k in (13, 10):
            typed, self.typing = self.typing, None
            with self.lock: changed = target['words'].put(typed)
            if changed:
                self._apply_words(target, typed=True)
        elif k in (8, 127):
            self.typing = self.typing[:-1]
        elif 32 <= k < 127 and len(self.typing) < 60:
            self.typing += chr(k)

    def word_type(self):
        target = self._word_target()
        if target is None or target['words'].sel is None:
            return self.say('Select a word first: Tab, or , and .', 3)
        self.typing = ''

    def word_fix(self, target, slot, text, was=None):
        """Put text in one slot of a result's words: for a front end where a word is picked by pointing at it (the
        app window) instead of with Tab and x. One of the slot's guesses is a guess; anything else was typed, as
        with e. was: the word the user saw there; the change is refused if another stands there now (the rest was just
        read again). Returns whether the sentence changed."""
        if target is None or target is not self._word_target():
            return False
        we = target['words']
        text = ' '.join(str(text).split())
        with self.lock:
            if not 0 <= slot < len(we.slots) or (was is not None and was != next((w['text'] for w in self.word_view(target, True) if w['slot'] == slot), None)):
                return False
            typed = text not in [we.slots[slot]['top']] + we.slots[slot]['alts']
            we.sel = slot
            changed = we.put(text)
            we.sel = None
        if changed:
            self._apply_words(target, typed=typed)
        return changed and target.get('words') is not None

    def word_view(self, target, emptied=False):
        """A result's words as a front end shows them, in reading order: [dict(slot, text, flag, changed, alts)].
        text is the word as the sentence has it (capital letter on the first, the full stop on the last, '_' for an
        empty slot), changed whether it is no longer the first guess, alts what it can be swapped for, best first
        ('' = no word)."""
        we = target['words']; slots = we.slots; idx = we.shown(emptied, slots)
        filled = [i for i in idx if slots[i]['cur']]
        end = target['text'][-1:] if target['text'][-1:] in '.?!' else ''
        out = []
        for i in idx:
            word = slots[i]['cur'] or '_'
            if filled and i == filled[0]: word = word[:1].upper() + word[1:]
            if filled and i == filled[-1]: word += end
            s = slots[i]
            out.append(dict(slot=i, text=word, flag=s['flag'], changed=s['cur'] != s['top'], alts=we.others(i, slots)))
        return out

    def _apply_words(self, target, typed=False):
        """The words of a result were changed: retype what differs, fix the context, keep the clip for training."""
        new = self._sentence(target['words'].words())
        with self.lock:
            old = target['text']
            if new == old: return
            pending = target is self.pending
            if not pending and self.last is not target:  # a newer sentence was typed meanwhile: its keys would be deleted
                target['words'] = None; return
            if not pending:
                self.typist.replace_tail(old + ' ', new + ' ')
                self._fix_history(new)
            target['text'] = new; target['alts'] = [x for x in target['alts'] if x != new]
            target['edited'] = True; target['typed_word'] = target.get('typed_word', False) or typed
        if not pending:   # an unsure sentence is saved when Enter types it (accept_pending)
            self._learn_from_words(target)
        if target.get('enc') is not None:
            self.jobs.put(Reread(target))

    def _read_rest(self, target):
        """After a word fix: read the words after it again, knowing the ones before it (hush/refix.py). The sentence
        stays as it is; the other guesses for its words, and the other sentences, are the new ones. Runs in the worker.
        Dropped when the user has gone on meanwhile. Returns whether there are new guesses."""
        from hush.adapt import normalize_text
        we = target.get('words'); part = we.settled() if we is not None else None
        busy = lambda: (self.recording or self.typing is not None or time.time() < self.choosing or target is not self._word_target()
                        or target.get('words') is not we)
        if part is None or busy(): return False
        before = we.words(); words, rest, banned = part
        head, rest, banned = (normalize_text(' '.join(ws)).split() for ws in (words, rest, banned))
        hyps, now = self.rec.read_on(target['enc'], head, rest, wordnet.DEPTH)
        texts, scores = wordnet.rest_after([(h['text'].split(), h['score']) for h in hyps], head, rest, banned, now)
        n = len(self._words(' '.join(head)))   # back to words as they are typed: write the whole sentence, drop the settled part
        ends = [part[1]] + [self._words(' '.join(head + t))[n:] for t in texts[1:]]
        with self.lock:
            if busy() or we.words() != before or len(texts) < 2: return False
            we.set_rest(ends, scores)
            target['cands'] = [(words + t, s) for t, s in zip(ends, scores)]
            target['alts'] = [t for t in dict.fromkeys(self._sentence(w) for w, _ in target['cands'][1:]) if t != target['text']]
        return True

    def _learn_from_words(self, target):
        if not self.a.learn: return
        self._save_correction(target, target['text'])
        self.say('Saved as training data - run hush.adapt later to learn from it', 2.5)
        if target.get('typed_word'):   # only words you typed: a guess passed while pressing x is not your word
            self._learn_words(target['text'])

    def accept_pending(self):
        """Enter: type the unsure sentence, as it stands after any word fixes."""
        target = self.pending
        if target is None: return
        self._type_result(target)
        if target.get('edited'):
            self._learn_from_words(target)

    def _wait_for_key(self):
        """Never type while the talk key (a modifier) is still held: Alt+letters would type symbols."""
        for _ in range(200):
            if not self.key_down: break
            time.sleep(0.05)

    def _type_result(self, result):
        self._wait_for_key()
        where = (self._focused_app(), time.time())  # outside the lock: it may ask the system (up to 0.25 s)
        with self.lock:
            self.typist.type(result['text'] + ' ')
            self.history = (self.history + [result['text']])[-50:]
            self.history_where = (getattr(self, 'history_where', []) + [where])[-50:]
            self.last = result
            if self.pending is result: self.pending = None
            waiting = self.pending
        if waiting is not None:
            # A newer sentence used to wipe an unsure one without a word. It stays on screen instead, in orange, until
            # Enter / 1-3 / Esc; typed then, it lands after the newer sentence, which the message says.
            self.say('The unsure sentence before this one still waits: Enter types it here, Esc drops it', 6)
        print(f'> {result["text"]}    [{result.get("timing", "")}]  alts: ' + ' | '.join(result['alts'][:3]), flush=True)
        self._log(result)

    def choose_alternative(self, i):
        with self.lock:
            target = self.pending or self.last
            if not target or i >= len(target['alts']): return
            alt = target['alts'][i]
            was_pending = target is self.pending
            if was_pending: self.pending = None
        if was_pending:
            typed = dict(target, text=alt, alts=[target['text']] + [x for x in target['alts'] if x != alt])
            typed['words'] = self._word_edit(typed, alt)
            self._type_result(typed); target = typed  # what a later correction of this sentence replaces
        else:
            with self.lock:
                self.typist.replace_last(alt + ' ')
                target['alts'] = [target['text']] + [x for x in target['alts'] if x != alt]; target['text'] = alt
                target['words'] = self._word_edit(target, alt)   # the word slots now start from this sentence
                self._fix_history(alt)
        if self.a.learn:
            self._save_correction(target, alt)
            self.say('Saved as training data - run hush.adapt later to learn from it', 2.5)
            self._learn_words(alt)

    @property
    def context(self):
        return ' '.join(self._recent_history())

    def _focused_app(self):
        """The app being typed into (macOS: its process id), when a context is used at all; None if unknown."""
        if not (getattr(self, 'rescorer', None) or getattr(self, 'ollama', None)):
            return None
        from hush import cursor
        return cursor.focused_app()

    def _recent_history(self, now=None, app=None):
        """The sentences that belong to what is being written now: the latest ones typed into the app that has the
        focus now, with no gap over CONTEXT_GAP_S. Text from another document made --context worse than none
        (+2.4 points, docs/research/cursor_context.md), and history otherwise carries over between apps."""
        where = getattr(self, 'history_where', None) or []
        if not where:
            return list(self.history)
        now = time.time() if now is None else now
        app = self._focused_app() if app is None else app
        keep, t_next = [], now
        for text, (w_app, t) in zip(reversed(self.history), reversed(where)):
            if (app is not None and w_app is not None and w_app != app) or t_next - t > CONTEXT_GAP_S:
                break
            keep.append(text); t_next = t
        return keep[::-1]

    def rerank_context(self):
        """What the re-ranker reads. With --cursor-context: the real text before the cursor, read now and kept
        nowhere (hush/cursor.py); Hush's own history when that cannot be read."""
        if getattr(self.a, 'cursor_context', False):
            from hush import cursor
            return cursor.context(self.context)
        return self.context

    def _fix_history(self, text):
        """A correction of the last sentence: the context must hold what was meant, not what was misread."""
        if self.history:
            self.history[-1] = text

    def _save_correction(self, result, text):
        """Keep the clip with the corrected text for training. Correcting the same sentence again replaces that clip,
        so one video is never saved with two different texts."""
        self._forget_auto(result)
        old = result.pop('fix', None)
        if old:
            for ext in ('.npy', '.txt'):
                try: os.remove(os.path.join(CALIB_DIR, old + ext))
                except OSError: pass
        if not result.get('jumped'): result['fix'] = save_training_pair(result['crops'], text, 'fix')

    @staticmethod
    def _forget_auto(result):
        if result.get('auto'):
            from hush import autolearn
            autolearn.forget(result.pop('auto'))

    def _learn_words(self, text):
        """Rare words in a correction go into your vocabulary, so Hush favors them from the next sentence on."""
        from hush import bias
        try:
            new = bias.add_words(bias.rare_words(text), self.vocab_file, source='from a correction')
        except Exception as e:
            print('could not update vocabulary:', e); return
        if new:
            self.vocab_dirty = True
            self.say('Learned: ' + ', '.join(w.lower() for w in new), 3)

    def teach(self):
        target = self.last
        if not target or getattr(self, '_asking', False): return  # one question at a time in the terminal
        def ask():
            self._asking = True
            try:
                fixed = input(f'\nWhat did you actually say? (was: "{target["text"]}")\n> ').strip()
            except EOFError:
                return
            finally:
                self._asking = False
            if not fixed: return
            fixed = finish(fixed)
            with self.lock:
                replace = self.last is target  # else a newer sentence was typed meanwhile: its keys would be deleted
                if replace:
                    self.typist.replace_last(fixed + ' ')
                    self._fix_history(fixed)
                target['text'] = fixed; target['words'] = None
            if not replace:
                self.say('A newer sentence was typed since, so the text on screen was left as it is', 4)
            if self.a.learn:
                self._save_correction(target, fixed); self.say('Thanks - saved for training (run hush.adapt)' if target.get('fix') else 'Thanks - the text is corrected (not kept for training: your mouth was lost in that take)', 3)
                self._learn_words(fixed)
        threading.Thread(target=ask, daemon=True).start()
        self.say('Type the correct sentence in the terminal window', 3)

    def _log(self, result):
        if not self.a.keep_history: return
        d = os.path.join(HOME, 'history'); os.makedirs(d, exist_ok=True)
        k = str(int(time.time() * 1000)); np.save(os.path.join(d, k + '.npy'), result['crops'])
        json.dump(dict(text=result['text'], alts=result['alts'], conf=result['conf']), open(os.path.join(d, k + '.json'), 'w'))

    # ---------- main loop ----------
    def step(self, t, frame):
        """One camera frame: track the face, start/stop recording, buffer the take. Returns the landmarks.
        Shared by the OpenCV window (run) and the app window (hush.ui)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.lm.stay = self.recording   # during a take: the same face, whatever else comes into view
        lm, _ = self.lm.track(rgb, t * 1000)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        item = (t, gray, lm)
        self.preroll = (self.preroll + [item])[-max(PRE_ROLL, PRE_ROLL_HF):]
        if lm is not None:
            self.dark_frames = self.dark_frames + 1 if quality.mouth_brightness(gray, lm) < 45 else 0
            if self.dark_frames == 60: self.say('Your face is very dark - add light in front of you', 5)
        if self.a.video and not self.act and not self.recording and not self.buf:
            self.start()  # video file without --handsfree: the whole file is one take
        if self.act:
            ev = self.act.update(lm, t)
            train = self.train   # (the app window swaps training mode in and out from another thread)
            if self.held is not None and (train is None or self.recording):
                self.held = None
            if ev == 'start' and not self.recording:
                if train is None or train.can_start(): self.start()
                # Training mode refuses a start within 0.8 s of the last stop (and while paused or training). The
                # segmenter says 'start' once per sentence, so that sentence used to be lost without a word. Its
                # frames are held instead, and the take starts, with all of them, as soon as it is allowed.
                else: self.held = list(self.preroll[-PRE_ROLL_HF:])
            elif ev in ('stop', 'discard') and self.recording:
                self.stop(discard=(ev == 'discard'), keep_until=self.act.t_last_active + TAIL_S)
                if train is not None: train.on_stop()
            elif ev in ('stop', 'discard') and self.held is not None:  # it never became allowed: say so
                self.held = None
                if ev == 'stop': train.on_missed()
            if self.held:
                if self.held[-1] is not item: self.held.append(item)
                if train.can_start():
                    self.start(self.held); self.held = None
                elif t - self.held[0][0] > HELD_S:  # paused, or training runs: hold no more video, report it at its end
                    self.held = []
        if self.recording:
            if not self.buf or self.buf[-1] is not item:  # a take started on this frame already holds it
                self.buf.append(item)
            take = self.take
            if take is not None:  # hush/stream.py reads the take while it grows
                if self.buf and (take.items[0] if take.items else None) is not self.buf[0]:  # restarted with other frames
                    self.take = self.streamer.begin(self.buf)
                else:
                    take.push(item)
            if self.stop_at is not None and t >= self.stop_at: self.stop()  # the post-roll after the key release is over
            elif self.buf[-1][0] - self.buf[0][0] > 30:  # hard limit; long takes are split at pauses
                self.stop()
                if self.key_down or (self.act is not None and self.act.active):
                    self.start([item])  # still talking: go on in a new take (no video read twice)
        return lm

    def run(self):
        seq = 0; win = 'Hush (q to quit)'
        while True:
            seq, t, frame = self.cam.read(seq)
            if frame is None:
                if getattr(self.cam, 'done', False):
                    if self.recording: self.stop()
                    self.jobs.join(); break
                continue
            lm = self.step(t, frame)
            if self.a.no_preview:
                continue
            disp = frame.copy(); self._draw(disp, lm)
            cv2.imshow(win, disp)
            k = cv2.waitKey(1) & 0xFF
            if self.typing is not None:   # a word is being typed (e): every key is a letter until Enter or Esc
                if k != 255: self.word_key(k)
                continue
            if k == ord('q'): break
            elif self.train is not None and self.train.on_key(k): pass
            elif k == ord(' '): self.stop() if self.recording else self.start()
            elif k == ord('c'):
                self.typist.copy_only = not self.typist.copy_only
                self.say('copy-only mode ' + ('on' if self.typist.copy_only else 'off'), 2)
            elif ord('1') <= k <= ord('3'): self.choose_alternative(k - ord('1'))
            elif k in (13, 10) and self.pending: self.accept_pending()
            elif k == 27 and self.pending: self.pending = None; self.status = 'dropped'
            elif k == ord('t'): self.teach()
            elif k == 9: self.word_select('tab')
            elif k in (ord(','), ord('.')): self.word_select(1 if k == ord('.') else -1)
            elif k == ord('x'): self.word_cycle()
            elif k == ord('e'): self.word_type()
            elif k == 27 and self._word_target(): self._word_target()['words'].sel = None
        if self.train is not None and self.train.proc is not None:
            print('Training continues in the background; the next start of Hush uses the new model if it passed the check.')
        self.cam.close()

    def _draw(self, frame, lm):
        frame[:] = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        if lm is not None:
            for x, y in lm[48:68]:
                cv2.circle(frame, (int(w - x), int(y)), 1, (0, 255, 0) if self.recording else (200, 200, 200), -1)
            io = np.linalg.norm(lm[36:42].mean(0) - lm[42:48].mean(0))
            if io < 35: cv2.putText(frame, 'Move closer to the camera', (10, 62), 0, 0.7, (0, 165, 255), 2)
            elif abs(quality.yaw(lm)) > 0.22: cv2.putText(frame, 'Face the camera', (10, 62), 0, 0.7, (0, 165, 255), 2)
        else:
            cv2.putText(frame, 'No face', (10, 62), 0, 0.7, (0, 0, 255), 2)
        color = (0, 0, 255) if self.recording else (255, 255, 255)
        cv2.putText(frame, ('REC  ' if self.recording else '') + self.status, (10, 30), 0, 0.8, color, 2)
        if self.warn and time.time() < self.warn_until:
            cv2.putText(frame, self.warn[:70], (10, 92), 0, 0.6, (0, 200, 255), 2)
        if self.train is not None:
            self.train.draw(frame); return
        shown = self.pending or self.last
        if shown:
            label = ('Not sure: ' if shown is self.pending else '') + shown['text']
            color = (0, 200, 255) if shown is self.pending else (255, 255, 255)
            we = shown.get('words')
            if we is None:
                cv2.putText(frame, label[:70], (10, h - 40), 0, 0.7, color, 2)
            else:
                self._draw_words(frame, shown, we, color)
            alts = '  '.join(f'[{i}] {t[:26]}' for i, t in enumerate(shown['alts'][:3], 1))
            hint = '   Enter=type  Esc=drop' if shown is self.pending else '   t=teach'
            if we is not None and we.sel is None and any(s['flag'] for s in we.slots):
                hint += '  Tab=fix a word'
            cv2.putText(frame, alts + hint, (10, h - 12), 0, 0.45, (180, 220, 255), 1)

    def _draw_words(self, frame, shown, we, color):
        """The sentence word by word: words in doubt underlined in orange, the selected word in a box, and above it
        that word's other guesses (or the letters being typed)."""
        h, w = frame.shape[:2]
        x, y = 10, h - 40
        if shown is self.pending:
            cv2.putText(frame, 'Not sure:', (x, y), 0, 0.7, color, 2); x += cv2.getTextSize('Not sure: ', 0, 0.7, 2)[0][0]
        for v in self.word_view(shown):
            word, flag, sel = v['text'], v['flag'], v['slot'] == we.sel
            tw = cv2.getTextSize(word, 0, 0.7, 2)[0][0]
            if x + tw > w - 10: break
            orange = (0, 140, 255)
            cv2.putText(frame, word, (x, y), 0, 0.7, orange if flag else color, 2)
            if flag: cv2.line(frame, (x, y + 6), (x + tw, y + 6), orange, 2)
            if sel: cv2.rectangle(frame, (x - 4, y - 24), (x + tw + 4, y + 10), (0, 255, 0), 1)
            x += tw + cv2.getTextSize(' ', 0, 0.7, 2)[0][0]
        if we.sel is not None:
            s = we.slots[we.sel]
            if self.typing is not None:
                tip = f'type the word: {self.typing}_    Enter=done  Esc=cancel'
            else:
                others = [a or '(no word)' for a in s['alts'] if a != s['cur']]
                tip = ('x: ' + ' | '.join(others) if others else 'no other guess') + '    e=type it   , .=other word   Tab=next in doubt'
            cv2.putText(frame, tip[:110], (10, h - 68), 0, 0.5, (0, 255, 0), 1)


def knows_flare(adapter):
    """May FLARE vote: no personal model, or one for which FLARE was trained on the same person too (an empty part: it was not)."""
    if not os.path.exists(adapter):
        return True
    try:
        import torch
        return bool(torch.load(adapter, map_location='cpu', weights_only=True, mmap=True).get('flare'))
    except Exception:
        return False


def why_no_flare(adapter):
    """Why the personal model has no part for FLARE and what would change that, as the last training wrote it down."""
    try:
        with open(os.path.join(os.path.dirname(adapter), 'training_report.json')) as f: why = json.load(f).get('flare_out')
    except Exception:
        why = None
    return why or f'your personal model was trained without FLARE. {LET_FLARE_LEARN}'


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Type by silently mouthing words.')
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--width', type=int, default=1280); ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--key', default='alt_r', help='push-to-talk key (pynput name): alt_r, ctrl_r, cmd_r, f8, ...')
    ap.add_argument('--handsfree', action='store_true')
    ap.add_argument('--post-roll', type=float, default=POST_ROLL_S,
                    help='seconds recorded after the talk key is let go, so the last word is not cut off (0 = stop at once)')
    ap.add_argument('--train', action='store_true', help='training mode (same as python -m hush.train)')
    ap.add_argument('--calibrate', action='store_true', help=argparse.SUPPRESS)  # old name of --train
    ap.add_argument('--hold', action='store_true', help='training mode: hold the key for each sentence instead of hands-free')
    ap.add_argument('--study', default='', help='research recording, never trained on: diagnostic or test (see hush/study.py)')
    ap.add_argument('--packs', default='', help='training mode: only these prompt packs, e.g. complex,questions')
    ap.add_argument('--beam', type=int, default=20)
    ap.add_argument('--single-model', dest='ensemble', action='store_false', help='use one lip-reading model instead of two (about 1.5x faster)')
    ap.add_argument('--flare', nargs='?', const='auto', default='', metavar='FILE',
                    help="experimental: the FLARE lip reader votes along, in place of the second model. The first time it fetches 1.7 GB from its "
                         "authors' page (0.8 GB kept). Read docs/research/r6_flare.md on its licence first")
    ap.add_argument('--three-models', action='store_true',
                    help='experimental: both Hush models and FLARE read together (includes --flare). Fewer words wrong than --flare, but slower, and it '
                         'needs 7.5 GB of free memory; with less, Hush reads as with --flare')
    ap.add_argument('--tta', action='store_true', help='average over the mirror image too (slower; no gain measured on 300 hard sentences)')
    ap.add_argument('--min-confidence', type=float, default=quality.LOW_CONF,
                    help='below this, ask before typing (default: the least confident ~10%%). Use -99 to always type')
    ap.add_argument('--repeats', action='store_true',
                    help='notice when you mouth the last sentence again and keep the reading Hush is surer of (macOS replaces '
                         'typed text only if it still stands before the cursor; elsewhere the new reading is offered)')
    ap.add_argument('--no-learn', dest='learn', action='store_false', help='do not keep clips of your sentences or corrections as training data')
    ap.add_argument('--context', action='store_true',
                    help='use what you wrote before to pick between look-alike guesses (needs transformers; ~1 GB download once)')
    ap.add_argument('--cursor-context', action='store_true',
                    help='with --context (implied): read the text before your cursor in the app you type into (macOS), '
                         'so hand-typed and hand-fixed text counts. Password fields are never read; nothing is stored')
    ap.add_argument('--context-search', action='store_true',
                    help='--context, but the words before also steer the reading itself: fewer errors after the first few sentences; where the first reading is unsure, 1 to 3 s slower')
    ap.add_argument('--rescorer', default='none', help=argparse.SUPPRESS)  # a different HF model for --context, e.g. Qwen/Qwen2.5-1.5B
    ap.add_argument('--ollama', default='', help='Ollama model for context-aware correction, e.g. qwen3:4b')
    ap.add_argument('--vocab', default='', help='file with your names / jargon, one per line (default ~/.hush/vocabulary.txt)')
    ap.add_argument('--vocab-weight', type=float, default=1.0, help='how strongly to favor your words (max 1.5; higher made errors worse)')
    ap.add_argument('--adapter', default=''); ap.add_argument('--device', default='')
    ap.add_argument('--no-accel', action='store_true', help='always run the video encoders with plain PyTorch (see hush/accel.py)')
    ap.add_argument('--no-stream', action='store_true',
                    help='read the video only after the take ends, not while you mouth (same results, slower; see hush/stream.py)')
    ap.add_argument('--no-reread', dest='reread', action='store_false',
                    help='after you fix a word, keep the old guesses for the words after it (default: read the rest again and offer new ones, see hush/refix.py)')
    ap.add_argument('--copy', action='store_true', help='copy to clipboard instead of typing')
    ap.add_argument('--keep-history', action='store_true', help='save clips + outputs to ~/.hush/history')
    ap.add_argument('--no-preview', action='store_true')
    ap.add_argument('--video', default='', help='read from a video file instead of the camera (testing / transcribing recordings)')
    a = ap.parse_args(argv)
    a.context = a.context or a.cursor_context or a.context_search
    from hush.three import imply
    return imply(ap, a)


def main(argv=None):
    prepare_keyboard()
    Hush(parse_args(argv)).run()


if __name__ == '__main__':
    main()
