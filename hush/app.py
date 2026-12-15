"""Hush: type by silently mouthing words.

Hold the talk key (default: right Alt / right Option), mouth a sentence, release. Text is typed at your cursor.
  python -m hush.app                 # push-to-talk
  python -m hush.app --handsfree     # starts/stops automatically when your lips move
  python -m hush.app --calibrate     # record ~40 prompted sentences for personalization, then run hush.adapt
Keys in the preview window: q quit, 1-5 replace the last output with an alternative, c copy-only mode toggle.
"""
import os, sys, time, json, queue, random, argparse, threading
import numpy as np
import cv2
import torch

from hush.capture import Camera, VideoFileCamera
from hush.landmarks import FaceLandmarks68
from hush.roi import mouth_crops, resample_to_25fps
from hush.recognizer import Recognizer
from hush.segmenter import MouthActivity
from hush.llm import to_sentence_case

HOME = os.path.expanduser('~/.hush')
CALIB_PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calibration_sentences.txt')


def best_device():
    if torch.cuda.is_available(): return 'cuda'
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available(): return 'mps'
    return 'cpu'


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
                pass
            return
        self.kb.type(text); self.last_len = len(text)

    def replace_last(self, text):
        if self.kb is None or self.copy_only: return self.type(text)
        for _ in range(self.last_len):
            self.kb.press(self.Key.backspace); self.kb.release(self.Key.backspace)
        self.type(text)


class Hush:
    def __init__(self, a):
        self.a = a
        os.makedirs(HOME, exist_ok=True)
        dev = a.device or best_device()
        adapter = a.adapter or os.path.join(HOME, 'adapter.pt')
        print(f'Loading lip-reading model on {dev}' + (f' with personal adapter {adapter}' if os.path.exists(adapter) else '') + ' ...')
        self.rec = Recognizer(device=dev, beam=a.beam, adapter_path=adapter)
        self.rescorer = self.ollama = None
        if a.rescorer != 'none':
            try:
                from hush.llm import NBestRescorer
                self.rescorer = NBestRescorer(a.rescorer, alpha=a.alpha)
                print('LM re-ranking with', a.rescorer)
            except Exception as e:
                print('LM re-ranking disabled:', e)
        if a.ollama:
            from hush.llm import OllamaCorrector
            o = OllamaCorrector(a.ollama)
            self.ollama = o if o.available() else None
            print('Ollama correction', 'on' if self.ollama else 'off (ollama not running)')
        self.cam = VideoFileCamera(a.video) if a.video else Camera(a.camera, a.width, a.height)
        self.lm = FaceLandmarks68(video_mode=True)
        self.typist = Typist(copy_only=a.copy)
        self.recording = False; self.buf = []; self.jobs = queue.Queue(); self.context = ''
        self.last = None; self.status = 'ready'
        self.preroll = []  # rolling buffer so the first syllable is not lost in hands-free mode
        self.act = MouthActivity() if a.handsfree else None
        self.calib = self._load_prompts() if a.calibrate else None
        threading.Thread(target=self._worker, daemon=True).start()
        if not a.video: self._setup_hotkey()

    # ---------- input ----------
    def _setup_hotkey(self):
        try:
            from pynput import keyboard
        except Exception:
            print('pynput unavailable: use SPACE in the preview window to toggle recording.'); return
        key = getattr(keyboard.Key, self.a.key)
        def on_press(k):
            if k == key and not self.recording: self.start()
        def on_release(k):
            if k == key and self.recording: self.stop()
        keyboard.Listener(on_press=on_press, on_release=on_release, daemon=True).start()

    def start(self):
        # keep a little video from before the trigger so the first syllable is not cut off
        self.buf = list(self.preroll) if self.act else list(self.preroll[-9:])
        self.recording = True; self.status = 'listening'

    def stop(self, discard=False):
        self.recording = False
        frames = self.buf; self.buf = []
        if discard or len(frames) < 12:
            self.status = 'ready'; return
        self.jobs.put(frames); self.status = 'reading lips...'

    # ---------- recognition ----------
    def _worker(self):
        while True:
            frames = self.jobs.get()
            try:
                self._process(frames)
            except Exception as e:
                import traceback; traceback.print_exc(); self.status = f'error: {e}'
            finally:
                self.jobs.task_done()

    def _process(self, frames):
        t0 = time.time()
        ts = [f[0] for f in frames]
        sel = resample_to_25fps(ts)
        crops = mouth_crops([frames[i][1] for i in sel], [frames[i][2] for i in sel])
        if crops is None:
            self.status = 'no face found'; return
        if self.calib is not None:
            self._save_calibration(crops); return
        nbest = self.rec(crops, nbest=10, tta=not self.a.no_tta)
        if not nbest or not nbest[0]['text']:
            self.status = 'nothing recognized'; return
        if self.rescorer:
            nbest = self.rescorer.rerank(nbest, self.context)
        text = to_sentence_case(nbest[0]['text'])
        if self.ollama:
            try: text = self.ollama.correct(nbest, self.context)
            except Exception as e: print('ollama error:', e)
        if text and text[-1] not in '.?!': text += '.'
        self.typist.type(text + ' ')
        self.context = (self.context + ' ' + text)[-600:]
        self.last = dict(text=text, alts=[to_sentence_case(h['text']) for h in nbest[:6]])
        self.status = f'done in {time.time() - t0:.1f}s'
        print(f'> {text}    [alts: ' + ' | '.join(self.last['alts'][1:4]) + ']', flush=True)
        self._log(crops, nbest, text)

    def _log(self, crops, nbest, text):
        if not self.a.keep_history: return
        d = os.path.join(HOME, 'history'); os.makedirs(d, exist_ok=True)
        k = str(int(time.time() * 1000)); np.save(os.path.join(d, k + '.npy'), crops)
        json.dump(dict(text=text, nbest=nbest), open(os.path.join(d, k + '.json'), 'w'))

    # ---------- calibration ----------
    def _load_prompts(self):
        p = [l.strip() for l in open(CALIB_PROMPTS) if l.strip()]
        random.Random(0).shuffle(p)
        self.calib_dir = os.path.join(HOME, 'calib'); os.makedirs(self.calib_dir, exist_ok=True)
        done = len([f for f in os.listdir(self.calib_dir) if f.endswith('.txt')])
        self.calib_i = done
        return p

    def _save_calibration(self, crops):
        k = f'{self.calib_i:04d}'
        np.save(os.path.join(self.calib_dir, k + '.npy'), crops)
        open(os.path.join(self.calib_dir, k + '.txt'), 'w').write(self.calib[self.calib_i % len(self.calib)])
        self.calib_i += 1
        self.status = f'saved {self.calib_i} clips' + ('  -- enough! quit and run: python -m hush.adapt' if self.calib_i >= 40 else '')

    # ---------- main loop ----------
    def run(self):
        seq = 0
        win = 'Hush (q to quit)'
        while True:
            seq, t, frame = self.cam.read(seq)
            if frame is None:
                if getattr(self.cam, 'done', False):
                    if self.recording: self.stop()
                    self.jobs.join(); break
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lm, _ = self.lm.track(rgb, t * 1000)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            item = (t, gray, lm)
            self.preroll = (self.preroll + [item])[-18:]
            if self.act:
                ev = self.act.update(lm, t)
                if ev == 'start' and not self.recording: self.start()
                elif ev in ('stop', 'discard') and self.recording: self.stop(discard=(ev == 'discard'))
            if self.recording:
                self.buf.append(item)
                if len(self.buf) > 30 * 20: self.stop()  # 20 s hard limit per utterance
            if not self.a.no_preview:
                disp = frame.copy(); self._draw(disp, lm)
                cv2.imshow(win, disp)
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'): break
                if k == ord(' '): self.stop() if self.recording else self.start()
                if k == ord('c'): self.typist.copy_only = not self.typist.copy_only
                if ord('1') <= k <= ord('5') and self.last and k - ord('1') + 1 < len(self.last['alts']):
                    alt = self.last['alts'][k - ord('1') + 1]
                    if alt[-1] not in '.?!': alt += '.'
                    self.typist.replace_last(alt + ' '); self.last['text'] = alt
        self.cam.close()

    def _draw(self, frame, lm):
        frame[:] = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        if lm is not None:
            for x, y in lm[48:68]:
                cv2.circle(frame, (int(w - x), int(y)), 1, (0, 255, 0) if self.recording else (200, 200, 200), -1)
            io = np.linalg.norm(lm[36:42].mean(0) - lm[42:48].mean(0))
            if io < 35: cv2.putText(frame, 'Move closer to the camera', (10, h - 70), 0, 0.7, (0, 165, 255), 2)
        else:
            cv2.putText(frame, 'No face', (10, h - 70), 0, 0.7, (0, 0, 255), 2)
        color = (0, 0, 255) if self.recording else (255, 255, 255)
        cv2.putText(frame, ('REC  ' if self.recording else '') + self.status, (10, 30), 0, 0.8, color, 2)
        if self.calib is not None:
            p = self.calib[self.calib_i % len(self.calib)]
            cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
            cv2.putText(frame, f'Mouth: "{p}"', (10, h - 18), 0, 0.7, (255, 255, 255), 2)
        elif self.last:
            cv2.putText(frame, self.last['text'][:70], (10, h - 40), 0, 0.7, (255, 255, 255), 2)
            alts = '  '.join(f'[{i}] {t[:28]}' for i, t in enumerate(self.last['alts'][1:4], 1))
            cv2.putText(frame, alts, (10, h - 12), 0, 0.45, (180, 220, 255), 1)


def main():
    ap = argparse.ArgumentParser(description='Type by silently mouthing words.')
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--width', type=int, default=1280); ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--key', default='alt_r', help='pynput Key name for push-to-talk (alt_r, ctrl_r, f8, ...)')
    ap.add_argument('--handsfree', action='store_true'); ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--beam', type=int, default=20)
    ap.add_argument('--no-tta', action='store_true', help='disable mirror-image averaging (slightly faster, slightly less accurate)')
    ap.add_argument('--rescorer', default='none', help="HF model for n-best re-ranking, e.g. Qwen/Qwen2.5-1.5B, or 'none'")
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--ollama', default='', help='Ollama model for context-aware correction, e.g. qwen3:4b')
    ap.add_argument('--adapter', default=''); ap.add_argument('--device', default='')
    ap.add_argument('--copy', action='store_true', help='copy to clipboard instead of typing')
    ap.add_argument('--keep-history', action='store_true', help='save clips + outputs to ~/.hush/history')
    ap.add_argument('--no-preview', action='store_true')
    ap.add_argument('--video', default='', help='read from a video file instead of the camera (testing / transcribing recordings)')
    a = ap.parse_args()
    Hush(a).run()


if __name__ == '__main__':
    main()
