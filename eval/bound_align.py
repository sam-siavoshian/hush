"""Oracle sentence boundaries for the boundary experiments (eval/bound_*): where the spoken sentence starts and
ends in each raw clip, from the clip's own audio.

Whisper (small.en, word timestamps) finds the first and last word; the exact onset and offset are then placed on
the audio energy envelope near those words (Whisper's word times are only good to ~0.1 s). Needs faster-whisper,
which the app's environment does not have:  <python with faster-whisper> eval/bound_align.py
Output: /home/user/data/bound/align.json  {key: {on, off, dur, words: [[word, start, end], ...]}}
Clips: CREMA-D (180), the MEAD tune and test clips (3 x 100) and, for MEAD, the take recorded before each of them
(its tail is the real video that precedes the clip)."""
import os, sys, json, glob, subprocess
import numpy as np

OUT = '/home/user/data/bound/align.json'
MEAD = '/home/user/data/mead'


def audio(path, sr=16000):
    b = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-ac', '1', '-ar', str(sr), '-f', 's16le', '-'],
                       capture_output=True, check=True).stdout
    return np.frombuffer(b, np.int16).astype(np.float32) / 32768.0


def envelope(x, sr=16000, hop=0.01, win=0.025):
    h, w = int(hop * sr), int(win * sr)
    n = max(1, (len(x) - w) // h + 1)
    e = np.array([np.sqrt(np.mean(x[i * h:i * h + w] ** 2) + 1e-12) for i in range(n)])
    return 20 * np.log10(e + 1e-9)


def refine(db, t_first, e_first, s_last, t_last, hop=0.01, win=0.025):
    """Speech onset / offset (s) on the energy envelope: the first loud frame between 0.3 s before Whisper's first
    word and that word's end, and the last loud frame between the last word's start and 0.5 s after its end
    (Whisper tends to stretch the first and last word over the silence next to them)."""
    floor, peak = np.percentile(db, 5), np.percentile(db, 98)
    thr = max(floor + 12, peak - 30)
    loud = np.convolve((db > thr).astype(float), np.ones(3) / 3, 'same') > 0.6   # at least 3 frames in a row
    n = len(db)
    a, b = int(max(0, (t_first - 0.30) / hop)), int(min(n, max(e_first, t_first + 0.2) / hop))
    idx = np.flatnonzero(loud[a:b])
    if len(idx) and idx[0] == 0:   # already loud where the search starts: walk back to where this run begins
        while a > 0 and loud[a - 1]:
            a -= 1
        idx = np.array([0])
    on = (a + idx[0]) * hop if len(idx) else t_first
    a2, b2 = int(max(0, min(s_last, t_last - 0.3) / hop)), int(min(n, (t_last + 0.50) / hop))
    idx = np.flatnonzero(loud[a2:b2])
    off = (a2 + idx[-1]) * hop + win if len(idx) else t_last
    return float(on), float(max(off, on + 0.1)), float(thr - floor)


def clips():
    out = [(os.path.basename(f)[:-4], f) for f in sorted(glob.glob('/home/user/data/cremad/*.flv'))]
    d = json.load(open('/home/user/data/roi/mead_split.json'))
    for a in d:
        for part in ('test', 'tune'):
            for k, _ in d[a][part]:
                out.append((k, f'{MEAD}/{a}/{k}.mp4'))
                p = k[:-3] + '%03d' % (int(k[-3:]) - 1)
                if os.path.exists(f'{MEAD}/{a}/{p}.mp4'):
                    out.append((p, f'{MEAD}/{a}/{p}.mp4'))
    return list(dict(out).items())


if __name__ == '__main__':
    from faster_whisper import WhisperModel
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    m = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=2)
    todo = [c for c in clips() if c[0] not in res]
    for i, (k, f) in enumerate(todo):
        x = audio(f)
        segs, _ = m.transcribe(x, language='en', beam_size=5, condition_on_previous_text=False, word_timestamps=True)
        words = [[w.word.strip(), round(w.start, 3), round(w.end, 3)] for s in segs for w in s.words]
        dur = len(x) / 16000
        if words:
            on, off, snr = refine(envelope(x), words[0][1], words[0][2], words[-1][1], words[-1][2])
        else:
            on, off, snr = 0.0, dur, 0.0
        res[k] = dict(on=round(on, 3), off=round(min(off, dur), 3), dur=round(dur, 3), words=words, margin_db=round(snr, 1))
        if i % 20 == 0 or i == len(todo) - 1:
            json.dump(res, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
            print(i, len(todo), k, res[k]['on'], res[k]['off'], dur, ' '.join(w[0] for w in words), flush=True)
