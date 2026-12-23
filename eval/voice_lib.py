"""Shared pieces for the voice-label study (eval/voice_*.py, docs/research/voice_labels.md).

Question: the user talks aloud with the camera on and a local audio recognizer writes the text; is training on
hundreds of such clips worth more than, or does it add to, 20 recorded sentences with known text?
Proxy: six MEAD actors (research-only, CC BY-NC; nothing from it is stored in this repository). MEAD clips have
sound, so Whisper (openai/whisper-base.en, run locally on the CPU) labels them the way the app feature would.
Test clips are the 50 of the frozen split of eval/selfadapt_lib.py. Everything derived lives in /home/user/data/voice.
"""
import sys, os, json, glob, re, subprocess, time, importlib.util
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

V = '/home/user/data/voice'
MEAD, CROPS, FROZEN = '/home/user/data/mead', '/home/user/data/mead_crops', '/home/user/data/selfadapt/splits'
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voice_results.log')
TUNE, TEST = ['M007', 'W040', 'M005'], ['M009', 'W036', 'W038']   # tune = the three every earlier recipe was chosen on
ACTORS = TUNE + TEST
WHISPER = 'openai/whisper-base.en'
NUM = dict(zip('0 1 2 3 4 5 6 7 8 9 10 11 12'.split(), 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE'.split()))


def norm(text):
    """Upper case, words and apostrophes only, small numbers spelled out (as eval/adapt_many.py does)."""
    t = re.sub(r"[^A-Z0-9' ]+", ' ', text.upper().replace('\u2019', "'"))
    return ' '.join(NUM.get(w, w) for w in t.split())


def audio_16k(path):
    """Mono 16 kHz float32 samples of a video's sound track, decoded in memory (nothing is written)."""
    b = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'],
                       capture_output=True, check=True).stdout
    return np.frombuffer(b, np.int16).astype(np.float32) / 32768.0


def dist(a, b):
    a, b = a.split(), b.split(); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def wer(refs, hyps):
    return sum(dist(r, h) for r, h in zip(refs, hyps)) / max(1, sum(len(r.split()) for r in refs))


def same_sentence(a, b, tol=0.35):
    return dist(a, b) <= tol * max(len(a.split()), len(b.split()))


def asr(actor):
    """{clip: {'text', 'conf', 'secs'}} from eval/voice_asr.py (normalized text is norm(text))."""
    p = f'{V}/asr/{actor}.json'
    return json.load(open(p)) if os.path.exists(p) else {}


def truth():
    """{clip: true text} from eval/voice_truth.py (vote over every take of the same sentence, then hand-checked)."""
    return json.load(open(f'{V}/truth.json'))


def split(actor):
    return json.load(open(f'{V}/splits/{actor}.json'))


def crops(actor, name):
    return np.load(f'{CROPS}/{actor}/{name}.npy')


def adapt_module():
    """hush/adapt.py as committed (git HEAD) when the study started. Another change to that file was in progress
    while this ran; a frozen copy keeps every arm on the same recipe."""
    p = f'{V}/adapt_head.py'
    if not os.path.exists(p):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        open(p, 'w').write(subprocess.run(['git', 'show', 'HEAD:hush/adapt.py'], cwd=root, capture_output=True, text=True, check=True).stdout)
    spec = importlib.util.spec_from_file_location('adapt_head', p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def log_result(**kw):
    kw['time'] = time.strftime('%m-%d %H:%M')
    with open(LOG, 'a') as f:
        f.write(json.dumps(kw) + '\n')
    print(json.dumps(kw), flush=True)
