"""Add a MEAD actor to the label-free study without touching the shared split of the first three actors.

eval/adapt_many.py builds its references from every *.json in /home/user/data/mead, so a new transcript file there
shifts the pool/test split of the existing actors. This script keeps new transcripts in /home/user/data/mead_extra
and freezes each new actor's split in /home/user/data/selfadapt/splits/{actor}.json.

  python eval/selfadapt_fetch.py fetch M009          # videos (eval/mead_fetch.py)
  <tools venv>/python eval/selfadapt_fetch.py transcribe M009     # needs faster-whisper
  python eval/selfadapt_fetch.py split M009          # 50 test sentences, 150 pool clips of other sentences
  python eval/selfadapt_fetch.py crop M009           # mouth crops of those 200 clips with the app's pipeline
  <tools venv>/python eval/selfadapt_fetch.py transcribe_more M007 ; python eval/selfadapt_fetch.py more_pool M007 ; ... crop M007
                                                     # a second unlabelled pool ('pool2') of clips that are not test sentences
"""
import sys, os, json, glob, shutil, tempfile, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTRA, SPL, CROPS = '/home/user/data/mead_extra', '/home/user/data/selfadapt/splits', '/home/user/data/mead_crops'


def transcribe(actor):
    import eval.mead_fetch as M
    os.makedirs(EXTRA, exist_ok=True)
    real = M.DATA
    out, tmp = f'{real}/{actor}.json', f'{EXTRA}/{actor}.json'

    _open, _replace, _exists = open, os.replace, os.path.exists
    fix = lambda p: p.replace(out, tmp) if isinstance(p, str) else p
    import builtins
    builtins.open = lambda p, *a, **k: _open(fix(p), *a, **k)
    os.replace = lambda a_, b_: _replace(fix(a_), fix(b_))
    os.path.exists = lambda p: _exists(fix(p))
    M.transcribe(actor)


def transcribe_more(actor, n=320, threads=2):
    """Transcribe up to n clips that have no transcript yet -> mead_extra/{actor}_more.json (to grow the unlabelled
    pool: a clip may join it only if its transcript shows it is not one of the test sentences)."""
    import random, subprocess, numpy as np
    from faster_whisper import WhisperModel
    have = set()
    for f in glob.glob(f'/home/user/data/mead/{actor}*.json') + glob.glob(f'{EXTRA}/{actor}.json'):
        have |= set(json.load(open(f)))
    out = f'{EXTRA}/{actor}_more.json'; os.makedirs(EXTRA, exist_ok=True)
    res = json.load(open(out)) if os.path.exists(out) else {}
    files = sorted(f for f in glob.glob(f'/home/user/data/mead/{actor}/*.mp4') if os.path.basename(f) not in have)
    random.Random(1).shuffle(files)
    m = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=threads)
    for i, f in enumerate(files[:n]):
        k = os.path.basename(f)
        if k in res:
            continue
        b = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', f, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True, check=True).stdout
        segs, _ = m.transcribe(np.frombuffer(b, np.int16).astype(np.float32) / 32768.0, language='en', beam_size=5, condition_on_previous_text=False)
        res[k] = ' '.join(s.text.strip() for s in segs).strip()
        if i % 20 == 0:
            json.dump(res, open(out + '.tmp', 'w'), indent=0); os.replace(out + '.tmp', out)
    json.dump(res, open(out + '.tmp', 'w'), indent=0); os.replace(out + '.tmp', out)
    print(actor, len(res), 'more transcripts')


def more_pool(actor):
    """Extend the frozen split with key 'pool2': newly transcribed clips that are clearly not a test sentence
    (more than half of the words differ from every test reference). Their text is stored only to report label quality."""
    from hush.adapt import normalize_text
    from eval.adapt_many import _dist, _words
    s = json.load(open(f'{SPL}/{actor}.json'))
    more = {k[:-4]: _words(normalize_text(v)) for k, v in json.load(open(f'{EXTRA}/{actor}_more.json')).items()}
    tests = [s['text'][k] for k in s['test']]; used = set(s['pool']) | set(s['test'])
    far = lambda t: all(_dist(t, r) > 0.5 * max(len(t.split()), len(r.split())) for r in tests)
    pool2 = [k for k in sorted(more) if k not in used and len(more[k].split()) >= 3 and far(more[k])]
    s['pool2'] = pool2; s['text'].update({k: more[k] for k in pool2})
    json.dump(s, open(f'{SPL}/{actor}.json.tmp', 'w')); os.replace(f'{SPL}/{actor}.json.tmp', f'{SPL}/{actor}.json')
    print(actor, len(more), 'new transcripts ->', len(pool2), 'extra pool clips')


def split(actor):
    import eval.adapt_many as A
    d = tempfile.mkdtemp()
    for f in glob.glob('/home/user/data/mead/*.json') + [f'{EXTRA}/{actor}.json']:
        shutil.copy(f, d)
    A.DATA = d
    tr, te, text = A.split(actor, 150)
    shutil.rmtree(d)
    os.makedirs(SPL, exist_ok=True)
    json.dump(dict(pool=tr, test=te, text={k: text[k] for k in tr + te}), open(f'{SPL}/{actor}.json', 'w'))
    print(actor, len(tr), 'pool clips of', len({text[k] for k in tr}), 'sentences;', len(te), 'test clips,', sum(len(text[k].split()) for k in te), 'words')


def crop(actor):
    import cv2, numpy as np
    from eval.e2e_cremad import HushPipeline
    s = json.load(open(f'{SPL}/{actor}.json'))
    dst = f'{CROPS}/{actor}'; os.makedirs(dst, exist_ok=True)
    hp = HushPipeline()
    for k in s['test'] + s['pool'] + s.get('pool2', []):
        p = f'{dst}/{k}.npy'
        if os.path.exists(p) or os.path.exists(p + '.none'):
            continue
        cap = cv2.VideoCapture(f'/home/user/data/mead/{actor}/{k}.mp4'); fps = cap.get(cv2.CAP_PROP_FPS); fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(cv2.resize(f, (round(f.shape[1] * 720 / f.shape[0]), 720), interpolation=cv2.INTER_AREA))
        c = hp.crops(fr, fps)
        if c is None:
            open(p + '.none', 'w').close()
        else:
            np.save(p, c)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step'); ap.add_argument('actor'); a = ap.parse_args()
    if a.step == 'fetch':
        import eval.mead_fetch as M; M.fetch(a.actor)
    else:
        {'transcribe': transcribe, 'split': split, 'crop': crop, 'transcribe_more': transcribe_more, 'more_pool': more_pool}[a.step](a.actor)
