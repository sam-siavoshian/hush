"""The corpus of r6_opentrain_harvest.py as training data: splits, filters, batches, webcam-like damage.

    python eval/r6_opentrain_data.py match      # score how well lips fit the text of every new clip (resumable)
    python eval/r6_opentrain_data.py stats      # what is in each split

Splits are by devroom: the whole rooms of a tenth of the FOSDEM talks are 'dev' (new speakers, used to choose settings);
nobody named in a dev talk is in 'train'. The benchmark's reserved speakers and recordings (r6/openbench) are in neither.
"""
import os, sys, glob, json, re, hashlib, functools
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT, unpack

FILLERS = {'UH', 'UM', 'UHM', 'ERM', 'HMM', 'MM', 'MHM', 'EH'}


def norm(name):
    return ' '.join(re.sub(r'[^\w ]', ' ', (name or '').lower()).split())


@functools.lru_cache(None)
def reserved(x):
    """Is this address or name kept by the open benchmark? Its own check (hashes), plus, where this machine still has it, the first
    list in clear text, compared without regard to accents and punctuation. No list = an error, not "nothing is reserved"."""
    from eval.openbench import is_reserved
    return is_reserved(x) or norm(x) in _first_list()


@functools.lru_cache(1)
def _first_list():
    out, p = set(), os.path.join(OT, 'idx', 'reserved_first.txt')
    for l in open(p, encoding='utf-8') if os.path.exists(p) else []:
        if l.startswith('#') or not l.strip(): continue
        page, _, names = l.rstrip('\n').partition('\t'); out |= {norm(page)} | {norm(n) for n in names.split(',')}
    return out - {''}


TEST_EVENTS = ('State of the Map', 'DebConf')      # r6/speed's test set outside FOSDEM: never trained or tuned on


def free(t, test_events=False):
    """Not reserved by the open benchmark: neither the talk (page, file) nor anyone named in it."""
    if not test_events and t['source'].startswith(TEST_EVENTS): return False
    y, slug = t['source'][-4:], t['page'].rstrip('/').split('/')[-1]
    return not any(reserved(x) for x in [t['page'], t['url'], f'https://archive.fosdem.org/{y}/schedule/event/{slug}/', *t['persons']])


@functools.lru_cache(1)
def talks():
    out = {}
    for f in ('fosdem', 'nasa'):
        p = f'{OT}/idx/{f}.json'
        if os.path.exists(p):
            out.update({t['id']: t for t in json.load(open(p))})
    return out


def dropped():
    """(talks, clips) that r6/openbench found to look or sound like a report or sealed speaker (eval/r6_opentrain_drop.json). The first
    comparison of recipes began before that answer: while $OT/idx/sweep_frozen exists its data stay as they were (no final weights then)."""
    p = os.path.join(ROOT, 'eval', 'r6_opentrain_drop.json')
    if os.path.exists(f'{OT}/idx/sweep_frozen') or not os.path.exists(p): return set(), set()
    d = json.load(open(p)); return set(d['talks']), set(d['clips'])


def held():
    p = os.path.join(ROOT, 'eval', 'r6_opentrain_held.json')
    return set(json.load(open(p))['talks']) if os.path.exists(p) else set()


def study():
    """Talks of the people another study reads: not in 'train'. The few in the fixed evaluation clips are left out when results are counted."""
    p = os.path.join(ROOT, 'eval', 'r6_opentrain_study.json')
    return set(json.load(open(p))['talks']) if os.path.exists(p) else set()


def split_of(t):
    if t['source'].startswith('NASA'):                     # clear video, never in 'train': 'clear' to mix in, a third of the recordings held out
        return 'clear-dev' if int(hashlib.md5(('clear' + t['room']).encode()).hexdigest(), 16) % 3 == 0 else 'clear'
    if t['source'].startswith('FOSDEM') and int(hashlib.md5(('dev' + t['room']).encode()).hexdigest(), 16) % 9 == 0:
        return 'dev'
    return 'train'


def cuts(faces):
    """Largest frame-to-frame change of the face picture, relative to the typical one: a switch to another person or camera."""
    d = np.abs(np.diff(faces[:, ::4, ::4].astype(np.float32), axis=0)).mean((1, 2))
    return float(d.max())


def clips(split=None, min_match=0.3, max_cut=22.0, all_clips=False):
    """[dict(id, talk, file, k, n, text, split, ...)]; needs the match scores unless all_clips."""
    scores = {}
    if os.path.exists(f'{OT}/match.jsonl'):
        for l in open(f'{OT}/match.jsonl'):
            r = json.loads(l); scores[r['id']] = r
    T = talks(); f = f'{OT}/idx/face_leaks.json'
    leak = json.load(open(f)) if os.path.exists(f) and not all_clips else {}          # faces of benchmark or dev speakers (r6_opentrain_faces.py)
    off = {}                                                   # talks whose picture and sound are not in step (r6_opentrain_lag.py)
    if not all_clips:
        from r6_opentrain_lag import out_of_step
        off = out_of_step()
    gone, gone_clips = dropped(); gone_names = {norm(p) for k in gone if k in T for p in T[k]['persons']}
    kept = held(); kept_names = {norm(p) for k in kept if k in T for p in T[k]['persons']}
    others = study(); dev_names = {norm(p) for t in T.values() if split_of(t) == 'dev' for p in t['persons']}
    out = []
    for f in sorted(glob.glob(f'{OT}/clips/*.npz')):
        tid = os.path.basename(f)[:-4]
        if tid.endswith('.tmp') or tid not in T: continue
        t = T[tid]; names = {norm(p) for p in t['persons']}; sp = split_of(t)
        if tid in gone or not free(t) or tid in off or names & gone_names: continue
        if tid in kept or names & kept_names: sp = 'held'            # r6/cohort's webcam speakers: in neither part
        if sp == 'train' and (names & dev_names or tid in others): continue
        if split and sp != split: continue
        for m in json.loads(np.load(f)['meta'].tobytes()):
            text = ' '.join(w for w in m['text'].split() if w not in FILLERS); i = f'{tid}#{m["k"]}'
            if len(text.split()) < 3 or i in leak or i in gone_clips: continue
            r = scores.get(i)
            if not all_clips and (r is None or r['cut'] > max_cut or r['margin'] < min_match or r['talk_margin'] < 0.5): continue
            out.append(dict(m, id=i, talk=tid, file=f, text=text, split=sp, **({k: r[k] for k in ('margin', 'loss', 'cut')} if r else {})))
    return out


def leaks():
    """Is anything already downloaded reserved? Counted over every finished talk, whether or not it gave clips."""
    from eval.openbench import is_reserved
    T = talks(); D = [os.path.basename(f)[:-5] for f in glob.glob(f'{OT}/done/*.json')]; have = [T[d] for d in D if d in T]
    hit = lambda t, f: any(f(x) for x in [t['page'], t['url'], *t['persons']])
    print(len(D), 'talks downloaded,', len(D) - len(have), 'not in the index;', sum(hit(t, is_reserved) for t in have), 'reserved by is_reserved,',
          sum(not free(t) for t in have), 'with the first list added;', sum(not free(t) for t in T.values()), 'of', len(T), 'in the whole index')


def crops(c, faces=False):
    z = np.load(c['file']); a, b = ('f', 'fo') if faces else ('m', 'mo')
    return unpack(z[f'{a}{c["k"]}'], z[f'{b}{c["k"]}'])


# ------------------------------------------------------------------ damage as from a poor webcam
def damage(x, rng, p=0.5):
    """x: (T,96,96) float 0..255. With chance p: lower resolution, video compression, sensor noise, dim or uneven light,
    a little defocus, a low camera (the picture squeezed and sheared from top to bottom)."""
    if rng.random() > p: return x
    T = len(x)
    if rng.random() < .35:                                   # camera below the face: the upper part is farther away
        k = rng.uniform(2, 9); s = rng.uniform(0, 5)
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [95, 0], [95, 95], [0, 95]]), np.float32([[k, s], [95 - k, s], [95 + k / 2, 95], [-k / 2, 95]]))
        x = np.stack([cv2.warpPerspective(f, M, (96, 96), borderMode=cv2.BORDER_REPLICATE) for f in x])
    if rng.random() < .3:                                    # dim, flat light with a gradient across the face
        g = rng.uniform(.35, .9); a = rng.uniform(-.35, .35)
        x = x * g * (1 + a * np.linspace(-1, 1, 96, dtype=np.float32))[None, None] + rng.uniform(0, 25)
    if rng.random() < .5:                                    # a small mouth, enlarged
        s = int(rng.integers(34, 80)); x = np.stack([cv2.resize(cv2.resize(f, (s, s), interpolation=cv2.INTER_AREA), (96, 96), interpolation=cv2.INTER_LINEAR) for f in x])
    if rng.random() < .4:                                    # sensor noise, partly fixed
        sd = rng.uniform(2, 11); x = x + rng.normal(0, sd, x.shape).astype(np.float32) + rng.normal(0, sd / 3, (1, 96, 96)).astype(np.float32)
    x = np.clip(x, 0, 255).astype(np.float32)
    if rng.random() < .5:                                    # block compression, quality drifting in time
        q = int(rng.integers(12, 60))
        x = np.stack([cv2.imdecode(cv2.imencode('.jpg', f.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q + 8 * (i // 12 % 2)])[1], 0) for i, f in enumerate(x)]).astype(np.float32)
    if rng.random() < .12 and T > 20:                        # a few repeated frames
        idx = np.arange(T); j = rng.integers(1, T, max(1, T // 20)); idx[j] = idx[j] - 1; x = x[idx]
    return x


def match(batch=8):
    """Per clip: attention loss of the untrained main model for the true text, and for texts of other clips of the same
    length. Lips that belong to the text score far better than chance: the margin says so without reading the clip."""
    import torch, time
    from hush.recognizer import Recognizer
    from hush.adapt import Tokenizer, to_input
    from r6_opentrain_fast import prepare, encode, text_scores
    torch.set_num_threads(int(os.environ.get('THREADS', 4)))
    rec = Recognizer(device='cpu', beam=5, fast=False); tok = Tokenizer(rec.token_list); m = prepare(rec.model).eval()
    done = {json.loads(l)['id'] for l in open(f'{OT}/match.jsonl')} if os.path.exists(f'{OT}/match.jsonl') else set()
    todo = {}
    for c in clips(all_clips=True): todo.setdefault(c['talk'], []).append(c)
    pool = [tok(c['text']) for cs in todo.values() for c in cs]; rng = np.random.default_rng(0); n = 0; t0 = time.time()
    with torch.no_grad(), open(f'{OT}/match.jsonl', 'a') as out:
        for talk, cs in todo.items():
            if all(c['id'] in done for c in cs): continue
            rows = []
            for c in cs:
                y = tok(c['text']); near = sorted(rng.choice(len(pool), min(200, len(pool)), replace=False), key=lambda i: abs(len(pool[i]) - len(y)))
                neg = [pool[i] for i in near if pool[i] != y][:4]
                x = to_input(crops(c)).unsqueeze(0)
                with torch.autocast('cpu', dtype=torch.bfloat16): enc = encode(m, x)
                l = text_scores(m, enc, [y] + neg)
                rows.append(dict(id=c['id'], loss=round(l[0], 4), margin=round(float(np.mean(l[1:])) - l[0], 4), cut=round(cuts(crops(c, True)), 1)))
            tm = round(float(np.median([r['margin'] for r in rows])), 4)
            for r in rows: out.write(json.dumps(dict(r, talk_margin=tm)) + '\n')
            out.flush(); n += len(rows)
    print(f'{n} clips scored in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    if sys.argv[1] == 'leaks':
        leaks()
    elif sys.argv[1] == 'match':
        match()
    else:
        A, C = clips(all_clips=True), clips()
        for s in ('train', 'dev', 'held'):
            for name, L in (('all', A), ('used', C)):
                L = [c for c in L if c['split'] == s]
                print(f'{s:5s} {name:4s} {len(L):6d} clips {sum(c["n"] for c in L) / 90000:6.2f} h  {len({c["talk"] for c in L}):4d} talks  {sum(c["kind"] == "full" for c in L):6d} full  '
                      f'{sum(len(c["text"].split()) for c in L):7d} words')
