"""Round 7, test T2: the shared ground (Lombard Grid, CC BY 4.0, Zenodo 3736465): people, sentences, mouth crops, features.

  python eval/r7_grid.py crops [--part 0/4]     # needs lombardgrid_front.zip, _json.zip, _alignment.zip in $LOMBARD; 25 frames a second, the app's own pipeline
  python eval/r7_grid.py features [--part 0/4]  # frozen front-end of Hush's main model, 512 numbers a frame
  python eval/r7_grid.py pca                    # mean, directions and scale from the training people only -> 64 numbers a frame
  python eval/r7_grid.py pixels                 # control features that never saw text: the crop's own pixels, PCA from the training people only
  python eval/r7_grid.py check                  # is everything here, and the same as on other machines?

  from eval import r7_grid as G
  G.people('train'|'tune'|'test')               # by hash; fixed
  G.items('s2', 'test')                         # [{id, text (six words), cond p|l}]; parts of a tune/test person: 'test', 'known', 'silent'; train people: 'all'
  G.feats(id, dim=64)                           # (frames, dim) float32, whitened PCA; dim=None: the 512 raw numbers
  G.feats(id, dim=64, kind='pixels')            # the same from pixels (48 x 48, at most 128 directions); no network, no text, one frame at a time

What the features know: conv3d + ResNet-18 of the main lip model, before its projection and before any layer that looks along time, except that
the first convolution spans 5 frames. They were trained by reading speech (LRS3 and others, not Grid), for BOTH readers alike.

Every person says about 50 sentences, each once in a plain and once in a loud (Lombard) voice. Both versions of a sentence are always on the same side of
every split: a sentence that is 'known' or 'silent' for a person is never in that person's test.
"""
import sys, os, json, glob, zipfile, tempfile, hashlib, functools, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

SRC = os.environ.get('LOMBARD', '/home/user/data/lombard')
OUT = os.environ.get('R7_GRID', '/home/user/data/r7grid')
SLOTS = [dict(b='BIN', l='LAY', p='PLACE', s='SET'), dict(b='BLUE', g='GREEN', r='RED', w='WHITE'), dict(a='AT', b='BY', i='IN', w='WITH'),
         {c: c.upper() for c in 'abcdefghijklmnopqrstuvxyz'}, dict(zip('z123456789', 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split())),
         dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON')]                       # 4*4*4*25*10*4 = 64,000 sentences, 15.97 bits
WORDS = [list(s.values()) for s in SLOTS]
N_TRAIN, N_TUNE = 34, 10
N_TEST, N_KNOWN = 15, 10                                                       # sentences (each in up to two voices) of a tune or test person


def rank(x):
    return hashlib.sha256(('hush-r7:' + x).encode()).hexdigest()


def words(code):
    return [s[c] for s, c in zip(SLOTS, code)]


@functools.lru_cache(1)
def table():
    """{person: [{id, cond, code, text}]}: correct recordings that have a front video."""
    v = {os.path.basename(n)[:-4] for n in zipfile.ZipFile(f'{SRC}/lombardgrid_front.zip').namelist() if n.endswith('.mov')}
    js = zipfile.ZipFile(f'{SRC}/lombardgrid_json.zip'); out = {}
    for n in js.namelist():
        if not n.endswith('.json') or 'MACOSX' in n: continue
        s = os.path.basename(n)[:-5]
        for r in json.loads(js.read(n)):
            k = f"{s}_{r['COND']}_{r['UTTERANCE']}"
            if r['STATUS'] == 'CORRECT' and k in v: out.setdefault(s, {})[k] = dict(id=k, cond=r['COND'], code=r['UTTERANCE'], text=words(r['UTTERANCE']))
    return {s: [d[k] for k in sorted(d)] for s, d in out.items()}


def people(group=None):
    o = sorted(table(), key=rank); g = dict(train=o[:N_TRAIN], tune=o[N_TRAIN:N_TRAIN + N_TUNE], test=o[N_TRAIN + N_TUNE:])
    return o if group is None else g[group]


def items(person, part='all', ready=True):
    """A person's recordings in a fixed order. Sentences are ordered by hash: the first 15 are 'test', the next 10 'known', the rest 'silent'."""
    d = [r for r in table()[person] if not ready or os.path.exists(f'{OUT}/feat/{r["id"]}.npy')]
    if part == 'all': return d
    codes = sorted({r['code'] for r in table()[person]}, key=lambda c: rank(person + c))
    part = dict(test=codes[:N_TEST], known=codes[N_TEST:N_TEST + N_KNOWN], silent=codes[N_TEST + N_KNOWN:])[part]
    return sorted((r for r in d if r['code'] in part), key=lambda r: (part.index(r['code']), r['cond'] != 'p'))


@functools.lru_cache(1)
def _pair_weights():
    S = {(s, r['code']) for s, d in table().items() for r in d}; n = len(S); pair, a, b = ({} for _ in range(3))
    for _, c in S:
        for d, k in ((pair, c[0] + c[3]), (a, c[0]), (b, c[3])): d[k] = d.get(k, 0) + 1
    return {k: a[k[0]] * b[k[1]] / (n * v) for k, v in pair.items()}


def letter_weight(code):
    """The corpus is not random: the first word tells 0.35 bits about the letter (LAY goes with T, SET with D; found by r6/activity). Weight of a clip that
    makes the two independent, p(word) p(letter) / p(word, letter) over all 54 people. Letter errors are given plain and with these weights."""
    return _pair_weights()[code[0] + code[3]]


def phones(id):
    """[(phone, start, seconds)] from the corpus's own forced alignment of the sound (for looking, never for reading)."""
    return [(p['phone'], p['offset'], p['duration']) for p in json.loads(_align().read(f'lombardgrid/alignment/{id}.json'))[id]]


@functools.lru_cache(1)
def _align():
    return zipfile.ZipFile(f'{SRC}/lombardgrid_alignment.zip')


def crops_part(i, k):
    import cv2; cv2.setNumThreads(1)
    from eval.e2e_cremad import HushPipeline, read_video
    z = zipfile.ZipFile(f'{SRC}/lombardgrid_front.zip'); name = {os.path.basename(n)[:-4]: n for n in z.namelist() if n.endswith('.mov')}
    os.makedirs(f'{OUT}/crops', exist_ok=True); pipe = HushPipeline(); bad = 0
    ids = [r['id'] for s in people() for r in table()[s]][i::k]
    for j, id in enumerate(ids):
        out = f'{OUT}/crops/{id}.npy'
        if os.path.exists(out): continue
        with tempfile.NamedTemporaryFile(suffix='.mov') as t:
            t.write(z.read(name[id])); t.flush(); fr, fps = read_video(t.name)
        if len(fr) < 10: bad += 1; print('broken video in the archive:', id, flush=True); continue
        c = pipe.crops(fr, fps); pipe.fl.close()
        if c is None: bad += 1; print('no face:', id, flush=True); continue
        np.save(out + f'.{i}.npy', c); os.replace(out + f'.{i}.npy', out)
        if j % 50 == 0: print(f'part {i}: {j}/{len(ids)}', flush=True)
    print(f'part {i} finished, {bad} left out', flush=True)


def features_part(i, k):
    import torch
    from hush.recognizer import Recognizer
    from hush.adapt import to_input
    torch.set_num_threads(1); front = Recognizer(beam=1).model.encoder.frontend.eval(); os.makedirs(f'{OUT}/feat', exist_ok=True)
    for f in sorted(f for f in glob.glob(f'{OUT}/crops/*.npy') if os.path.basename(f).count('.') == 1)[i::k]:
        out = f'{OUT}/feat/{os.path.basename(f)}'
        if os.path.exists(out): continue
        with torch.no_grad(): h = front(to_input(np.load(f)).unsqueeze(0))[0]
        np.save(out + f'.{i}.npy', h.numpy().astype(np.float16)); os.replace(out + f'.{i}.npy', out)
    print(f'part {i} finished', flush=True)


def pca():
    X = np.concatenate([np.load(f'{OUT}/feat/{r["id"]}.npy').astype(np.float64) for s in people('train') for r in items(s)]); m = X.mean(0)
    w, V = np.linalg.eigh((X - m).T @ (X - m) / len(X)); o = np.argsort(-w); w, V = w[o], V[:, o]; V = V * np.sign(V[np.abs(V).argmax(0), range(V.shape[1])])
    np.savez(f'{OUT}/pca.npz', mean=m, V=V, var=w); print('frames', len(X), 'variance kept by 16/32/64/128:', [round(float(w[:n].sum() / w.sum()), 3) for n in (16, 32, 64, 128)])


@functools.lru_cache(1)
def _pca():
    z = np.load(f'{OUT}/pca.npz'); return z['mean'], z['V'], z['var']


def small(id):
    """The crop at 48 x 48 as numbers around 0 (one frame at a time, nothing normalised per clip)."""
    x = np.load(f'{OUT}/crops/{id}.npy').astype(np.float32); return (x.reshape(len(x), 48, 2, 48, 2).mean((2, 4)).reshape(len(x), -1) / 255 - .5)


def pixels(keep=128):
    n, m, C = 0, 0., 0.
    for s in people('train'):
        for r in items(s): x = small(r['id']).astype(np.float64); n += len(x); m = m + x.sum(0); C = C + x.T @ x
    m = m / n; w, V = np.linalg.eigh(C / n - np.outer(m, m)); o = np.argsort(-w)[:keep]; total = w.sum(); w, V = w[o], V[:, o]; V = V * np.sign(V[np.abs(V).argmax(0), range(keep)])
    np.savez(f'{OUT}/pca_pixels.npz', mean=m, V=V, var=w); os.makedirs(f'{OUT}/feat_pixels', exist_ok=True)
    for s in people():
        for r in items(s): np.save(f'{OUT}/feat_pixels/{r["id"]}.npy', ((small(r['id']) - m) @ V / np.sqrt(w)).astype(np.float32))
    print('pixels: frames', n, 'variance kept by 16/32/64/128:', [round(float(w[:k].sum() / total), 3) for k in (16, 32, 64, 128)])


def feats(id, dim=64, kind='net'):
    if kind == 'pixels': return np.load(f'{OUT}/feat_pixels/{id}.npy')[:, :dim]
    h = np.load(f'{OUT}/feat/{id}.npy').astype(np.float64)
    if dim is None: return h.astype(np.float32)
    m, V, w = _pca(); return ((h - m) @ V[:, :dim] / np.sqrt(w[:dim])).astype(np.float32)


def check():
    T = table(); n = sum(map(len, T.values())); have = sum(len(items(s)) for s in T)
    d = hashlib.sha256(json.dumps([[g, [[s, p, [r['id'] for r in items(s, p, False)]] for s in people(g) for p in (('all',) if g == 'train' else ('test', 'known', 'silent'))]] for g in ('train', 'tune', 'test')]).encode()).hexdigest()[:12]
    print(f'split {d} (must be the same everywhere); {have} of {n} recordings have features')
    for g in ('train', 'tune', 'test'): print(g, len(people(g)), 'people,', sum(len(items(s)) for s in people(g)), 'recordings:', ' '.join(people(g)))
    f = [np.load(f'{OUT}/feat/{r["id"]}.npy') for s in people('tune') for r in items(s)[:3]]
    p = [feats(r['id'], 128, 'pixels') for s in people('tune') for r in items(s)[:3]] if os.path.exists(f'{OUT}/feat_pixels') else []
    if p: print('pixel features of the same: mean', round(float(np.mean([x.mean() for x in p])), 5), 'spread', round(float(np.mean([x.std() for x in p])), 5))
    if f: print('features of 30 recordings: mean', round(float(np.mean([x.mean() for x in f])), 5), 'spread', round(float(np.mean([x.std() for x in f])), 5), '(compare to 3 digits)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step', choices=['crops', 'features', 'pca', 'pixels', 'check']); ap.add_argument('--part', default='0/1'); a = ap.parse_args(); p = tuple(map(int, a.part.split('/')))
    dict(crops=lambda: crops_part(*p), features=lambda: features_part(*p), pca=pca, pixels=pixels, check=check)[a.step]()
