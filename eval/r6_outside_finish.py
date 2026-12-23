"""From candidate clips to the frozen test list, without any lip model.

    python eval/r6_outside_finish.py calibrate   # mouth opening against loudness: known pairs of benchmark dev clips against swapped sound
    python eval/r6_outside_finish.py check       # measures every candidate clip -> build/checks.json (faces and voices stay on this machine)
    python eval/r6_outside_finish.py choose      # who is who, which clips, contact sheets -> build/private_set.json
    python eval/r6_outside_finish.py publish     # -> eval/outside.jsonl, eval/outside_unused.txt

A clip must have: a face of 200 pixels or more; a crop that stays on the mouth (hush.quality.face_jump); the voice that belongs to the face. In video calls the person
shown may be listening. Nobody's lips are read to find out. Instead: over all clips of a face, does the mouth open when the sound is loud
(calibrated on the benchmark's dev clips)? And has the clip the voice that most clips of this face have?
"""
import collections, glob, json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('OPENBENCH_DATA', '/home/user/data/outside')
import numpy as np
from eval.openbench import LISTS, normalize
from eval.r6_openbench_build import B, DATA, embed, jload, jdump, mouth, voice
DEV = '/home/user/data/openbench/clips'; MOUTH = 74; EACH = 5
SAME_FACE, SAME_VOICE, KNOWN = 0.42, 0.45, 0.42


def sound(p): return np.frombuffer(subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', p, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True).stdout, np.int16).astype(np.float32)


def track(p):
    """landmarks per picture (30 a second at most), the pictures, times"""
    import cv2
    from hush.landmarks import FaceLandmarks68
    v = cv2.VideoCapture(p); fps = v.get(cv2.CAP_PROP_FPS); k = max(1, round(fps / 30)); fl = FaceLandmarks68(video_mode=True); L, F, i = [], [], 0
    while True:
        ok, f = v.read()
        if not ok: break
        if i % k == 0: L.append(fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), 1000 * i / fps)[0]); F.append(f)
        i += 1
    fl.close(); return L, F, fps / k


def opening(L, fps):
    a = np.array([np.linalg.norm(l[61:64].mean(0) - l[65:68].mean(0)) / mouth(l) if l is not None else np.nan for l in L]); t = np.arange(len(a)) / fps
    ok = np.isfinite(a); return np.interp(np.arange(0, len(a) / fps, .04), t[ok], a[ok])


def talks(ap, snd):
    """Correlation of mouth opening with loudness, both freed of slow drift, best of lags -80 to +160 ms (the lips may lead)."""
    n = min(len(ap), len(snd) // 640); e = np.log(np.sqrt((snd[:n * 640].reshape(n, 640) ** 2).mean(1)) + 30); a = ap[:n]; w = np.ones(5) / 5
    if n < 30: return 0.0
    a, e = np.convolve(a, w, 'valid'), np.convolve(e, w, 'valid'); c = []
    for k in range(-2, 5):
        u, v = (a[k:], e[:len(e) - k]) if k >= 0 else (a[:k], e[-k:]); c.append(np.corrcoef(u, v)[0, 1] if u.std() > 0 and v.std() > 0 else 0)
    return float(max(c))


def measure(p):
    from hush.quality import face_jump
    L, F, fps = track(p); s = sound(p); ok = [i for i in np.linspace(0, len(F) - 1, 8).astype(int) if L[i] is not None]
    E = np.stack([embed(F[i], L[i]) for i in ok]); return dict(jump=face_jump(L), talks=talks(opening(L, fps), s), voice=voice(s), emb=(E.mean(0) / np.linalg.norm(E.mean(0))).tolist(), aperture=opening(L, fps).round(4).tolist())


def calibrate():
    ids = [json.loads(l) for l in open(f'{LISTS}/dev.jsonl')]; ids = [c for c in ids if c['kind'] == 'webcam' and c['mouth_px'] >= MOUTH and os.path.exists(f'{DEV}/{c["id"]}.mp4')]
    by = collections.defaultdict(list)
    for c in ids: by[c['speaker']].append(c)
    X = [];
    for s, v in sorted(by.items()):
        for c in v[:4]:
            L, F, fps = track(f'{DEV}/{c["id"]}.mp4'); X.append((s, opening(L, fps), sound(f'{DEV}/{c["id"]}.mp4')))
    own = [(s, talks(a, w)) for s, a, w in X]; other = [(s, float(np.mean([talks(a, X[(i + d) % len(X)][2]) for d in (7, 19, 31, 43)]))) for i, (s, a, w) in enumerate(X)]; swap = [(s, talks(a, X[(i + 19) % len(X)][2])) for i, (s, a, w) in enumerate(X)]
    q = lambda v: np.percentile([x for _, x in v], [5, 25, 50, 75, 95]).round(2).tolist(); print(len(X), 'clips of', len(by), 'speakers; own sound', q(own), ' other sound', q(swap))
    m = lambda v: [np.mean([x for t, x in v if t == s]) for s in by]; a, b = np.array(m(own)), np.array(m(swap)); best = max(np.arange(0, .8, .01), key=lambda t: (a >= t).mean() + (b < t).mean())
    print(f'mean of up to 4 clips of a speaker: own {np.percentile(a, [5, 25, 50]).round(2)}, other {np.percentile(b, [50, 75, 95]).round(2)}; best line {best:.2f}: keeps {(a >= best).mean():.0%} of true, lets through {(b >= best).mean():.0%} of false')
    jdump(f'{B}/talks_line.json', float(best))


def check():
    from multiprocessing import get_context
    K = jload(f'{B}/checks.json', {}); C = [c for c in map(jload, sorted(glob.glob(f'{B}/clip/*.json'))) if not c.get('drop') and c['mouth_px'] >= MOUTH and c['id'] not in K]
    with get_context('spawn').Pool(3) as p:
        for n, (c, r) in enumerate(zip(C, p.imap(measure, [f'{DATA}/clips/{c["id"]}.mp4' for c in C]))):
            K[c['id']] = r
            if n % 20 == 0: jdump(f'{B}/checks.json', K)
    jdump(f'{B}/checks.json', K); print(len(K), 'clips measured')


def unit(x): m = np.mean(x, 0); return m / np.linalg.norm(m)


def group():
    """Clips that pass the checks, grouped by person. Returns {person: [clip]}, why others were left out, and one line per person."""
    from hush.quality import MAX_JUMP
    from scipy.cluster.hierarchy import linkage, fcluster
    K = jload(f'{B}/checks.json'); line = jload(f'{B}/talks_line.json'); drop = collections.Counter(); C = []
    for f in sorted(glob.glob(f'{B}/clip/*.json')):
        c = jload(f)
        if c['id'] not in K: drop['did not pass the cutting step, or face under 200 pixels'] += 1
        elif K[c['id']]['jump'] > MAX_JUMP: drop['the crop jumps'] += 1
        else: C.append(dict(c, **K[c['id']]))
    lab = fcluster(linkage(np.array([c['emb'] for c in C]), 'average', metric='cosine'), 1 - SAME_FACE, 'distance'); by = collections.defaultdict(list)
    for l, c in zip(lab, C): by[int(l)].append(c)
    for k in list(by):   # the voice of a face = the largest group of clips with one voice
        cs = by[k]; V = np.array([c['voice'] for c in cs]); G = V @ V.T >= SAME_VOICE; own = G[G.sum(1).argmax()]; m = unit(V[own]); keep = [c for c, v in zip(cs, V) if v @ m >= SAME_VOICE]
        drop['another voice than this face usually has'] += len(cs) - len(keep); by[k] = keep
    again = True
    while again:   # one person sharp here and blurred there: same voice, and the faces do not contradict it
        A = {k: (unit([c['voice'] for c in v]), unit([c['emb'] for c in v])) for k, v in by.items()}
        P = sorted(((float(A[i][0] @ A[j][0]), i, j) for i in A for j in A if i < j and A[i][0] @ A[j][0] >= .65 and A[i][1] @ A[j][1] >= .3), reverse=True); again = bool(P)
        if P: by[P[0][1]] += by.pop(P[0][2])
    D = [json.loads(l) for l in open(f'{LISTS}/dev.jsonl')]; E = {c['speaker']: [] for c in D}; dev = jload(f'{B}/dev_faces.json', {})
    for c in D:
        if c['id'] in dev: E[c['speaker']].append(dev[c['id']])
    E = {k: unit(v) for k, v in E.items() if v}; A = {k: (unit([c['voice'] for c in v]), unit([c['emb'] for c in v])) for k, v in by.items()}; note = {}
    for k in list(by):
        t = float(np.mean([c['talks'] for c in by[k]])); near = max((float(A[k][1] @ e), s) for s, e in E.items())
        # somebody else's face with the same voice: at least one of the two is a listener
        twin = max(((float(A[k][0] @ A[j][0]), j) for j in A if j != k and A[k][1] @ A[j][1] < .3), default=(0, None))
        note[k] = dict(talks=round(t, 2), dev=round(near[0], 2), same_voice=round(twin[0], 2), twin=twin[1], clips=len(by[k]), recs=sorted({c['rec'] for c in by[k]}))
        why = 'known from the benchmark' if near[0] >= KNOWN else 'the mouth does not follow the sound (listener)' if t < line else None
        if why: drop[why] += len(by[k]); note[k]['out'] = why; by.pop(k)
    return by, drop, note


def dev_faces():
    """Face vectors of the benchmark's dev clips (this machine only)."""
    import cv2
    from hush.landmarks import FaceLandmarks68
    D = [json.loads(l) for l in open(f'{LISTS}/dev.jsonl')]; out = {}; fl = FaceLandmarks68(video_mode=False)
    for c in D:
        p = f'{DEV}/{c["id"]}.mp4'
        if not os.path.exists(p): continue
        v = cv2.VideoCapture(p); n = int(v.get(7)); X = []
        for i in np.linspace(0, n - 1, 5).astype(int):
            v.set(1, i); ok, f = v.read(); l = fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))[0] if ok else None
            if l is not None: X.append(embed(f, l))
        if X: out[c['id']] = unit(X).tolist()
    jdump(f'{B}/dev_faces.json', out); print(len(out), 'of', len(D), 'dev clips')


def choose():
    by, drop, note = group()
    for k, n in sorted(note.items(), key=lambda x: x[1]['recs']): print(k, n)
    print(dict(drop)); print(len(by), 'people', sum(map(len, by.values())), 'clips;', sum(len(v) >= 2 for v in by.values()), 'with 2 or more,', sum(len(v) >= 4 for v in by.values()), 'with 4 or more')


if __name__ == '__main__': dict(calibrate=calibrate, check=check, dev_faces=dev_faces, choose=choose)[sys.argv[1]]()
