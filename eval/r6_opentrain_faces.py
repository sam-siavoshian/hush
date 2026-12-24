"""Is somebody from the open benchmark in the training corpus? The named speakers are left out by name; hosts of question
rounds are not named, so faces are compared too (SFace, OpenCV zoo, Apache 2.0). Used only here, to leave clips out.

    python eval/r6_opentrain_faces.py embed      # one face vector per corpus clip and per benchmark clip (resumable)
    python eval/r6_opentrain_faces.py leaks      # -> $OT/idx/face_leaks.json: clips that look like a benchmark or dev speaker
    python eval/r6_opentrain_faces.py times      # -> eval/r6_opentrain_clips.tsv: page, start, end, licence of every training clip
"""
import os, sys, json, glob
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT
import r6_opentrain_data as D
WEBCAM = ('f2021_mame', 'f2021_reuse', 'f2021_webperf_browser_contributions', 'f2021_hypercore')      # W01 to W04 of r6/cohort: personal training from
STRICT = 0.45        # these weights is measured on them (r6/objective), so nobody even near them may be in the training set
SAME = 0.50          # cosine; OpenCV's threshold for "same person" is 0.363 on full-size colour photographs, too low here: see `leaks`


def vector(frames, det, rec):
    """Mean face vector over a few frames; None without a detectable face."""
    v = []
    for f in frames:
        if f.ndim == 2: f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        else: f = cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        s = 320 / max(f.shape[:2]); f = cv2.resize(f, None, fx=s, fy=s) if s > 1 or max(f.shape) > 640 else f
        f = cv2.copyMakeBorder(f, 60, 60, 60, 60, cv2.BORDER_REPLICATE); det.setInputSize((f.shape[1], f.shape[0])); r = det.detect(f)[1]
        if r is None: continue
        q = rec.feature(rec.alignCrop(f, max(r, key=lambda x: x[2])))[0]; v.append(q / np.linalg.norm(q))
    if not v: return None
    m = np.mean(v, 0); return m / np.linalg.norm(m)


def embed():
    cv2.setNumThreads(1); det = cv2.FaceDetectorYN.create(f'{OT}/models/yunet.onnx', '', (320, 320), 0.6); rec = cv2.FaceRecognizerSF.create(f'{OT}/models/sface.onnx', '')
    p = f'{OT}/faces.npz'; V = dict(np.load(p)) if os.path.exists(p) else {}; n0 = len(V)
    for c in D.clips(all_clips=True):
        if c['id'] in V: continue
        z = np.load(c['file']); b, o = z[f'f{c["k"]}'], z[f'fo{c["k"]}']                 # two frames are enough
        v = vector([cv2.imdecode(b[o[i]:o[i + 1]], 0) for i in (c['n'] // 4, 3 * c['n'] // 4)], det, rec)
        V[c['id']] = np.zeros(128, np.float32) if v is None else v
        if len(V) % 300 == 0: np.savez(p, **V)
    for f in glob.glob('/home/user/data/openbench/clips/*.mp4'):
        k = 'open/' + os.path.basename(f)[:-4]
        if k in V: continue
        cap = cv2.VideoCapture(f); fr = []
        while True:
            ok, x = cap.read()
            if not ok: break
            fr.append(x)
        v = vector([fr[int(i)] for i in np.linspace(0, len(fr) - 1, 5)[1:4]], det, rec); V[k] = np.zeros(128, np.float32) if v is None else v
    np.savez(p, **V); print(len(V) - n0, 'new vectors,', sum(not v.any() for v in V.values()), 'without a face')


def people(ids, V, same=0.5):
    """Group the clips of one talk by person: a clip joins the group whose mean vector it is closest to."""
    P = []
    for i in ids:
        m = [np.sum([V[j] for j in p], 0) for p in P]; s = [float(V[i] @ x / np.linalg.norm(x)) for x in m]
        if s and max(s) > same: P[int(np.argmax(s))].append(i)
        else: P.append([i])
    return P


def leaks():
    """One mean vector per person and talk is compared, not single clips: with single clips 421 of 983 training clips "matched"
    one of the many dev clips by chance. Per person, the known repeat speakers score 0.70 and more, other pairs mostly under 0.5."""
    V = dict(np.load(f'{OT}/faces.npz')); C = [c for c in D.clips(all_clips=True) if c['id'] in V and V[c['id']].any()]; sp = {c['talk']: c['split'] for c in C}; g = {}
    for c in C: g.setdefault(c['talk'], []).append(c['id'])
    P = [(t, p) for t, ids in g.items() for p in people(ids, V)]; X = np.stack([np.sum([V[i] for i in p], 0) for _, p in P]); X /= np.linalg.norm(X, axis=1, keepdims=True)
    S = X @ X.T; talk = np.array([t for t, _ in P]); up = np.triu(talk[:, None] != talk[None], 1)
    print(len(P), 'people in', len(g), 'talks; cosine between people of different talks 50/95/99/99.9', np.percentile(S[up], [50, 95, 99, 99.9]).round(2))
    O = [k for k in V if k.startswith('open/') and V[k].any()]; o = X @ np.stack([V[k] for k in O]).T if O else np.zeros((len(X), 1))
    part = np.array([sp[t] for t in talk]); bad, n = {}, [0, 0]
    m = {'train': (part == 'dev') | (part == 'held'), 'dev': part == 'held', 'held': part == '', 'clear': part == 'clear-dev', 'clear-dev': part == ''}                 # a dev person may not be held, a training person neither
    d = np.array([S[i, m[q]].max(initial=0) for i, q in enumerate(part)])         # 0.42 for held people was tried: it cost a third of the corpus by chance
    w4 = np.array([S[i, np.isin(talk, WEBCAM)].max(initial=0) if part[i] in ('train', 'clear') else 0 for i in range(len(P))])
    for i, (t, p) in enumerate(P):
        why = f'open {O[int(o[i].argmax())]} {o[i].max():.2f}' if o[i].max() > SAME else f'dev or held {d[i]:.2f}' if d[i] > SAME else f'dev or held {w4[i]:.2f} (webcam four)' if w4[i] > STRICT else None
        if why: bad.update({c: why for c in p}); n[why[0] == 'd'] += len(p); print('  left out:', t, len(p), 'clips,', why)
    left = [i for i, (t, p) in enumerate(P) if part[i] in ('train', 'clear') and p[0] not in bad]
    for w in WEBCAM: print('  closest left to', w, S[np.ix_(talk == w, left)].max(initial=0).round(2))
    json.dump(bad, open(f'{OT}/idx/face_leaks.json', 'w'), indent=0)
    print(f'left out of {len(C)} clips: {n[0]} like a benchmark speaker, {n[1]} clips like a dev or held speaker')


def clear_eval(most=200):
    """The held-out clear set, once and for all: at most 3 clips a film and 6 a person (people grouped across films by face)
    -> $OT/idx/clear_eval.json {clip: person}; every interval is over persons."""
    f = f'{OT}/idx/clear_eval.json'; V = dict(np.load(f'{OT}/faces.npz')); C = [c for c in D.clips('clear-dev') if c['id'] in V and V[c['id']].any()]; g = {}
    if os.path.exists(f): raise SystemExit('already chosen')
    for c in C: g.setdefault(c['talk'], []).append(c['id'])
    P = [p for ids in g.values() for p in people(ids, V)]; X = np.stack([np.sum([V[i] for i in p], 0) for p in P]); X /= np.linalg.norm(X, axis=1, keepdims=True)
    who = list(range(len(P)))
    for i in range(len(P)):                                                      # joined when alike: errs towards fewer persons
        for j in range(i):
            if X[i] @ X[j] > SAME: a, b = who[i], who[j]; who = [b if w == a else w for w in who]
    rng = np.random.default_rng(0); out, film, person = {}, {}, {}
    for n in rng.permutation(len(C)):
        i = C[n]['id']; w = f'p{who[next(k for k, p in enumerate(P) if i in p)]}'; t = C[n]['talk']
        if len(out) < most and film.get(t, 0) < 3 and person.get(w, 0) < 6: out[i] = w; film[t] = film.get(t, 0) + 1; person[w] = person.get(w, 0) + 1
    json.dump(out, open(f, 'w')); print(len(C), 'clean held-out clear clips; chosen', len(out), 'clips,', len(film), 'films,', len(person), 'persons')


def times():
    T = D.talks(); out = open(os.path.join(ROOT, 'eval', 'r6_opentrain_clips.tsv'), 'w'); out.write('page\tvideo\tstart\tend\tsource\tlicence\tsplit\n')
    C = [c for c in D.clips() if c['split'] in ('train', 'dev')]
    for c in C:
        t = T[c['talk']]; out.write('\t'.join([t['page'], t['url'], str(c['t0']), str(c['t1']), t['source'], t['licence'], c['split']]) + '\n')
    print(len(C), 'clips')


if __name__ == '__main__':
    globals()[sys.argv[1]]()
