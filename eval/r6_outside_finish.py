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
from eval.r6_openbench_build import B, DATA, embed, jload, jdump, mouth, voice, UA
DEV = '/home/user/data/openbench/clips'; MOUTH = 74; EACH = 5
SAME_FACE, SAME_VOICE, KNOWN = 0.42, 0.45, 0.42


def sound(p): return np.frombuffer(subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', p, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True).stdout, np.int16).astype(np.float32)


def track(p, every=1):
    """landmarks per picture (30 a second at most), the pictures, times"""
    import cv2
    from hush.landmarks import FaceLandmarks68
    v = cv2.VideoCapture(p); fps = v.get(cv2.CAP_PROP_FPS); k = max(1, round(fps / 30)); fl = FaceLandmarks68(video_mode=True); L, F, i = [], [], 0
    while True:
        ok, f = v.read()
        if not ok: break
        if i % k == 0: L.append(fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), 1000 * i / fps)[0]); F.append(f if len(F) % every == 0 else None)
        i += 1
    fl.close(); return L, F, fps / k


def opening(L, fps):
    a = np.array([np.linalg.norm(l[61:64].mean(0) - l[65:68].mean(0)) / mouth(l) if l is not None else np.nan for l in L]); t = np.arange(len(a)) / fps
    ok = np.isfinite(a); return np.interp(np.arange(0, len(a) / fps, .04), t[ok], a[ok])


def mel(s):
    n = 640; w = np.hanning(1024); P = np.pad(s, (192, 1024)); X = np.abs(np.fft.rfft(np.stack([P[i * n:i * n + 1024] * w for i in range(len(s) // n)]), axis=1)) ** 2
    f = np.linspace(0, 8000, 513); h = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + 8000 / 700), 34) / 2595) - 1)
    F = np.stack([np.clip(np.minimum((f - h[i]) / (h[i + 1] - h[i]), (h[i + 2] - f) / (h[i + 2] - h[i + 1])), 0, None) for i in range(32)])
    M = np.log(X @ F.T + 1e3); M = np.pad(M - M.mean(0), ((5, 5), (0, 0)), 'edge'); return np.concatenate([M[i:len(M) - 10 + i] for i in range(11)], 1)


LAGS = np.arange(-12, 13)   # in 40 ms; above 0: the lips come after the sound


def shifted(X, y, k): n = min(len(X), len(y)); return (X[:n - k], y[k:n]) if k >= 0 else (X[-k:n], y[:n + k])


def norm(a): return (a - a.mean()) / (a.std() + 1e-6)


def fit(T):
    """Ridge regression from the sound's spectrum (0.4 s around) to how far the mouth is open. T: [(X, y, lag)]"""
    A, b = 0, 0
    for X, y, k in T: x, v = shifted(X, y, k); A = A + x.T @ x; b = b + x.T @ v
    return np.linalg.solve(A + 3e3 * np.eye(len(b)), b)


def curve(e, y): return np.array([np.corrcoef(*shifted(e, y, k))[0, 1] if min(len(e), len(y)) > 30 else 0 for k in LAGS])


def follows(Y, E, bank, rng, n=400):
    """Does this mouth follow this sound? Y: mouth openings of one person (list of stretches), E: openings predicted from the sound of the
    same stretches, bank: predictions from other people's sound. Best lag of the mean curve against the same for swapped sound.
    Returns correlation, lag in ms, share of swapped sounds that do as well (small = this is the person talking)."""
    
    if not Y: return 0.0, 0, 1.0
    w = np.array([len(y) for y in Y], float); w /= w.sum(); c = sum(a * curve(e, y) for a, e, y in zip(w, E, Y)); N = []
    for _ in range(n):
        d = 0
        for a, y in zip(w, Y):
            e = bank[rng.integers(len(bank))]
            while len(e) < len(y) + 1: e = np.concatenate([e, bank[rng.integers(len(bank))]])
            i = rng.integers(len(e) - len(y)); d = d + a * curve(e[i:i + len(y)], y)
        N.append(np.max(d))
    return float(c.max()), int(LAGS[c.argmax()] * 40), float((np.array(N) >= c.max()).mean())


def measure(p):
    from hush.quality import face_jump
    L, F, fps = track(p); s = sound(p); ok = [i for i in np.linspace(0, len(F) - 1, 8).astype(int) if L[i] is not None]
    E = np.stack([embed(F[i], L[i]) for i in ok]); return dict(jump=face_jump(L), voice=voice(s), emb=(E.mean(0) / np.linalg.norm(E.mean(0))).tolist(), aperture=opening(L, fps).round(4).tolist())


def one_dev(c):
    L, F, fps = track(f'{DEV}/{c["id"]}.mp4')
    return (c['speaker'], c['kind'], opening(L, fps), sound(f'{DEV}/{c["id"]}.mp4')) if sum(l is not None for l in L) > 20 else None


def calibrate():
    """Benchmark dev clips (known speakers), the predictor always from other speakers. Writes the predictor from all of them."""
    import pickle
    from multiprocessing import get_context
    D = [json.loads(l) for l in open(f'{LISTS}/dev.jsonl')]; D = [c for c in D if os.path.exists(f'{DEV}/{c["id"]}.mp4')]; q = f'{B}/dev_sync.pkl'
    if not os.path.exists(q):
        with get_context('spawn').Pool(3) as p: pickle.dump([r for r in p.imap(one_dev, D) if r], open(q, 'wb'))
    R = [(s, k, mel(w), norm(a)) for s, k, a, w in pickle.load(open(q, 'rb'))]; S = sorted({r[0] for r in R}); fold = {s: i % 6 for i, s in enumerate(S)}; lag = dict.fromkeys(S, 0)
    for _ in range(3):
        W = [fit([(X, y, lag[s]) for s, _, X, y in R if fold[s] != f]) for f in range(6)]; P = [X @ W[fold[s]] for s, _, X, y in R]
        for s in S: lag[s] = int(LAGS[np.mean([curve(P[i], R[i][3]) for i in range(len(R)) if R[i][0] == s], 0).argmax()])
    full = fit([(X, y, lag[s]) for s, _, X, y in R]); P = [e[15:-15] for e in P]; R = [(s, k, X, y[15:-15]) for s, k, X, y in R]   # sentences begin and end in silence: there any two clips fit
    rng = np.random.default_rng(0)
    for m in (1, 3, 6, 12):
        own, oth = [], []
        for s in S:
            I = [i for i in range(len(R)) if R[i][0] == s and R[i][1] == 'webcam']
            if len(I) < m: continue
            I = rng.permutation(I)[:m]; bank = [P[i] for i in range(len(R)) if R[i][0] != s and R[i][1] == 'webcam']; own.append(follows([R[i][3] for i in I], [P[i] for i in I], bank, rng, 200))
            J = [bank[j] for j in rng.integers(len(bank), size=m)]; oth.append(follows([R[i][3] for i in I], J, bank, rng, 200))
        sec = m * np.mean([len(r[3]) for r in R]) / 25
        print(f'{m:2d} clips (about {sec:.0f} s), {len(own)} people: true sound under 5% chance {np.mean([x[2] < .05 for x in own]):.0%}, under 2% {np.mean([x[2] < .02 for x in own]):.0%}; swapped sound under 5% {np.mean([x[2] < .05 for x in oth]):.0%}; median correlation {np.median([x[0] for x in own]):.2f} / {np.median([x[0] for x in oth]):.2f}; lags of those under 2% {sorted(x[1] for x in own if x[2] < .02)}')
    np.save(f'{B}/predictor.npy', full)


def stretch(job):
    """Read up to 12 s before and after a clip again, picture and sound (where the scan saw a steady face), keep only mouth openings and sound."""
    src, t0, t1 = job; out = f'{B}/stretch/{src["key"]}-{round(t0 * 100):06d}.npz'
    if os.path.exists(out): return 'have'
    os.makedirs(f'{B}/stretch', exist_ok=True); tmp = out[:-4] + '.mp4'
    r = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-user_agent', UA, '-ss', f'{t0}', '-t', f'{t1 - t0}', '-i', src['media'], '-map', '0:v:0', '-map', '0:a:0', '-vf', "scale=-2:'min(720,ih)'", '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-c:a', 'aac', '-ar', '16000', '-ac', '1', '-y', tmp], capture_output=True, text=True)
    if r.returncode: return 'FAILED ' + r.stderr[-150:]
    L, F, fps = track(tmp, 25); ok = sum(l is not None for l in L) > 20
    if ok: np.savez(out, t=[t0, t1], ap=opening(L, fps), snd=sound(tmp).astype(np.int16), emb=np.mean([embed(F[i], L[i]) for i in range(0, len(F), 25) if L[i] is not None], 0))
    os.remove(tmp); return 'ok' if ok else 'no face'


def stretches():
    from multiprocessing import get_context
    K = jload(f'{B}/checks.json'); src = {s['key']: s for s in jload(f'{B}/sources.json')}; J = []; by = collections.defaultdict(list)
    for k in K: c = jload(f'{B}/clip/{k}.json'); by[c['rec']].append(c)
    for r, cs in by.items():
        runs = [x for f in glob.glob(f'{B}/scan/{r}.[0-9]*.json') for x in jload(f)['runs']]; S = []
        for c in sorted(cs, key=lambda c: c['start']):
            a = next((x for x in runs if x[0] - 1 <= c['start'] and c['end'] <= x[1] + 1), [c['start'], c['end']]); u, v = max(a[0], c['start'] - 12), min(a[1], c['end'] + 12)
            if S and u < S[-1][1] + 1 and S[-1][1] >= a[0]: S[-1][1] = max(v, S[-1][1])
            else: S.append([u, v])
        J += [(src[r], round(u, 2), round(v, 2)) for u, v in S]
    print(len(J), 'stretches,', round(sum(v - u for _, u, v in J) / 60), 'minutes', flush=True)
    with get_context('spawn').Pool(2, maxtasksperchild=6) as p: print(collections.Counter(x[:60] for x in p.imap(stretch, J)))


def check():
    from multiprocessing import get_context
    K = jload(f'{B}/checks.json', {}); C = [c for c in map(jload, sorted(glob.glob(f'{B}/clip/*.json'))) if not c.get('drop') and c['mouth_px'] >= MOUTH and c['id'] not in K]
    with get_context('spawn').Pool(2, maxtasksperchild=40) as p:
        for n, (c, r) in enumerate(zip(C, p.imap(measure, [f'{DATA}/clips/{c["id"]}.mp4' for c in C]))):
            K[c['id']] = r
            if n % 20 == 0: jdump(f'{B}/checks.json', K)
    jdump(f'{B}/checks.json', K); print(len(K), 'clips measured')


def unit(x): m = np.mean(x, 0); return m / np.linalg.norm(m)


def group():
    """Clips that pass the checks, grouped by person. Returns {person: [clip]}, why others were left out, and one line per person."""
    from hush.quality import MAX_JUMP
    from scipy.cluster.hierarchy import linkage, fcluster
    K = jload(f'{B}/checks.json'); drop = collections.Counter(); C = []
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
    Z = [dict(np.load(f), rec=os.path.basename(f).rsplit('-', 1)[0]) for f in sorted(glob.glob(f'{B}/stretch/*.npz'))]; W = np.load(f'{B}/predictor.npy')
    for z in Z: z['e'] = mel(z['snd'].astype(np.float32)) @ W; z['y'] = norm(z['ap'])
    of = lambda cs: [z for z in Z if any(c['rec'] == z['rec'] and z['t'][0] - 1 <= c['start'] and c['end'] <= z['t'][1] + 1 for c in cs)]

    def heard(cs, k):   # the stretches of this person, against sound from recordings this person is not in
        z = of(cs); recs = {c['rec'] for c in cs}; return follows([a['y'] for a in z], [a['e'] for a in z], [a['e'] for a in Z if a['rec'] not in recs], np.random.default_rng(k), 1000)
    for k in list(by):
        near = max((float(A[k][1] @ e), s) for s, e in E.items())
        # somebody else's face with the same voice: at least one of the two is a listener
        twin = max(((float(A[k][0] @ A[j][0]), j) for j in A if j != k and A[k][1] @ A[j][1] < .3), default=(0, None))
        r, lag, chance = heard(by[k], k); note[k] = dict(r=round(r, 2), lag=lag, chance=round(chance, 3), seconds=round(sum(len(x['ap']) for x in of(by[k])) / 25), dev=round(near[0], 2), same_voice=round(twin[0], 2), twin=twin[1], clips=len(by[k]), recs=sorted({c['rec'] for c in by[k]}))
        why = 'known from the benchmark' if near[0] >= KNOWN else 'not shown that the mouth follows the sound' if chance >= .05 else 'picture and sound more than 0.3 s apart' if abs(lag) > 300 else None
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
    G = {str(k): [c['id'] for c in v] for k, v in by.items()}; jdump(f'{B}/groups.json', G); sheet(G, f'{B}/sheet')


def final():
    """After the look at the sheets and the texts: build/by_eye.json {clip: why it is left out}. At most EACH clips of a person, spread evenly over what is left."""
    E, G, out = jload(f'{B}/by_eye.json'), jload(f'{B}/groups.json'), {}; print(collections.Counter(E[i] for v in G.values() for i in v if i in E))
    for k, v in G.items():
        v = sorted(i for i in v if i not in E)
        if v: out[k] = [v[i] for i in sorted(set(np.linspace(0, len(v) - 1, min(EACH, len(v))).round().astype(int)))]
    jdump(f'{B}/private_set.json', out); sheet(out, f'{B}/final'); print(len(out), 'people', sum(map(len, out.values())), 'clips', collections.Counter(len(v) for v in out.values()))
    for v in out.values():
        for i in v: print(i, '|', jload(f'{B}/clip/{i}.json')['text'])


LICENCE = {'State of the Map 2021': ('OpenStreetMap Foundation', 'CC BY 3.0 or later', 'https://2021.stateofthemap.org/calls/general'),
           'DebConf20': ('Debian', 'MIT (Expat)', 'https://debconf20.debconf.org/cfp/ and https://meetings-archive.debian.net/pub/debian-meetings/LICENSE'),
           'DebConf21': ('Debian', 'MIT (Expat)', 'https://debconf21.debconf.org/cfp/ and https://meetings-archive.debian.net/pub/debian-meetings/LICENSE')}
# speakers who are not in the schedule entry of the talk but introduce themselves in it, hashed like everybody else
ALSO = ['aa4a4d120875', '7be36348ef79', '7bbc0ea35ab8']


def publish():
    """The public list: talk, times, licence. No names, no pictures, no spoken sentences (they stay in build/texts.json on this machine; the
    list has a hash to check them, and `text` and `third` of eval/r6_openbench_build.py make them again). And the talks whose published speakers are not in the set."""
    from eval.r6_outside_sources import words
    from eval.openbench import code
    P = jload(f'{B}/private_set.json'); T = {t['key']: t for t in jload(f'{B}/private_talks.json')}; K = jload(f'{B}/checks.json'); G = jload(f'{B}/groups.json'); R = []
    first = sorted(P, key=lambda k: min(P[k]))
    for n, k in enumerate(first, 1):
        for i in P[k]:
            c = jload(f'{B}/clip/{i}.json'); t = T[c['rec']]; o, l, a = LICENCE[t['source']]
            R.append(dict(id=i, speaker=f'out{n:02d}', organiser=o, event=t['source'], date=t['date'], talk=c['rec'], media=t['media'], page=t['page'], start=c['start'], end=c['end'], words=len(normalize(c['text']).split()), text_hash=code(normalize(c['text'])),
                          licence=l, licence_stated_at=a, mouth_px=c['mouth_px'], fps=c['fps'], live_fps=c['live_fps'], yaw=c['yaw']))
    jdump(f'{B}/texts.json', {i: normalize(jload(f'{B}/clip/{i}.json')['text']) for k in P for i in P[k]}); R.sort(key=lambda c: c['id']); open('eval/outside.jsonl', 'w').write(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in R))
    seen = {i.rsplit('-', 1)[0] for k in P for i in G[k]}; who = {words(n) for r in seen for n in T[r]['names']}; big = {s['key'] for s in jload(f'{B}/sources.json')}
    free = [t for t in T.values() if t['key'] not in seen and not any(words(n) in who or code(words(n)) in ALSO for n in t['names'])]
    with open('eval/outside_unused.txt', 'w') as f:
        f.write('# Talks of the same three events that the outside test set does not use and whose published speakers are not in it (nor in FOSDEM 2021/2022).\n# "large": a face of 200 px or more was seen. Moderators and people asking questions are not published and can still be in the set: compare faces before training.\n')
        f.write(''.join(f"{t['key']} {'large' if t['key'] in big else 'small'} {t['media']}\n" for t in sorted(free, key=lambda t: t['key'])))
    for o in sorted({c['organiser'] for c in R}): r = [c for c in R if c['organiser'] == o]; print(o, len({c['speaker'] for c in r}), 'speakers', len({c['talk'] for c in r}), 'talks', len(r), 'clips', sum(c['words'] for c in r), 'words', round(sum(c['end'] - c['start'] for c in r) / 60, 1), 'min')
    print(len({c['speaker'] for c in R}), 'speakers', len(R), 'clips; unused talks', len(free), 'with a large face', sum(t['key'] in big for t in free))


def sheet(groups, out, per=6, rows=6):
    """One row per person: whole picture of up to `per` clips, and under it the mouth crop at five moments. For the eye only, never published."""
    import cv2
    P = []
    for k, ids in sorted(groups.items(), key=lambda x: x[1][0]):
        row = np.full((330, 300 * per, 3), 255, np.uint8)
        for j, i in enumerate([ids[n] for n in sorted(set(np.linspace(0, len(ids) - 1, per).astype(int)))]):
            v = cv2.VideoCapture(f'{DATA}/clips/{i}.mp4'); v.set(1, int(v.get(7)) // 2); f = v.read()[1]; h = min(200, int(296 * f.shape[0] / f.shape[1])); w = int(h * f.shape[1] / f.shape[0])
            row[30:30 + h, j * 300:j * 300 + w] = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA); cv2.putText(row, i, (j * 300, 20), 0, .5, (0, 0, 0), 1)
            x = np.load(f'{DATA}/clips/{i}.npy')
            for n, t in enumerate(np.linspace(0, len(x) - 1, 5).astype(int)): row[240:298, j * 300 + 59 * n:j * 300 + 59 * n + 58] = cv2.resize(x[t] if x[t].ndim == 3 else cv2.cvtColor(x[t], cv2.COLOR_GRAY2BGR), (58, 58))
        cv2.putText(row, 'person ' + k, (4, 320), 0, .6, (0, 0, 200), 2); P.append(row)
    for n in range(0, len(P), rows): cv2.imwrite(f'{out}_{n // rows}.png', np.concatenate(P[n:n + rows]))


if __name__ == '__main__': dict(calibrate=calibrate, check=check, stretches=stretches, dev_faces=dev_faces, choose=choose, final=final, publish=publish)[sys.argv[1]]()
