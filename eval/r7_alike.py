"""Do P and B look alike? Plan: docs/research/r7_alike.md. Lombard Grid (CC BY 4.0, Zenodo 3736465): front.zip and json.zip in $LOMBARD.

  python eval/r7_alike.py crops [--jobs 4]     # the app's own mouth crops of the sentences with the letters of the plan
  python eval/r7_alike.py score hush|flare [--jobs 4]
  python eval/r7_alike.py table
  python eval/r7_alike.py swap [--jobs 4]      # second question, timing or shape (align.zip too): the letter gets the timing of another recording
  python eval/r7_alike.py swaptable
  python eval/r7_alike.py piece [--jobs 4]     # third question, at which moment: short pieces of film from another recording
  python eval/r7_alike.py keep [--jobs 4]      # the reverse: all pieces from the partner letter except one
  python eval/r7_alike.py piecetable"""
import hashlib, json, os, sys, tempfile, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

SRC, OUT = os.environ.get('LOMBARD', '/home/user/data/lombardgrid'), os.environ.get('ALIKE', '/home/user/data/r7alike')
W = [dict(b='BIN', l='LAY', p='PLACE', s='SET'), dict(b='BLUE', g='GREEN', r='RED', w='WHITE'), dict(a='AT', b='BY', i='IN', w='WITH'), {c: c.upper() for c in 'abcdefghijklmnopqrstuvxyz'},
     dict(zip('z123456789', 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split())), dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON')]
PAIRS = ['bp', 'dt', 'bd', 'mn', 'qu', 'sx']; LETTERS = set(''.join(PAIRS))


def text(code, letter=None): return ' '.join(w[c] for w, c in zip(W, code[:3] + (letter or code[3]) + code[4:]))


def recordings():
    """[(id, person, voice, code)]: correct recordings with one of the letters."""
    v = {os.path.basename(n)[:-4] for n in zipfile.ZipFile(SRC + '/front.zip').namelist() if n.endswith('.mov')}; js = zipfile.ZipFile(SRC + '/json.zip'); out = set()
    for n in js.namelist():
        if n.endswith('.json') and 'MACOSX' not in n:
            s = os.path.basename(n)[:-5]; out |= {(f"{s}_{r['COND']}_{r['UTTERANCE']}", s, r['COND'], r['UTTERANCE']) for r in json.loads(js.read(n)) if r['STATUS'] == 'CORRECT' and r['UTTERANCE'][3] in LETTERS}
    return sorted(r for r in out if r[0] in v)


def fork(jobs, work):
    pids = []
    for j in range(jobs):
        p = os.fork()
        if p: pids.append(p); continue
        code = 1
        try: work(j); code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    if [p for p in pids if os.waitpid(p, 0)[1]]: sys.exit('a process failed')
    print('done', flush=True)


def crops(jobs):
    os.makedirs(OUT + '/crops', exist_ok=True); todo = [r[0] for r in recordings() if not os.path.exists(f'{OUT}/crops/{r[0]}.npy')]
    def work(j):
        from eval.e2e_cremad import HushPipeline, read_video
        z = zipfile.ZipFile(SRC + '/front.zip'); where = {os.path.basename(n)[:-4]: n for n in z.namelist()}; pipe = HushPipeline()
        for i in todo[j::jobs]:
            with tempfile.NamedTemporaryFile(suffix='.mov') as t: t.write(z.read(where[i])); t.flush(); fr, fps = read_video(t.name)
            if not len(fr): print('unreadable video', i, flush=True); continue
            c = pipe.crops(fr, fps)
            if c is None: print('no face', i, flush=True)
            else: np.save(f'{OUT}/crops/.{i}.{j}.npy', c); os.replace(f'{OUT}/crops/.{i}.{j}.npy', f'{OUT}/crops/{i}.npy')
    fork(jobs, work)


def foreign(R):
    """recording -> up to 4 others of the same person and voice, chosen by hash, whose letter has nothing to do with this one (B, P, D and T count as one family)."""
    h = lambda *x: hashlib.sha256('|'.join(x).encode()).hexdigest(); fam = lambda c: next(f for f in ('bpdt', 'mn', 'qu', 'sx') if c[3] in f)
    return {i: sorted((r[0] for r in R if r[1] == s and r[2] == v and fam(r[3]) != fam(c)), key=lambda o: h(i, o))[:4] for i, s, v, c in R}


def score(name, jobs):
    import torch
    R = [r for r in recordings() if os.path.exists(f'{OUT}/crops/{r[0]}.npy')]; C = {r[0]: r[3] for r in R}; asked = {r[0]: [r[0]] for r in R}      # video -> sentences to score with it
    for i, o in foreign(R).items():
        for v in o: asked[v].append(i)
    p = f'{OUT}/{name}.jsonl'; done = {json.loads(l)['video'] for l in open(p)} if os.path.exists(p) else set(); todo = [r[0] for r in R if r[0] not in done]; torch.set_num_threads(1)
    if name == 'flare':
        from hush.flare import Flare
        m = Flare.load(os.environ['FLARE']).eval(); enc = lambda x: m.encode(m.normalize(x), None); systems = dict(flare=lambda e, t: [float(v) for v in m.score(e, [s.lower() for s in t])[0]])
    else:
        from hush.ensemble import SECOND_MODEL
        from hush.flare_vote import HushScores
        from hush.recognizer import Recognizer
        r = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=False); h = HushScores(r); enc = r.encode
    def work(j):
        with open(p, 'a') as f, torch.no_grad():
            for v in todo[j::jobs]:
                e = enc(np.load(f'{OUT}/crops/{v}.npy')); T = [(i, x, text(C[i], x)) for i in asked[v] for x in sorted({x for q in PAIRS if C[i][3] in q for x in q})]; t = [q[2] for q in T]
                got = dict(flare=systems['flare'](e, t)) if name == 'flare' else (lambda q: {k: [float(z['scores'][k]) for z in q] for k in ('decoder', 'decoder2')})(h(e, t)); out = {}
                for n, (i, x, _) in enumerate(T):
                    for k in got: out.setdefault(i, {}).setdefault(k, {})[x] = got[k][n]
                f.write(json.dumps(dict(video=v, scores=out)) + '\n'); f.flush()
    fork(jobs, work)


def load(name):
    """{sentence: (person, voice, letter, own scores, [scores with the foreign videos])}"""
    R = [r for r in recordings() if os.path.exists(f'{OUT}/crops/{r[0]}.npy')]; Q = {(v['video'], i): x for v in map(json.loads, open(f'{OUT}/{name}.jsonl')) for i, x in v['scores'].items()}; F = foreign(R)
    return {i: (s, v, c[3], Q[i, i], [Q[o, i] for o in F[i]]) for i, s, v, c in R if (i, i) in Q and all((o, i) in Q for o in F[i])}


def right(D, pair, k, what, voice=None):
    """{person: share of pairs (one recording of each letter) ordered right}. what: main = own video minus the mean of the foreign ones; null = first foreign one minus the mean of the others;
    own = own video alone; foreign = mean of the foreign ones alone."""
    a, b = pair; g = lambda q: q[k][b] - q[k][a]; out = {}
    def s(d):
        f = [g(q) for q in d[4]]
        return g(d[3]) - np.mean(f) if what == 'main' else f[0] - np.mean(f[1:]) if what == 'null' else g(d[3]) if what == 'own' else np.mean(f)
    for w in sorted({d[0] for d in D.values()}):
        q = [[s(d) for d in D.values() if d[0] == w and d[2] == x and len(d[4]) > 1 and voice in (None, d[1])] for x in (a, b)]
        if q[0] and q[1]: out[w] = float(np.mean([(y > x) + .5 * (y == x) for x in q[0] for y in q[1]]))
    return out


def line(r, level):
    v = np.array(list(r.values())); g = np.random.default_rng(0); lo, hi = np.quantile(v[g.integers(len(v), size=(10000, len(v)))].mean(1), [(1 - level) / 2, (1 + level) / 2])
    return f'{100 * v.mean():5.1f}% ({100 * lo:.1f} to {100 * hi:.1f})'


def both(D, k, what, voice=None):
    a, b = (right(D, p, k, what, voice) for p in ('bp', 'dt')); return {w: (a[w] + b[w]) / 2 for w in a if w in b}


def table():
    for f, ks in (('flare', dict(flare='FLARE Large <- counts')), ('hush', dict(decoder='Hush main', decoder2='Hush second'))):
        if not os.path.exists(f'{OUT}/{f}.jsonl'): continue
        D = load(f)
        for k, name in ks.items():
            print(f'\n{name}: {len(D)} recordings, {len({d[0] for d in D.values()})} people. Columns: main | nothing to see (must hold 50%) | own video alone | foreign videos alone | main, plain voice | main, loud voice')
            for t, get, lv in [('VOICING (B/P and D/T)', lambda w, v=None: both(D, k, w, v), .95)] + [(p.upper()[0] + '/' + p.upper()[1], lambda w, v=None, p=p: right(D, p, k, w, v), .975 if p in ('bp', 'dt') else .95) for p in PAIRS]:
                print(f'  {t:22s}' + ' | '.join([line(get(w), lv) for w in ('main', 'null', 'own', 'foreign')] + [line(get('main', v), lv) for v in 'pl']))


def times():
    """{recording of B, P, D or T: [start of the pause, of the consonant, of the vowel, end of the vowel] in seconds of the picture}; a person's delay is measured on the other words"""
    A = {}; z = zipfile.ZipFile(SRC + '/align.zip')
    for n in z.namelist():
        if n.endswith('.json') and 'MACOSX' not in n: A.update(json.loads(z.read(n)))
    R = [r for r in recordings() if os.path.exists(f'{OUT}/crops/{r[0]}.npy') and r[0] in A]; late, out = {}, {}
    for i, s, v, c in R:
        q = A[i]; d = np.load(f'{OUT}/crops/{i}.npy')[:, 36:60, 30:66].astype(np.float32).std((1, 2))
        for a, b in zip(q, q[1:]):
            if a['phone'] in ('b_B', 'p_B') and not b['phone'].startswith('iy'):
                t = (a['offset'] + a['duration'] / 2) * 25; f = np.arange(int(t) - 4, int(t) + 9)
                if f[0] >= 0 and f[-1] < len(d): late.setdefault(s, []).append((f[np.argmin(d[f])] + .5 - t) / 25)
    for i, s, v, c in R:
        q = A[i]; k = [j for j in range(1, len(q) - 1) if q[j]['phone'] == c[3] + '_B' and q[j + 1]['phone'].startswith('iy')]
        if c[3] in 'bpdt' and len(k) == 1 and s in late:
            j = k[0]; a, b, p = q[j], q[j + 1], q[j - 1]; o = float(np.median(late[s]))
            out[i] = [o + x for x in ((p['offset'] if p['phone'].startswith('SIL') else a['offset']), a['offset'], b['offset'], b['offset'] + b['duration'])]
    return out


def warp(x, t, d):
    """clip x (25 frames a second) whose letter has the knots t gets the lengths d of the three pieces; the rest keeps its speed, frames are blended"""
    n = len(x); src = np.concatenate([[0], t, [n / 25]]); dst = np.concatenate([[0, t[0]], t[0] + np.cumsum(d)]); dst = np.concatenate([dst, [dst[-1] + n / 25 - t[3]]])
    dst = dst + np.arange(6) * 1e-9; m = max(1, int(round(dst[-1] * 25))); p = np.clip(np.interp((np.arange(m) + .5) / 25, dst, src) * 25 - .5, 0, n - 1); a = np.floor(p).astype(int); b = np.minimum(a + 1, n - 1); w = (p - a)[:, None, None]
    return np.clip(np.rint(x[a] * (1 - w) + x[b] * w), 0, 255).astype(x.dtype)


def donors():
    """recording -> (letter pair, same-letter donors, other-letter donors), up to 3 each, same person and voice, by hash"""
    T = times(); C = {r[0]: r for r in recordings()}; out = {}
    for i in T:
        _, s, v, c = C[i]; p = 'bp' if c[3] in 'bp' else 'dt'; o = p.replace(c[3], ''); f = lambda x: sorted((j for j in T if j != i and C[j][1] == s and C[j][2] == v and C[j][3][3] == x), key=lambda j: hashlib.sha256((i + j).encode()).hexdigest())[:3]
        if f(c[3]) and f(o): out[i] = (p, f(c[3]), f(o))
    return T, out


def swap(jobs):
    import torch
    from hush.flare import Flare
    T, N = donors(); C = {r[0]: r[3] for r in recordings()}; p = f'{OUT}/swap.jsonl'; done = {json.loads(l)['id'] for l in open(p)} if os.path.exists(p) else set(); todo = [i for i in N if i not in done]; torch.set_num_threads(1); m = Flare.load(os.environ['FLARE']).eval()
    def work(j):
        with open(p, 'a') as f, torch.no_grad():
            for i in todo[j::jobs]:
                x = np.load(f'{OUT}/crops/{i}.npy'); q, same, other = N[i]; g = lambda y: dict(zip(q, map(float, m.score(m.encode(m.normalize(y), None), [text(C[i], l).lower() for l in q])[0])))
                f.write(json.dumps(dict(id=i, own=g(warp(x, T[i], np.diff(T[i]))), same=[g(warp(x, T[i], np.diff(T[k]))) for k in same], other=[g(warp(x, T[i], np.diff(T[k]))) for k in other])) + '\n'); f.flush()
    fork(jobs, work)


def swaptable():
    T, N = donors(); D = load('flare'); W = {v['id']: v for v in map(json.loads, open(f'{OUT}/swap.jsonl'))}; W = {i: w for i, w in W.items() if i in D}; print(len(W), 'recordings')
    ln = {i: len(np.load(f'{OUT}/crops/{i}.npy', mmap_mode='r')) for i in W}
    def rate(f, voice=None):
        r = []
        for p in ('bp', 'dt'):
            o = {}
            for s in {D[i][0] for i in W}:
                q = [[f(i, p) for i in W if D[i][0] == s and D[i][2] == x and voice in (None, D[i][1])] for x in p]
                if q[0] and q[1]: o[s] = float(np.mean([(b > a) + .5 * (b == a) for a in q[0] for b in q[1]]))
            r.append(o)
        return r + [{s: (r[0][s] + r[1][s]) / 2 for s in r[0] if s in r[1]}]
    g = lambda q, p: q[p[1]] - q[p[0]]; far = lambda i, p: np.mean([g(q['flare'], p) for q in D[i][4]])
    S = dict(untouched=lambda i, p: g(D[i][3]['flare'], p) - far(i, p), rebuilt=lambda i, p: g(W[i]['own'], p) - far(i, p), same=lambda i, p: np.mean([g(q, p) for q in W[i]['same']]) - far(i, p))
    V = {k: rate(f) for k, f in S.items()}
    two = [rate(lambda i, p, n=n: g(W[i]['other'][n], p) - far(i, p)) for n in (0, -1)]; V['other'] = [{s: (a[s] + b[s]) / 2 for s in a} for a, b in zip(*two)]      # one donor at a time, as in 'same': equal noise
    for k, (a, b, c) in V.items(): print(f'{k:10s} voicing {line(c, .95)}   B/P {line(a, .975)}   D/T {line(b, .975)}')
    d = {s: V['same'][2][s] - V['other'][2][s] for s in V['same'][2]}; print('same minus other', line(d, .95))
    for k, f in dict(pause=lambda i, p: T[i][1] - T[i][0], consonant=lambda i, p: T[i][2] - T[i][1], vowel=lambda i, p: T[i][3] - T[i][2], letter=lambda i, p: T[i][3] - T[i][1], clip=lambda i, p: ln[i]).items():
        a, b, c = rate(f); print(f'by length alone, {k:10s} voicing {line(c, .95)}   B/P {line(a, .975)}   D/T {line(b, .975)}')


PIECES = dict(before=(-6, -2), closure=(-1, 0), release=(1, 3), vowel=(4, 9), all=(-6, 9))      # frames from the closure, both ends included


def graft(x, i, y, k, T, piece):
    """clip x of recording i with a piece of clip y of recording k, both placed by the middle of the consonant; None if it does not fit"""
    a, b = (int((T[n][1] + T[n][2]) / 2 * 25) for n in (i, k)); lo, hi = PIECES[piece]; f = [n for n in range(lo, hi + 1) if 0 <= a + n < len(x) and 0 <= b + n < len(y)]
    if len(f) < hi - lo + 1: return None
    out = x.copy(); out[a + lo:a + hi + 1] = y[b + lo:b + hi + 1]; return out


def piece(jobs, keep=False):
    import torch
    from hush.flare import Flare
    T, N = donors(); C = {r[0]: r[3] for r in recordings()}; p = f'{OUT}/{"keep" if keep else "piece"}.jsonl'; done = {json.loads(l)['id'] for l in open(p)} if os.path.exists(p) else set(); todo = [i for i in N if i not in done]; torch.set_num_threads(1); m = Flare.load(os.environ['FLARE']).eval()
    def work(j):
        with open(p, 'a') as f, torch.no_grad():
            for i in todo[j::jobs]:
                x = np.load(f'{OUT}/crops/{i}.npy'); q, same, other = N[i]; row = dict(id=i)
                for n in PIECES if keep else ():
                    y = graft(x, i, np.load(f'{OUT}/crops/{other[0]}.npy'), other[0], T, 'all')
                    if n != 'all' and y is not None: y = graft(y, i, x, i, T, n); row[n] = [dict(zip(q, map(float, m.score(m.encode(m.normalize(y), None), [text(C[i], l).lower() for l in q])[0])))]
                for n in () if keep else PIECES:
                    g = [graft(x, i, np.load(f'{OUT}/crops/{k}.npy'), k, T, n) for k in (same[0], other[0])]
                    if all(y is not None for y in g): row[n] = [dict(zip(q, map(float, m.score(m.encode(m.normalize(y), None), [text(C[i], l).lower() for l in q])[0]))) for y in g]
                f.write(json.dumps(row) + '\n'); f.flush()
    fork(jobs, work)


def piecetable():
    D = load('flare'); W = {v['id']: v for v in map(json.loads, open(f'{OUT}/piece.jsonl')) if v['id'] in D and all(n in v for n in PIECES)}; print(len(W), 'recordings with all pieces')
    K = {v['id']: v for v in map(json.loads, open(f'{OUT}/keep.jsonl'))} if os.path.exists(f'{OUT}/keep.jsonl') else {}
    def rate(n, which, W=W):
        r = []
        for p in ('bp', 'dt'):
            g = lambda q: q[p[1]] - q[p[0]]; o = {}
            for s in {D[i][0] for i in W}:
                q = [[g(W[i][n][which]) - np.mean([g(z['flare']) for z in D[i][4]]) for i in W if D[i][0] == s and D[i][2] == x] for x in p]
                if q[0] and q[1]: o[s] = float(np.mean([(b > a) + .5 * (b == a) for a in q[0] for b in q[1]]))
            r.append(o)
        return r + [{s: (r[0][s] + r[1][s]) / 2 for s in r[0] if s in r[1]}]
    for n in PIECES:
        a, b = rate(n, 0), rate(n, 1); d = [{s: u[s] - v[s] for s in u} for u, v in zip(a, b)]; l = .95 if n == 'all' else .9875
        print(f'{n:8s} same letter {line(a[2], .95)}   partner {line(b[2], .95)}   difference {line(d[2], l)}   B/P {line(d[0], l)}   D/T {line(d[1], l)}')
    if K:
        K = {i: v for i, v in K.items() if i in W and all(n in v for n in PIECES if n != 'all')}; b = rate('all', 1, {i: W[i] for i in K}); print(f'the reverse, {len(K)} recordings: all pieces from the partner letter except one; difference to all from the partner')
        for n in PIECES:
            if n != 'all': a = rate(n, 0, K); d = [{s: u[s] - v[s] for s in u} for u, v in zip(a, b)]; print(f'only {n:8s} own {line(a[2], .95)}   difference {line(d[2], .9875)}   B/P {line(d[0], .9875)}   D/T {line(d[1], .9875)}')



HALVES = dict(upto=(-6, 0), after=(1, 9))


def half(jobs):
    """One half of the moment from the partner letter, the other the clip's own: the same cut in the middle for both."""
    import torch
    from hush.flare import Flare
    PIECES.update(HALVES); T, N = donors(); C = {r[0]: r[3] for r in recordings()}; p = f'{OUT}/half.jsonl'; done = {json.loads(l)['id'] for l in open(p)} if os.path.exists(p) else set(); todo = [i for i in N if i not in done]; torch.set_num_threads(1); m = Flare.load(os.environ['FLARE']).eval()
    def work(j):
        with open(p, 'a') as f, torch.no_grad():
            for i in todo[j::jobs]:
                x = np.load(f'{OUT}/crops/{i}.npy'); q, same, other = N[i]; row = dict(id=i)
                for n in HALVES:
                    g = [graft(x, i, np.load(f'{OUT}/crops/{k}.npy'), k, T, n) for k in (same[0], other[0])]
                    if all(y is not None for y in g): row[n] = [dict(zip(q, map(float, m.score(m.encode(m.normalize(y), None), [text(C[i], l).lower() for l in q])[0]))) for y in g]
                f.write(json.dumps(row) + '\n'); f.flush()
    fork(jobs, work)


def halftable():
    D = load('flare'); W = {v['id']: v for v in map(json.loads, open(f'{OUT}/half.jsonl')) if v['id'] in D and all(n in v for n in HALVES)}; print(len(W), 'recordings with both halves')
    for n in HALVES:
        for k, who in enumerate(('same letter', 'partner')):
            r = []
            for p in ('bp', 'dt'):
                g = lambda q: q[p[1]] - q[p[0]]; o = {}
                for s in {D[i][0] for i in W}:
                    q = [[g(W[i][n][k]) - np.mean([g(z['flare']) for z in D[i][4]]) for i in W if D[i][0] == s and D[i][2] == x] for x in p]
                    if q[0] and q[1]: o[s] = float(np.mean([(b > a) + .5 * (b == a) for a in q[0] for b in q[1]]))
                r.append(o)
            both = {s: (r[0][s] + r[1][s]) / 2 for s in r[0] if s in r[1]}; print(f'{n:6s} from {who:12s} {line(both, .975)}   B/P {line(r[0], .975)}   D/T {line(r[1], .975)}')


def piecefit():
    """Is it the letter in the piece, or only that a partner's piece fits worse? d = a + b s per clip, both signed towards its letter; damage alone gives a = 0.
    s is noisy, which flattens b and lifts a. So also with a slope that noise cannot flatten: b = cov(d, z) / cov(s, z), z = another reader's untouched score of the same clip."""
    D = load('flare'); H = load('hush');  W = [v for v in map(json.loads, open(f'{OUT}/piece.jsonl')) if v['id'] in D and v['id'] in H and all(n in v for n in PIECES)]; R = {}
    for v in W:
        sp, x = D[v['id']][0], D[v['id']][2]
        for p in ('bp', 'dt'):
            if x in p:
                g = lambda q: (q[p[1]] - q[p[0]]) * (1 if x == p[1] else -1); f = float(np.mean([g(z['flare']) for z in D[v['id']][4]]))
                R.setdefault(sp, []).append([g(D[v['id']][3]['flare']) - f, x == p[1]] + [g(v[n][0]) - g(v[n][1]) for n in PIECES] + [g(H[v['id']][3][k]) - np.mean([g(z[k]) for z in H[v['id']][4]]) for k in ('decoder2', 'decoder')])
    P = [np.array(r, float) for r in R.values()]; rng = np.random.default_rng(0); B = [rng.integers(0, len(P), len(P)) for _ in range(4000)]
    def fit(a, j):      # both letters count the same, so a general liking for one of them cancels
        w = np.where(a[:, 1] == 1, 1 / max(a[:, 1].sum(), 1), 1 / max((1 - a[:, 1]).sum(), 1)); X = np.c_[np.ones(len(a)), a[:, 0]]; y = a[:, j]
        return np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y * w))
    print(len(W), 'recordings,', len(P), 'people; share with s < 0:', round(float((np.concatenate(P)[:, 0] < 0).mean()), 3))
    for k, n in enumerate(PIECES):
        j = k + 2; al = .05 if n == 'all' else .0125; q = [100 * al / 2, 100 - 100 * al / 2]; A = np.concatenate(P)
        bs = []
        for i in B:
            c = np.concatenate([P[t] for t in i]); bs.append([*fit(c, j), c[:, j].mean(), c[c[:, 0] < 0, j].mean()])
        lo, hi = np.percentile(bs, q, axis=0); e = [*fit(A, j), A[:, j].mean(), A[A[:, 0] < 0, j].mean()]
        print(f'{n:8s}', '   '.join(f'{t} {v:+.3f} ({l:+.3f} to {h:+.3f})' for t, v, l, h in zip(('a', 'b', 'mean d', 'mean d where s < 0'), e, lo, hi)))
    def through(a, j, z):
        w = np.where(a[:, 1] == 1, 1 / max(a[:, 1].sum(), 1), 1 / max((1 - a[:, 1]).sum(), 1)); w = w / w.sum(); mu = lambda x: (w * x).sum(); c = lambda x, y: mu(x * y) - mu(x) * mu(y)
        b = c(a[:, j], a[:, z]) / c(a[:, 0], a[:, z]); return mu(a[:, j]) - b * mu(a[:, 0]), b
    for z, t in ((7, 'second Hush model'), (8, 'main Hush model')):
        print('slope through the', t)
        for k, n in enumerate(PIECES):
            al = .05 if n == 'all' else .0125; bs = [through(np.concatenate([P[t] for t in i]), k + 2, z) for i in B]; lo, hi = np.percentile(bs, [100 * al / 2, 100 - 100 * al / 2], axis=0); e = through(np.concatenate(P), k + 2, z)
            print(f'{n:8s}', '   '.join(f'{u} {v:+.3f} ({l:+.3f} to {h:+.3f})' for u, v, l, h in zip('ab', e, lo, hi)))
    A = [a[:, 6] - a[:, 2:6].sum(1) for a in P]; bs = [np.concatenate([A[t] for t in i]).mean() for i in B]
    print('all four minus the sum of the four, mean score: %+.3f (%+.3f to %+.3f)' % (np.concatenate(A).mean(), *np.percentile(bs, [2.5, 97.5])))


if __name__ == '__main__':
    a = sys.argv[1:]; n = int(a.pop(a.index('--jobs') + 1)) if '--jobs' in a else 4; a = [x for x in a if x != '--jobs']
    crops(n) if a[0] == 'crops' else swap(n) if a[0] == 'swap' else swaptable() if a[0] == 'swaptable' else piece(n) if a[0] == 'piece' else piece(n, True) if a[0] == 'keep' else piecetable() if a[0] == 'piecetable' else piecefit() if a[0] == 'piecefit' else half(n) if a[0] == 'half' else halftable() if a[0] == 'halftable' else table() if a[0] == 'table' else score(a[1], n)
