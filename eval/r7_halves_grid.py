"""Two halves on GRID: which letter does a reader follow, the one before the release of the lips or the one after it? Plan: docs/research/r7_halves_grid.md.
Repeats "Two halves" of docs/research/r7_alike.md (Lombard Grid, FLARE) on GRID's 33 people, with the crops, choice of recordings and stored scores of eval/r7_alike_grid.py.

Run from a checkout of main (needs eval/r7_alike.py, hush/flare.py) with eval/r7_alike_grid.py and this file copied into its eval/; ALIKE holds crops/, alignments.zip, flare.jsonl, hush.jsonl:
  python eval/r7_halves_grid.py check                       # pictures only: is the lips' closure where the moved word times put it? No reader is run.
  python eval/r7_halves_grid.py pace flare|hush             # seconds per clip, on 3 clips; the scores are thrown away unread
  python eval/r7_halves_grid.py score flare|hush main|curve [--jobs 3] [--cells N] [--pairs bp,dt]   # resumable: appends to $ALIKE/halves_<reader>_<part>.jsonl
  python eval/r7_halves_grid.py table                       # all numbers of the plan
  python eval/r7_halves_grid.py public                      # scores per clip, numbers and GRID file codes only -> eval/r7_halves_grid_scores.json
"""
import json, math, os, sys, time, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

OUT = os.environ.get('ALIKE', '/home/user/data/r7grid')
CLOSED = ('bin', 'place', 'blue', 'by', 'please')     # other words that start with closed lips; the tested letter is never among them
PARTNER = dict(b='p', p='b', d='t', t='d')
HALVES = dict(upto=(-6, 0), after=(1, 9))             # frames of 40 ms from frame 0 (the closure), both ends included; the same as on Lombard Grid
CURVE = (3, 5, 7)                                     # the partner's (and twin's) film from this frame to 9; from 1 it is "after"
def _box(r0, r1, c0, c1):
    m = np.zeros((96, 96), bool); m[r0:r1, c0:c1] = True; return m


# follow-up B: regions of the 96x96 crop, fixed boxes chosen from the mean crop and where it moves over time (400 crops by hash, before any region was scored)
LIPS = _box(36, 56, 18, 78)                             # the mouth (lips and what shows between them; r6/scout 4): rows of the lips and the opening (motion over 8 grey levels at rows 38 to 54, columns 22 to 72), with a margin
BELOW = _box(56, 96, 0, 96)                             # from the lower lip's edge to the bottom of the crop (jaw and chin)
REGIONS = dict(lips=LIPS, below=BELOW, rest=~(LIPS | BELOW))   # rest: cheeks, the upper lip's area up to the nose, the sides of the mouth's rows
LATE = 9                                              # the control: 9 frames, starting at frame 10 or at the first frame after both letters end, whichever is later
MOUTH = (slice(36, 60), slice(30, 66))                # the mouth's middle in the app's 96x96 crop, as eval/r7_alike.py measures it
WINDOW = (-4, 8)                                      # where the closure is looked for, frames around the moved time, as eval/r7_alike.py


def H(*x):
    import hashlib
    return hashlib.sha256('|'.join(x).encode()).hexdigest()


# ------------------------------------------------------------------ times and the closure
def words():
    """{id: [(start s, end s, word)]} for every chosen recording, by GRID's word times (25,000 units a second; sil and sp left out)."""
    import r7_alike_grid as G
    z = zipfile.ZipFile(f'{OUT}/alignments.zip'); A = {n.split('/')[-1][:-6]: n for n in z.namelist() if n.endswith('.align') and 'MACOSX' not in n}; out = {}
    for i, p, _, c in G.chosen():
        if c in A:
            w = [l.split() for l in z.read(A[c]).decode().split('\n') if l.strip()]
            w = [(int(a) / 25000, int(b) / 25000, x) for a, b, x in w if x not in ('sil', 'sp')]
            if len(w) == 6: out[i] = w
    return out


def opening(i):
    """the mouth's openness per frame: the spread of grey values in its middle (smallest when the lips are shut)."""
    return np.load(f'{OUT}/crops/{i}.npy')[:, MOUTH[0], MOUTH[1]].astype(np.float32).std((1, 2))


def closure(d, t):
    """frame of the smallest openness within WINDOW of the time t (in frames); None at the edges"""
    f = np.arange(int(t) + WINDOW[0], int(t) + WINDOW[1] + 1)
    return None if f[0] < 0 or f[-1] >= len(d) else int(f[np.argmin(d[f])])


def lateness(Wd, ids):
    """{person: [(id, word, seconds from the word's start to the middle of the most closed frame)]}, on the other words only"""
    out = {}
    for i in ids:
        d = opening(i)
        for a, b, x in Wd[i]:
            if x in CLOSED:
                t = a * 25; k = closure(d, t)
                if k is not None: out.setdefault(i.split('_')[0], []).append((i, x, (k + .5 - t) / 25))
    return out


def offsets(L, half=None):
    """{person: median lateness}; half 0/1: only the recordings whose hash is even/odd (for the held-out check)"""
    return {p: float(np.median([v for i, x, v in q if half is None or int(H('half', i), 16) % 2 == half])) for p, q in L.items()}


def frame0(Wd, o, i):
    """(frame 0 of the letter, frame of the letter's end, both counted from the clip's start) with the person's offset o"""
    a, b, _ = Wd[i][3]; s = o[i.split('_')[0]]
    return int((a + s) * 25), int(math.ceil((b + s) * 25))


def check():
    """The check of the plan, pictures only. Prints the numbers and whether scoring may start."""
    import r7_alike_grid as G
    Wd = words(); ids = [i for i in Wd if os.path.exists(f'{OUT}/crops/{i}.npy')]; L = lateness(Wd, ids); o = offsets(L)
    print(f'{len(ids)} recordings with crops and word times; {sum(len(v) for v in L.values())} closed-lip words in {len(L)} people')
    print('lateness of the closure after the word start, ms: median over people', f'{1000 * np.median(list(o.values())):.0f}', 'range', f'{1000 * min(o.values()):.0f} to {1000 * max(o.values()):.0f}')
    # (1) held out: offset from one half of the recordings, residual measured on the other half, per word
    res = {}
    for h in (0, 1):
        oh = offsets(L, 1 - h)
        for p, q in L.items():
            for i, x, v in q:
                if int(H('half', i), 16) % 2 == h: res.setdefault(x, []).append(round((v - oh[p]) * 25))
    ok1 = True
    for x in CLOSED:
        r = np.array(res[x]); m = float(np.median(r)); ok1 &= abs(m) <= 1
        print(f'  other word {x:7s} held-out residual, frames: median {m:+.1f}, within one frame {100 * np.mean(np.abs(r) <= 1):.0f}%, n {len(r)}')
    # (2) the tested B and P: is the mouth most closed at frame 0?
    r = []
    for i in ids:
        if i.split('_')[1][3] in 'bp':
            f, _ = frame0(Wd, o, i); d = opening(i); k = closure(d, f)
            if k is not None: r.append((i, i.split('_')[1][3], k - f))
    r = np.array([v for _, _, v in r]); m = float(np.median(r)); ok2 = abs(m) <= 1
    print(f'  tested B and P: most closed frame minus frame 0: median {m:+.1f}, within one frame {100 * np.mean(np.abs(r) <= 1):.0f}%, n {len(r)}')
    D = place_bp(); print('  B and P apart (r6/scout rule 3; described): mean most closed frame minus frame 0, B', f"{np.mean(D['b']):+.2f}", 'P', f"{np.mean(D['p']):+.2f};",
                          'per person B minus P', fmt_d(interval({w: np.mean(v['b']) - np.mean(v['p']) for w, v in D['by'].items() if v['b'] and v['p']}, .95)))
    print('CHECK', 'PASSES: scoring may start' if ok1 and ok2 else 'FAILS: nothing is scored')
    return ok1 and ok2


def place(Wd=None, o=None):
    """{id: most closed frame minus frame 0} for every B, P, D, T clip (pictures only)"""
    if Wd is None:
        Wd = words(); o = offsets(lateness(Wd, [i for i in Wd if os.path.exists(f'{OUT}/crops/{i}.npy')]))
    out = {}
    for i in Wd:
        if i.split('_')[1][3] in 'bpdt' and os.path.exists(f'{OUT}/crops/{i}.npy'):
            f = frame0(Wd, o, i)[0]; k = closure(opening(i), f)
            if k is not None: out[i] = k - f
    return out


def place_bp():
    P = place(); D = dict(b=[], p=[], by={})
    for i, v in P.items():
        l = i.split('_')[1][3]
        if l in 'bp': D[l].append(v); D['by'].setdefault(i.split('_')[0], dict(b=[], p=[]))[l].append(v)
    return D


def fmt_d(x): return f'{x[0]:+.2f} frames ({x[1]:+.2f} to {x[2]:+.2f}), {x[3]} people'


# ------------------------------------------------------------------ donors and grafts
def donors(Wd, o, cells=None, pairs=('bp', 'dt')):
    """{id: {'upto': (twin, partner), 'after': (twin, partner)}}: twin and partner from ONE other cell of the same person; for "upto" a cell with the same word before the letter,
    for "after" (and late and curve) one with the same digit after it, else any (r6/scout's change 1); the first by hash. Only the letters of pairs.
    cells: use only each person's first N cells by the existing hash order (r7_alike_grid.chosen)."""
    import r7_alike_grid as G
    C = {}; order = {}
    for i, p, _, c in G.chosen():
        if i in Wd and os.path.exists(f'{OUT}/crops/{i}.npy'): C.setdefault(p, {}).setdefault(G.cell(c), {})[c[3]] = i
    for p in C: order[p] = sorted(C[p], key=lambda c: H('grid-cell', p, c))
    keep = {p: set(order[p][:cells] if cells else order[p]) for p in C}; out = {}
    for p, by in C.items():
        for c in keep[p]:
            for l, i in by[c].items():
                if not any(l in q for q in pairs): continue
                q = PARTNER[l]; other = sorted((d for d in keep[p] if d != c and l in by[d] and q in by[d]), key=lambda d: H('donor', i, d))
                if not other: continue
                same = lambda k: [d for d in other if d[k] == c[k]] or other      # cell = word before (0) + digit after (1)
                out[i] = {h: (by[same(k)[0]][l], by[same(k)[0]][q]) for h, k in (('upto', 0), ('after', 1))}
    return out


def graft(x, f, y, g, lo, hi, mask=None):
    """clip x (frame 0 at f) with frames lo..hi (from frame 0, both included) taken from clip y (frame 0 at g); None if they do not fit.
    mask: only these pixels of those frames come from y (follow-up B); the rest stays x's own"""
    if f + lo < 0 or g + lo < 0 or f + hi >= len(x) or g + hi >= len(y): return None
    z = x.copy(); a, b = slice(f + lo, f + hi + 1), slice(g + lo, g + hi + 1)
    z[a] = y[b] if mask is None else np.where(mask, y[b], z[a]); return z


def variants(Wd, o, i, ks, part):
    """{name: (lo, hi, donors)} of the grafts for clip i; ks: its donors {'upto': (twin, partner), 'after': ...}; the same frames for twin and partner.
    main: the two halves and the late control (9 frames from the first frame after the letter ends in the clip and in both donors; r6/scout's change 2, no floor);
    curve: the film from frame 3, 5, 7 to 9."""
    if part == 'curve': return {f'from{s}': (s, 9, ks['after']) for s in CURVE}
    if part == 'regions':     # follow-up B: frames 1 to 9, only the region from the donor (r_), or everything but the region (x_)
        v = {f'{w}_{g}': HALVES['after'] + (ks['after'], m if w == 'r' else ~m) for g, m in REGIONS.items() for w in ('r', 'x')}
        v['blank'] = HALVES['after'] + (('blank',),)      # r6/scout 1: frames 1 to 9 all the clip's own frame 0, no donor: what the rest of the clip knows
        return v
    s = max([1] + [e - f for f, e in (frame0(Wd, o, k) for k in (i,) + tuple(ks['after']))])
    return dict(upto=HALVES['upto'] + (ks['upto'],), after=HALVES['after'] + (ks['after'],), late=(s, s + LATE - 1, ks['after']))


# ------------------------------------------------------------------ scoring
def reader(name):
    """(encode, {key: score(e, sentences)}) for flare (key flare) or hush (keys decoder, decoder2: Hush main and second)"""
    import torch
    torch.set_num_threads(1)
    if name == 'flare':
        from hush.flare import Flare
        m = Flare.load(os.environ['FLARE']).eval()
        return (lambda x: m.encode(m.normalize(x), None)), (lambda e, t: dict(flare=[float(v) for v in m.score(e, [s.lower() for s in t])[0]]))
    from hush.ensemble import SECOND_MODEL
    from hush.flare_vote import HushScores
    from hush.recognizer import Recognizer
    r = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=False); h = HushScores(r)
    return r.encode, (lambda e, t: (lambda q: {k: [float(z['scores'][k]) for z in q] for k in ('decoder', 'decoder2')})(h(e, t)))


def rows(i, Wd, o, N, part, enc, sc):
    """one output row: for every variant, [twin, partner] each {key: {letter: log p}}; donors and frames kept; a variant that does not fit in all three clips is left out"""
    from r7_alike import text
    c = i.split('_')[1]; l = c[3]; q = sorted({l, PARTNER[l]}); t = [text(c, x) for x in q]; x = np.load(f'{OUT}/crops/{i}.npy'); f = frame0(Wd, o, i)[0]; row = dict(id=i, donors={}, frames={})
    for n, (lo, hi, ks, *m) in variants(Wd, o, i, N[i], part).items():
        z = [graft(x, f, np.repeat(x[f:f + 1], len(x), 0), f, lo, hi) if k == 'blank' else graft(x, f, np.load(f'{OUT}/crops/{k}.npy'), frame0(Wd, o, k)[0], lo, hi, *m) for k in ks]
        if all(v is not None for v in z): row[n] = [{key: dict(zip(q, v)) for key, v in sc(enc(v), t).items()} for v in z]; row['donors'][n] = list(ks); row['frames'][n] = [lo, hi]
    return row


def setup(cells=None, pairs=('bp', 'dt')):
    Wd = words(); ids = [i for i in Wd if os.path.exists(f'{OUT}/crops/{i}.npy')]; o = offsets(lateness(Wd, ids)); return Wd, o, donors(Wd, o, cells, pairs)


def score(name, part, jobs, cells=None, pairs=('bp', 'dt')):
    import r7_alike as A
    Wd, o, N = setup(cells, pairs); p = f'{OUT}/halves_{name}_{part}.jsonl'; done = {json.loads(l)['id'] for l in open(p)} if os.path.exists(p) else set()
    todo = sorted((i for i in N if i not in done), key=lambda i: H('todo', i)); print(len(N), 'clips with donors;', len(todo), 'to do', flush=True)
    def work(j):
        enc, sc = reader(name)
        import torch
        with open(p, 'a') as f, torch.no_grad():
            for i in todo[j::jobs]: f.write(json.dumps(rows(i, Wd, o, N, part, enc, sc)) + '\n'); f.flush()
    A.fork(jobs, work)


def pace(name):
    """seconds per clip for the main part (6 grafts read), on 3 clips; nothing is written or shown but the time"""
    import torch
    Wd, o, N = setup(); enc, sc = reader(name); ids = sorted(N, key=lambda i: H('pace', i))[:3]; t = time.time()
    with torch.no_grad():
        for i in ids: rows(i, Wd, o, N, 'main', enc, sc)
    print(f'{name}: {(time.time() - t) / len(ids):.1f} s per clip (one process); {len(N)} clips with donors')


# ------------------------------------------------------------------ numbers
def signed(v, key, pair):
    """s of one reading: log p(second letter of the pair) - log p(first)"""
    return v[key][pair[1]] - v[key][pair[0]]


def rates(R, F, letter, pair, n, which, key, ok=None):
    """{person: share of pairs (one clip of each letter of pair, same person, all cells) ordered by the clips' OWN letters} for variant n read with donor which (0 twin, 1 partner).
    R: {id: row}; F: {id: mean of the foreign s for that pair} (the language part, from the stored scores); letter: {id: letter}
    ok(i, j): if given, only pairs it allows (i of the second letter, j of the first)"""
    by = {}
    for i, r in R.items():
        if n in r and letter[i] in pair and i in F: by.setdefault(i.split('_')[0], {}).setdefault(letter[i], []).append((i, signed(r[n][which], key, pair) - F[i]))
    out = {}
    for p, q in by.items():
        v = [(y > z) + .5 * (y == z) for j, z in q.get(pair[0], []) for i, y in q.get(pair[1], []) if ok is None or ok(i, j)]
        if v: out[p] = float(np.mean(v))
    return out


def interval(r, level, seed=0):
    v = np.array(list(r.values())); g = np.random.default_rng(seed); m = v[g.integers(len(v), size=(10000, len(v)))].mean(1)
    lo, hi = np.quantile(m, [(1 - level) / 2, (1 + level) / 2]); return float(v.mean()), float(lo), float(hi), len(v)


def verdict(R, F, letter, key, pair='bp', level=.975):
    """The decision of the plan for one reader and one pair, and every number it rests on."""
    I = {(n, w): interval(rates(R, F, letter, pair, n, w, key), level) for n in ('upto', 'after', 'late') for w in (0, 1)}
    over, under = lambda n, w: I[n, w][1] > .5, lambda n, w: I[n, w][2] < .5
    blind = [n for n in ('upto', 'after') if not over(n, 0)]
    if blind: v = 'could have shown nothing (twin not wholly over 50%: ' + ', '.join(blind) + ')'
    elif under('after', 1) and over('upto', 1): v = 'AFTER: the letter followed is the one from just after the closure'
    elif under('upto', 1) and over('after', 1): v = 'BEFORE: the letter followed is the one up to the closure'
    elif over('after', 1): v = "NOT REPEATED: Lombard Grid's result is not repeated (after from the partner wholly over 50%)"      # r6/scout's rule 4
    else: v = 'not settled'
    d = {p: a - b for p, a in rates(R, F, letter, pair, 'late', 0, key).items() for q, b in rates(R, F, letter, pair, 'late', 1, key).items() if p == q}
    c = I['late', 1][1] > .5; dl = interval(d, .95)
    ctl = ('passes: the late film from the partner leaves the order wholly over 50%' + ('' if dl[1] <= 0 <= dl[2] else f'; it moves it by {100 * dl[0]:+.1f} points against the twin (described)')
           if c else 'FAILS: the late film from the partner does not leave the order wholly over 50%')
    return v, ctl, I, dl


def stored(name, key):
    """F, letter from the stored whole-clip scores: {id: mean foreign s} per pair"""
    import r7_alike_grid as G
    S = G.scores(name, key); F = {pair: {i: float(np.mean(v[4][pair][1:])) for i, v in S.items() if pair in v[4]} for pair in ('bp', 'dt')}
    return F, {i: v[2] for i, v in S.items()}


def fmt(x): return f'{100 * x[0]:5.1f}% ({100 * x[1]:.1f} to {100 * x[2]:.1f}), {x[3]} people'


def table():
    for name, keys in (('flare', dict(flare='FLARE Large (decides)')), ('hush', dict(decoder2='Hush second (second reader, own yes or no)', decoder='Hush main (described)'))):
        p = f'{OUT}/halves_{name}_main.jsonl'
        if not os.path.exists(p): continue
        R = {v['id']: v for v in map(json.loads, open(p))}; P = place()
        for key, title in keys.items():
            F, letter = stored(name, key)
            for pair in ('bp', 'dt'):
                RR = {i: r for i, r in R.items() if letter.get(i, '') in pair}
                if not RR: continue
                lv = .975 if pair == 'bp' else .95; v, ctl, I, dl = verdict(RR, F[pair], letter, key, pair, lv)
                print(f'\n{title}, {pair.upper()}{" (decides)" if pair == "bp" else " (described only, 95%)"}: {len(RR)} clips')
                print('  clips per variant and letter (r6/scout rule 5):', '; '.join(f"{n} " + ', '.join(f"{x.upper()} {sum(1 for i, r in RR.items() if n in r and letter[i] == x)}" for x in pair) for n in ('upto', 'after', 'late')))
                for n in ('upto', 'after', 'late'):
                    print(f'  {n:6s} from the twin {fmt(I[n, 0])}   from the partner {fmt(I[n, 1])}')
                print(f'  late: twin minus partner {100 * dl[0]:+.1f} points ({100 * dl[1]:+.1f} to {100 * dl[2]:+.1f}), 95%')
                # r6/scout rule 3: only clips whose own closure and both donors' closures lie within one frame of frame 0
                Q = {i: {k: w for k, w in r.items() if k not in ('upto', 'after', 'late') or all(abs(P.get(z, 9)) <= 1 for z in [i] + r['donors'][k])} for i, r in RR.items()}
                v2, ctl2, I2, _ = verdict(Q, F[pair], letter, key, pair, lv)
                print('  only clips with recipient, twin and partner closed within one frame of frame 0:', '; '.join(f"{n} " + ', '.join(f"{x.upper()} {sum(1 for i, r in Q.items() if n in r and letter[i] == x)}" for x in pair) for n in ('upto', 'after')))
                for n in ('upto', 'after', 'late'):
                    print(f'    {n:6s} from the twin {fmt(I2[n, 0])}   from the partner {fmt(I2[n, 1])}')
                print(f'    -> {v2}')
                if v.startswith('AFTER') and not v2.startswith('AFTER'): v = 'not settled (AFTER only in the full table, not where frame 0 is sure; r6/scout rule 3)'
                print(f'  -> {v}' if pair == 'bp' else f'  (as the rule would read: {v})'); print(f'  control: {ctl}')
            pc = f'{OUT}/halves_{name}_curve.jsonl'
            if os.path.exists(pc):
                C = {v['id']: v for v in map(json.loads, open(pc))}
                for pair in ('bp', 'dt'):
                    CC = {i: r for i, r in C.items() if letter.get(i, '') in pair}
                    if not CC: continue
                    print(f'  curve {pair.upper()}, partner film from frame s to 9 (twin beside it), 95%:', '; '.join(
                        f's={s}: twin {100 * interval(rates(CC, F[pair], letter, pair, f"from{s}", 0, key), .95)[0]:.1f}, partner {fmt(interval(rates(CC, F[pair], letter, pair, f"from{s}", 1, key), .95))}' for s in CURVE))


# ------------------------------------------------------------------ follow-up A: the letter's length (stored scores only)
def letter_len(Wd):
    """{id: length of the letter word in 40 ms frames}, by GRID's word times (which come from the sound)"""
    return {i: (w[3][1] - w[3][0]) * 25 for i, w in Wd.items()}


def length_verdict(R, F, letter, key, Ln, pair='bp', level=.975):
    """"after" with lengths matched: a clip counts only if its twin AND its partner donor have letters within one frame of its own; pairs only if their two clips are within one frame.
    Returns the verdict, the two intervals, the counts, and (described, 95%) the clips whose partner donor's length points the wrong way."""
    tol = lambda a, b: abs(Ln[a] - Ln[b]) <= 1
    K = {i: r for i, r in R.items() if 'after' in r and i in Ln and all(z in Ln and tol(i, z) for z in r['donors']['after'])}
    ok = lambda i, j: tol(i, j)
    I = [interval(rates(K, F, letter, pair, 'after', w, key, ok), level) for w in (0, 1)]
    if not I[0][1] > .5: v = 'could have shown nothing (twin not wholly over 50%)'
    elif I[1][2] < .5: v = "NOT MERELY THE LETTER'S LENGTH: with lengths matched, the partner's frames 1 to 9 still turn the order"
    elif I[1][1] > .5: v = "LENGTH CAN CARRY IT: with lengths matched, the partner's frames 1 to 9 no longer turn the order"
    else: v = 'not settled'
    pairs = sum(1 for i in K for j in K if i.split('_')[0] == j.split('_')[0] and letter[i] == pair[1] and letter[j] == pair[0] and ok(i, j))
    n = dict(clips={x: sum(1 for i in K if letter[i] == x) for x in pair}, pairs=pairs, people=len({i.split('_')[0] for i in K}))
    # wrong way: a partner donor of the second letter shorter than a clip of the first, or of the first letter longer than a clip of the second
    W = {i: r for i, r in R.items() if 'after' in r and i in Ln and r['donors']['after'][1] in Ln
         and ((letter[i] == pair[0] and Ln[r['donors']['after'][1]] < Ln[i]) or (letter[i] == pair[1] and Ln[r['donors']['after'][1]] > Ln[i]))}
    J = [interval(rates(W, F, letter, pair, 'after', w, key), .95) for w in (0, 1)]
    return v, I, n, J, {x: sum(1 for i in W if letter[i] == x) for x in pair}


def length():
    Wd = words(); Ln = letter_len(Wd)
    for name, keys in (('flare', dict(flare='FLARE Large (decides)')), ('hush', dict(decoder2='Hush second (own yes or no)', decoder='Hush main (described)'))):
        R = {v['id']: v for v in map(json.loads, open(f'{OUT}/halves_{name}_main.jsonl'))}
        for key, title in keys.items():
            F, letter = stored(name, key); RR = {i: r for i, r in R.items() if letter.get(i, '') in 'bp'}
            v, I, n, J, nw = length_verdict(RR, F['bp'], letter, key, Ln)
            print(f'\n{title}, B/P, "after" with lengths within one frame: clips B {n["clips"]["b"]}, P {n["clips"]["p"]}; {n["pairs"]} pairs; {n["people"]} people')
            print(f'  from the twin {fmt(I[0])}   from the partner {fmt(I[1])}\n  -> {v}')
            print(f'  wrong way (described, 95%; all pairs among them): clips B {nw["b"]}, P {nw["p"]}: from the twin {fmt(J[0])}   from the partner {fmt(J[1])}')


# ------------------------------------------------------------------ follow-up B: what in the picture (regions of frames 1 to 9)
TESTS = 6                                               # per reader: 3 regions x (region from the partner wholly under 50%; everything but it from the partner wholly over 50%)
LEVEL_B = 1 - .05 / TESTS                               # each interval at 99.17%, as 97.5% was 1 - .05 / 2 for the two tests of the main rule


def region_verdict(R, F, letter, key, pair='bp', level=LEVEL_B):
    """{region: (verdict, intervals)}: r_ = only the region from the donor, x_ = everything but the region; [twin, partner] each.
    "Over 50%" claims (test b, and the first half of "does not carry it") also need the partner's order wholly ABOVE blank (frames 1 to 9 all the clip's own frame 0),
    as a paired difference per person at the same level (r6/scout 1): else the reader may only be falling back on the rest of the clip."""
    out = {}; blank = rates(R, F, letter, pair, 'blank', 0, key)
    for g in REGIONS:
        I = {(w, d): interval(rates(R, F, letter, pair, f'{w}_{g}', d, key), level) for w in 'rx' for d in (0, 1)}
        D = {w: interval({p: v - blank[p] for p, v in rates(R, F, letter, pair, f'{w}_{g}', 1, key).items() if p in blank}, level) for w in 'rx'}
        I['blank', 0] = interval(blank, level)
        over, under = lambda w, d: I[w, d][1] > .5, lambda w, d: I[w, d][2] < .5
        above = lambda w: D[w][1] > 0
        t1 = ('could have shown nothing' if not over('r', 0) else under('r', 1))
        t2 = ('could have shown nothing' if not over('x', 0) else (over('x', 1) and above('x')))
        if t1 is True and t2 is True: v = 'OUTWEIGHS ALL THE REST, BOTH WAYS: from the partner it turns the order; with everything else from the partner it holds its own letter, above blank'
        elif t1 is True: v = 'TURNS IT; whether it also holds it is not shown'
        elif t2 is True: v = 'HOLDS IT, DOES NOT TURN IT: with everything else from the partner it holds its own letter, above blank; from the partner alone it does not turn it'
        elif 'could have shown nothing' in (t1, t2): v = 'could have shown nothing (a twin not wholly over 50%)'
        elif over('r', 1) and above('r') and under('x', 1): v = 'DOES NOT CARRY IT: from the partner it leaves the order (above blank), and everything else from the partner turns it'
        else: v = 'not settled'
        out[g] = (v, I, D)
    return out


def leavers(per=20, limit=8, mid=46):
    """r6/scout 3, pictures only: per person, the rows (mean over columns 18 to 77) where the crops move by more than `limit` grey levels over time,
    from the person's first `per` B/P crops by hash. {person: (mouth band: the run of such rows through the mouth's middle row `mid`, or None; any such row outside 36 to 55)}"""
    import r7_alike_grid as G
    by = {}
    for i, p, _, c in G.chosen():
        if c[3] in 'bp' and os.path.exists(f'{OUT}/crops/{i}.npy'): by.setdefault(p, []).append(i)
    out = {}
    for p, ids in by.items():
        m = np.mean([np.load(f'{OUT}/crops/{i}.npy').astype(np.float32).std(0)[:, 18:78].mean(1) for i in sorted(ids, key=lambda i: H('rows', i))[:per]], 0) > limit
        band = None
        if m[mid]:
            a = b = mid
            while a > 0 and m[a - 1]: a -= 1
            while b < len(m) - 1 and m[b + 1]: b += 1
            band = (a, b)
        out[p] = (band, bool(m[:36].any() or m[56:].any()))
    return out


def mismatch(Wd, o, i, k):
    """mean |openness of clip i - openness of donor k| over frames 1 to 9 from frame 0 (grey-level spread of the mouth's middle)"""
    x, y, f, g = opening(i), opening(k), frame0(Wd, o, i)[0], frame0(Wd, o, k)[0]
    return float(np.abs(x[f + 1:f + 10] - y[g + 1:g + 10]).mean()) if f + 10 <= len(x) and g + 10 <= len(y) and f >= 0 and g >= 0 else None


def regions():
    Wd, o, _ = setup(pairs=('bp',)); M = {}; Lv = leavers()
    out = {p for p, (r, _) in Lv.items() if r is None or r[0] < 36 or r[1] > 55}; other = {p for p, (_, x) in Lv.items() if x}
    print('mouth band (rows moving by more than 8 grey levels, through row 46), per person:', '; '.join(f'{p} {r[0]}-{r[1]}' if r else f'{p} none' for p, (r, _) in sorted(Lv.items())))
    print(f'{len(out)} of {len(Lv)} people: mouth band leaves rows 36 to 55 (the rule); {len(other)} have some other moving row outside 36 to 55 (described)')
    for name, keys in (('flare', dict(flare='FLARE Large (decides)')), ('hush', dict(decoder2='Hush second (own yes or no)', decoder='Hush main (described)'))):
        p = f'{OUT}/halves_{name}_regions.jsonl'
        if not os.path.exists(p): continue
        R = {v['id']: v for v in map(json.loads, open(p))}
        for key, title in keys.items():
            F, letter = stored(name, key); RR = {i: r for i, r in R.items() if letter.get(i, '') in 'bp'}
            V = region_verdict(RR, F['bp'], letter, key); W = region_verdict({i: r for i, r in RR.items() if i.split('_')[0] not in out}, F['bp'], letter, key) if out else V
            U = region_verdict({i: r for i, r in RR.items() if i.split('_')[0] not in other}, F['bp'], letter, key)
            print(f'\n{title}, B/P, frames 1 to 9, {len(RR)} clips, intervals {100 * LEVEL_B:.2f}% ({TESTS} tests); blank (frames 1 to 9 = own frame 0) {fmt(V["lips"][1]["blank", 0])}')
            for g in REGIONS:
                for tag, X in (('', V), ('  without the people whose mouth band leaves the box (the rule):', W), ('  described: without everyone with any other moving row outside 36 to 55:', U)):
                    v, I, D = X[g]
                    if tag: print(f'  {tag}')
                    print(f'  {g:5s} only it from the donor: twin {fmt(I["r", 0])}  partner {fmt(I["r", 1])}; partner minus blank {100 * D["r"][0]:+.1f} ({100 * D["r"][1]:+.1f} to {100 * D["r"][2]:+.1f})')
                    print(f'  {"":5s} all but it from the donor: twin {fmt(I["x", 0])}  partner {fmt(I["x", 1])}; partner minus blank {100 * D["x"][0]:+.1f} ({100 * D["x"][1]:+.1f} to {100 * D["x"][2]:+.1f})')
                    print(f'  {"":5s} -> {v}')
                v, w = V[g][0], W[g][0]
                if v.split(':')[0] != w.split(':')[0] and not v.startswith(('not settled', 'could')):
                    print(f'  {g}: verdict -> not settled (it does not hold without the {len(out)} people who leave the box; r6/scout 3)')
                else: print(f'  {g}: verdict -> {v}')
            # the trap of mismatched opening (described, 95%): only clips whose partner differs in openness no more than the median twin does
            for i, r in RR.items():
                if i not in M: M[i] = [mismatch(Wd, o, i, k) for k in r['donors']['r_lips']] if 'r_lips' in r['donors'] else [None, None]     # a graft that did not fit
            t = np.median([m[0] for m in M.values() if m[0] is not None]); Q = {i: r for i, r in RR.items() if M[i][1] is not None and M[i][1] <= t}
            print(f'  described: partner opening within the median twin mismatch ({t:.1f} grey levels): {len(Q)} clips, 95%')
            for g in REGIONS:
                print(f'  {g:5s} partner: only it {fmt(interval(rates(Q, F["bp"], letter, "bp", f"r_{g}", 1, key), .95))}   all but it {fmt(interval(rates(Q, F["bp"], letter, "bp", f"x_{g}", 1, key), .95))}')


def public():
    out = {}
    for name in ('flare', 'hush'):
        for part in ('main', 'curve', 'regions'):
            p = f'{OUT}/halves_{name}_{part}.jsonl'
            if os.path.exists(p):
                for v in map(json.loads, open(p)):
                    d = out.setdefault(v['id'], {})
                    for n in ('donors', 'frames'): d.setdefault(n, {}).update(v.get(n, {}))
                    for n, w in v.items():
                        if n not in ('id', 'donors', 'frames'): d.setdefault(n, {})[name] = [{k: {x: round(y, 4) for x, y in z.items()} for k, z in u.items()} for u in w]
    json.dump(dict(note='per clip: variant -> reader -> [twin, partner] -> model -> letter -> log p of the sentence with that letter', scores=out),
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r7_halves_grid_scores.json'), 'w'))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['check', 'pace', 'score', 'table', 'length', 'regions', 'public']); ap.add_argument('what', nargs='*')
    ap.add_argument('--jobs', type=int, default=3); ap.add_argument('--cells', type=int); ap.add_argument('--pairs', default='bp,dt'); a = ap.parse_args()
    if a.step == 'check': check()
    elif a.step == 'pace': pace(a.what[0])
    elif a.step == 'score': score(a.what[0], a.what[1], a.jobs, a.cells, tuple(a.pairs.split(',')))
    elif a.step == 'table': table()
    elif a.step == 'length': length()
    elif a.step == 'regions': regions()
    else: public()
