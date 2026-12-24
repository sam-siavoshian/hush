"""Do P and B look alike? Replication of r7_alike.py (main f4aa1d3) on the original GRID corpus. Plan: docs/research/r7_alike_grid.md.
GRID (Cooke, Barker, Cunningham and Shao 2006; Zenodo 3625687, CC BY 4.0): 33 talkers, 1,000 sentences each, one camera, plain voice.

Run from a checkout of main f4aa1d3 (needs eval/r7_alike.py, hush/flare.py), with this file copied into its eval/:
  python eval/r7_alike_grid.py list            # file names of every talker (range requests, no video) -> $ALIKE/listing.json
  python eval/r7_alike_grid.py chosen          # which recordings, by hash; letter against first word; no video
  python eval/r7_alike_grid.py crops [--jobs 3] [--people N]   # one talker at a time: download, crop, delete the video
  ALIKE=... python eval/r7_alike.py score flare|hush --jobs N   # done through this file: python eval/r7_alike_grid.py score flare|hush [--jobs N]
  python eval/r7_alike_grid.py table           # all numbers of the plan
  python eval/r7_alike_grid.py public          # scores per recording (numbers only) -> eval/r7_alike_grid_scores.json
"""
import hashlib, io, json, os, sys, zipfile
os.environ.setdefault('ALIKE', '/home/user/data/r7grid')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

OUT = os.environ['ALIKE']; URL = 'https://zenodo.org/records/3625687/files/%s'
PEOPLE = [f's{k}' for k in range(1, 35) if k != 21]
LETTERS = 'bpdtmnqusx'; CELLS = 20      # cells = word before the letter (AT BY IN WITH) x digit after it; 20 cells per person that hold all of B, P, D, T
H = lambda *x: hashlib.sha256('|'.join(x).encode()).hexdigest()
ORDER = sorted(PEOPLE, key=lambda p: H('grid-person', p))   # the order in which people are cropped and counted, fixed before any video


def listing():
    return json.load(open(f'{OUT}/listing.json'))


def cell(code): return code[2] + code[4]


def chosen():
    """[(id, person, 'plain', code)]. Per person 20 cells (word before x digit after) that hold all of B, P, D and T, the first 20 by hash; from each cell one recording
    of every letter of the plan that the cell holds, the first by hash. So the neighbours on both sides are exactly balanced between B, P, D and T. Plan 2 (r6/scout's design)."""
    out = []
    for p, files in listing().items():
        by = {}
        for n, _ in files:
            if len(n) == 6 and n[3] in LETTERS: by.setdefault(cell(n), {}).setdefault(n[3], []).append(n)
        cells = sorted((c for c, v in by.items() if all(l in v for l in 'bpdt')), key=lambda c: H('grid-cell', p, c))[:CELLS]
        for c in cells:
            for l, v in by[c].items(): out.append((f'{p}_{min(v, key=lambda n: H(p, n))}', p, 'plain', min(v, key=lambda n: H(p, n))))
    return sorted(out)


class Range(io.RawIOBase):
    """Read-only seekable file over HTTPS range requests (only the zip's directory is read by `list`)."""
    def __init__(self, url):
        import requests
        self.u, self.p, self.s = url, 0, requests.Session(); self.n = int(self.s.head(url, allow_redirects=True, timeout=60).headers['Content-Length'])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0): self.p = o if w == 0 else self.p + o if w == 1 else self.n + o; return self.p
    def readinto(self, b):
        if self.p >= self.n: return 0
        r = self.s.get(self.u, headers={'Range': f'bytes={self.p}-{min(self.p + len(b), self.n) - 1}'}, timeout=60); r.raise_for_status(); d = r.content; b[:len(d)] = d; self.p += len(d); return len(d)


def do_list():
    L = {}
    for p in PEOPLE:
        z = zipfile.ZipFile(io.BufferedReader(Range(URL % f'{p}.zip'), 1 << 16))
        L[p] = sorted({i.filename.split('/')[-1][:-4]: i.file_size for i in z.infolist() if i.filename.endswith('.mpg') and 'MACOSX' not in i.filename}.items())
    os.makedirs(OUT, exist_ok=True); json.dump(L, open(f'{OUT}/listing.json', 'w'))


def do_chosen():
    R = chosen(); print(len(R), 'recordings,', len({r[1] for r in R}), 'people; order of people:', ' '.join(ORDER))
    for pair in ('bp', 'dt'):
        n = {(l, w): sum(r[3][3] == l and r[3][0] == w for r in R) for l in pair for w in 'blps'}
        print(pair.upper(), 'recordings by first word (BIN LAY PLACE SET):', {l: [n[l, w] for w in 'blps'] for l in pair})
    import collections
    print('recordings per letter:', dict(sorted(collections.Counter(r[3][3] for r in R).items())))
    w = {l: collections.Counter((r[3][2], r[3][4]) for r in R if r[3][3] == l) for l in 'bpdt'}; print('word before and digit after identical for B, P, D and T:', w['b'] == w['p'] == w['d'] == w['t'])
    m = collections.Counter(r[1] for r in R if r[3][3] in 'mnqusx'); print('M N Q U S X per person: min', min(m.values()), 'max', max(m.values()))
    A = {}
    for r in listing().values():
        for n, _ in r: A[n[0], n[3]] = A.get((n[0], n[3]), 0) + 1
    print('whole corpus, letter by first word (BIN LAY PLACE SET):', {l: [A.get((w, l), 0) for w in 'blps'] for l in 'bpdt'})


def crops(jobs, people):
    """One talker at a time: download the zip (one download), crop the chosen recordings with the app's own pipeline, delete the video."""
    import requests, tempfile
    import r7_alike as A
    os.makedirs(OUT + '/crops', exist_ok=True); R = chosen(); bad = json.load(open(f'{OUT}/broken.json')) if os.path.exists(f'{OUT}/broken.json') else {}
    for p in ORDER[:people]:
        todo = [r[0] for r in R if r[1] == p and not os.path.exists(f'{OUT}/crops/{r[0]}.npy') and r[0] not in bad]
        if not todo: continue
        z = f'{OUT}/{p}.zip'
        for attempt in range(3):          # a broken connection is tried again twice; a refusal (HTTP error) stops at once
            if os.path.exists(z): break
            try:
                with requests.get(URL % f'{p}.zip', stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(z + '.part', 'wb') as f:
                        for b in r.iter_content(1 << 20): f.write(b)
                os.replace(z + '.part', z)
            except requests.HTTPError: raise
            except Exception as e:
                print(p, 'download broken, attempt', attempt + 1, repr(e)[:100], flush=True)
                if attempt == 2: raise
                import time; time.sleep(30)
        def work(j):
            from eval.e2e_cremad import HushPipeline, read_video
            Z = zipfile.ZipFile(z); where = {os.path.basename(n)[:-4]: n for n in Z.namelist() if n.endswith('.mpg') and 'MACOSX' not in n}; pipe = HushPipeline()
            for i in todo[j::jobs]:
                with tempfile.NamedTemporaryFile(suffix='.mpg') as t:
                    try: t.write(Z.read(where[i.split('_')[1]])); t.flush(); fr, fps = read_video(t.name)
                    except Exception as e: fr, fps = [], 0; print('broken', i, repr(e)[:80], flush=True)
                if not len(fr): print('unreadable video', i, flush=True); open(f'{OUT}/broken.{j}.txt', 'a').write(i + ' unreadable\n'); continue
                c = pipe.crops(fr, fps)
                if c is None: print('no face', i, flush=True); open(f'{OUT}/broken.{j}.txt', 'a').write(i + ' noface\n')
                else: np.save(f'{OUT}/crops/.{i}.{j}.npy', c); os.replace(f'{OUT}/crops/.{i}.{j}.npy', f'{OUT}/crops/{i}.npy')
        A.fork(jobs, work)
        for j in range(jobs):
            f = f'{OUT}/broken.{j}.txt'
            if os.path.exists(f): bad.update(dict(l.split() for l in open(f))); os.remove(f)
        json.dump(bad, open(f'{OUT}/broken.json', 'w')); os.remove(z)
        print(p, 'cropped;', sum(os.path.exists(f'{OUT}/crops/{r[0]}.npy') for r in R if r[1] == p), 'clips;', sum(k.startswith(p + '_') for k in bad), 'broken', flush=True)


def patched():
    """r7_alike with GRID's recordings: its scoring, foreign videos and tables are used unchanged."""
    import r7_alike as A
    A.OUT = OUT; A.recordings = lambda: [r for r in chosen()]
    return A


# ------------------------------------------------------------------ numbers of the plan
def scores(name, k):
    """{id: (person, code, letter, frames, {pair: [own s, foreign s ...]})} where s = log p(second letter) - log p(first letter)."""
    A = patched(); D = A.load(name); out = {}
    for i, (s, v, l, own, fr) in D.items():
        q = {}
        for pair in A.PAIRS:
            if l in pair: q[pair] = [own[k][pair[1]] - own[k][pair[0]]] + [f[k][pair[1]] - f[k][pair[0]] for f in fr]
        out[i] = (s, i.split('_')[1], l, int(np.load(f'{OUT}/crops/{i}.npy', mmap_mode='r').shape[0]), q)
    return out


def value(q, what):
    """what: main = own minus mean of the foreign; null = first foreign minus mean of the other foreign; own; foreign"""
    return q[0] - np.mean(q[1:]) if what == 'main' else q[1] - np.mean(q[2:]) if what == 'null' else q[0] if what == 'own' else np.mean(q[1:])


def person_rates(S, pair, what='main', match='all', half=None, by=None, keep=None):
    """{person: share of pairs (one recording of each letter of the pair, same person) ordered right}. match: all pairs (main; the cells balance both neighbours),
    first = same first word, cell = same cell. half: only cells whose hash is even/odd. by: a function of the id that replaces the score (clip length, letter length).
    keep: a function of (id of the first letter's recording, id of the second's) that says whether the pair counts (added after the result, for the length check)."""
    a, b = pair; out = {}; key = dict(all=lambda c: 0, first=lambda c: c[0], cell=cell)[match]
    for p in sorted({v[0] for v in S.values()}):
        R = [(i, v) for i, v in S.items() if v[0] == p and v[2] in pair and len(v[4][pair]) > 2 and (half is None or int(H('half', p, cell(v[1])), 16) % 2 == half)]
        x = lambda i, v: by(i) if by else value(v[4][pair], what)
        A = [(key(v[1]), x(i, v), i) for i, v in R if v[2] == a]; B = [(key(v[1]), x(i, v), i) for i, v in R if v[2] == b]
        o = [(y > z) + .5 * (y == z) for ka, z, ia in A for kb, y, ib in B if ka == kb and z is not None and y is not None and (keep is None or keep(ia, ib))]
        if o: out[p] = float(np.mean(o))
    return out


def mean2(a, b): return {p: (a[p] + b[p]) / 2 for p in a if p in b}


def interval(r, level=.95, seed=0):
    v = np.array(list(r.values())); g = np.random.default_rng(seed); m = v[g.integers(len(v), size=(10000, len(v)))].mean(1)
    lo, hi = np.quantile(m, [(1 - level) / 2, (1 + level) / 2]); return f'{100 * v.mean():5.1f}% ({100 * lo:.1f} to {100 * hi:.1f}), {len(v)} people'


def spread(S):
    """Do people differ? Each person's cells split in two halves by hash; Spearman correlation over people of the voicing rate of the two halves, 95% interval by drawing people."""
    from scipy.stats import spearmanr
    f = lambda h: mean2(person_rates(S, 'bp', half=h), person_rates(S, 'dt', half=h)); a, b = f(0), f(1); P = [p for p in a if p in b]
    x, y = np.array([a[p] for p in P]), np.array([b[p] for p in P]); g = np.random.default_rng(1); bs = []
    for _ in range(4000):
        k = g.integers(len(P), size=len(P)); bs.append(spearmanr(x[k], y[k])[0])
    return f'split-half Spearman {spearmanr(x, y)[0]:+.2f} ({np.nanquantile(bs, .025):+.2f} to {np.nanquantile(bs, .975):+.2f}), {len(P)} people'


def per_person(S, level=.95):
    """Each person's own 95% interval, by drawing that person's cells: how many lie wholly above 50%, hold it, or lie below. Description."""
    up = mid = down = 0; g = np.random.default_rng(2)
    for p in sorted({v[0] for v in S.values()}):
        R = {i: v for i, v in S.items() if v[0] == p}; cells = sorted({cell(v[1]) for v in R.values()}); m = []
        for _ in range(1000):
            T = {}
            for n, c in enumerate(g.choice(cells, len(cells))):
                for i, v in R.items():
                    if cell(v[1]) == c: T[f'{i}#{n}'] = v
            r = [person_rates(T, q).get(p) for q in ('bp', 'dt')]
            if None not in r: m.append(np.mean(r))
        lo, hi = np.quantile(m, [(1 - level) / 2, (1 + level) / 2]); up += lo > .5; down += hi < .5; mid += lo <= .5 <= hi
    return f'people whose own 95% interval lies above 50%: {up}, holds 50%: {mid}, lies below: {down}'


def giveaway(S):
    """Within ONE letter, does s rise with what the first word and the colour say about the letter? Odds from the file names of the OTHER people (naive Bayes, add one half);
    Spearman of s against those log odds, per person and letter, averaged over B, P (pair B/P) and D, T (pair D/T); mean over people, 95% interval by drawing people. Must hold zero."""
    from scipy.stats import spearmanr
    L = listing(); out = {}
    for p in sorted({v[0] for v in S.values()}):
        n = {}
        for q, f in L.items():
            if q != p:
                for c, _ in f: n[c[0], c[3]] = n.get((c[0], c[3]), 0) + 1; n['c' + c[1], c[3]] = n.get(('c' + c[1], c[3]), 0) + 1
        lo = lambda c, a, b: sum(np.log((n.get((k, b), 0) + .5) / (n.get((k, a), 0) + .5)) for k in (c[0], 'c' + c[1]))
        r = []
        for pair in ('bp', 'dt'):
            for l in pair:
                R = [v for v in S.values() if v[0] == p and v[2] == l and len(v[4][pair]) > 2]
                x, y = [lo(v[1], *pair) for v in R], [value(v[4][pair], 'main') for v in R]
                if len(R) > 3 and np.std(x) > 0: r.append(spearmanr(x, y)[0])
        if r: out[p] = float(np.mean(r))
    v = np.array(list(out.values())); g = np.random.default_rng(3); m = v[g.integers(len(v), size=(10000, len(v)))].mean(1)
    return f'{v.mean():+.3f} ({np.quantile(m, .025):+.3f} to {np.quantile(m, .975):+.3f}), {len(v)} people'


def letter_length():
    """{id: length of the letter word by the authors' word times} (matched by sentence name: the folders of alignments.zip are numbered otherwise than the videos)."""
    z = zipfile.ZipFile(f'{OUT}/alignments.zip'); out = {}; names = {r[3]: r[0] for r in chosen()}
    A = {n.split('/')[-1][:-6]: n for n in z.namelist() if n.endswith('.align') and 'MACOSX' not in n}
    for c, i in names.items():
        if c in A:
            w = [l.split() for l in z.read(A[c]).decode().split('\n') if l.strip()]; w = [x for x in w if x[2] not in ('sil', 'sp')]
            if len(w) == 6: out[i] = int(w[3][1]) - int(w[3][0])
    return out


def table():
    T = letter_length() if os.path.exists(f'{OUT}/alignments.zip') else {}
    for f, ks in (('flare', dict(flare='FLARE Large <- counts')), ('hush', dict(decoder='Hush main', decoder2='Hush second'))):
        if not os.path.exists(f'{OUT}/{f}.jsonl'): continue
        for k, name in ks.items():
            S = scores(f, k); print(f'\n{name}: {len(S)} recordings, {len({v[0] for v in S.values()})} people. Pairs within one person; all pairs of the 20 cells unless said otherwise.')
            row = lambda t, r, lv=.95: print(f'  {t:50s} {interval(r, lv)}')
            V = lambda **kw: mean2(person_rates(S, 'bp', **kw), person_rates(S, 'dt', **kw))
            row('MAIN: voicing, B/P and D/T, own minus foreign', V())
            row('B/P (97.5%)', person_rates(S, 'bp'), .975); row('D/T (97.5%)', person_rates(S, 'dt'), .975)
            row('voicing, same first word only', V(match='first')); row('voicing, same cell only', V(match='cell'))
            row('null: one foreign minus the other foreign', V(what='null'))
            row('own video alone', V(what='own')); row('foreign videos alone', V(what='foreign'))
            row('clip length alone (frames)', V(by=lambda i: S[i][3]))
            if T: row('letter length by the word times (description)', V(by=lambda i: T.get(i)))
            for q in ('bd', 'mn', 'qu', 'sx'): row(f'{q.upper()[0]}/{q.upper()[1]}', person_rates(S, q))
            print('  giveaway used? s against first word and colour, within one letter:', giveaway(S))
            print('  do people differ:', spread(S)); print('  ', per_person(S))


def lengths():
    """Added after the main result was read (coordinator's request, 2026-12-24 10:08 UTC): does the reader do more than time the letter?
    The letter word's length by GRID's word times (1000 units = 40 ms = one picture); the voiceless letter (P, T) is usually the longer.
    (a) pairs whose two letters differ in length by at most one picture; (b) pairs in which the voiced letter (B, D) is the longer by more than one picture."""
    T = letter_length(); FR = 1000
    close = lambda ia, ib: ia in T and ib in T and abs(T[ib] - T[ia]) <= FR
    wrong = lambda ia, ib: ia in T and ib in T and T[ia] - T[ib] > FR
    usual = lambda ia, ib: ia in T and ib in T and T[ib] - T[ia] > FR
    for f, ks in (('flare', dict(flare='FLARE Large')), ('hush', dict(decoder='Hush main', decoder2='Hush second'))):
        if not os.path.exists(f'{OUT}/{f}.jsonl'): continue
        for k, name in ks.items():
            S = scores(f, k); print(f'\n{name}: {len(S)} recordings, {len({v[0] for v in S.values()})} people')
            for t, kp in (('all pairs', None), ('(a) lengths within one picture', close), ('(b) length points the wrong way', wrong), ('(c) length points the usual way', usual)):
                G = {}
                for i, v in S.items(): G.setdefault((v[0], v[2]), []).append(i)
                n = sum(1 for p in {v[0] for v in S.values()} for pr in ('bp', 'dt') for ia in G.get((p, pr[0]), []) for ib in G.get((p, pr[1]), []) if kp is None or kp(ia, ib))
                r = mean2(person_rates(S, 'bp', keep=kp), person_rates(S, 'dt', keep=kp)) if kp else mean2(person_rates(S, 'bp'), person_rates(S, 'dt'))
                print(f'  {t:40s} {interval(r)}; {n} pairs')
            print('  ', 'pairs: one B with one P (or D with T) of the same person, any cells')


def public():
    """Numbers only: per recording person, first word, letter, frames and the scores s of each reader (own video first, then the foreign ones)."""
    out = {}
    for f, ks in (('flare', ('flare',)), ('hush', ('decoder', 'decoder2'))):
        if not os.path.exists(f'{OUT}/{f}.jsonl'): continue
        for k in ks:
            for i, (p, w, l, n, q) in scores(f, k).items():
                out.setdefault(i, dict(person=p, sentence=w, letter=l, frames=n))[k] = {x: [round(float(y), 4) for y in v] for x, v in q.items()}
    ids = {r[0] for r in chosen()}; bad = json.load(open(f'{OUT}/broken.json')) if os.path.exists(f'{OUT}/broken.json') else {}; bad = {i: w for i, w in bad.items() if i in ids}
    json.dump(dict(scores=out, broken=bad), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r7_alike_grid_scores.json'), 'w'))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['list', 'chosen', 'crops', 'score', 'table', 'lengths', 'public']); ap.add_argument('what', nargs='?')
    ap.add_argument('--jobs', type=int, default=3); ap.add_argument('--people', type=int, default=len(PEOPLE)); a = ap.parse_args()
    if a.step == 'list': do_list()
    elif a.step == 'chosen': do_chosen()
    elif a.step == 'crops': crops(a.jobs, a.people)
    elif a.step == 'score': patched().score(a.what, a.jobs)
    elif a.step == 'table': table()
    elif a.step == 'lengths': lengths()
    else: public()
