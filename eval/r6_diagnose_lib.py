"""Shared code for the error diagnosis (docs/research/r6_diagnose.md): reading the caches, lip classes, alignment.

Clips: the 661 LRS3 test rows of p0.parquet (A = 0-199, B = 300-499, C = the rest). Nothing is tuned here, so all are used.
"""
import os, sys, re, json, collections, functools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

D = '/home/user/data/r6/diagnose'
MBR = '/home/user/data/mbr'
M3 = '/home/user/data/models3/scores'
CTX = '/home/user/data/ctx'
W = dict(decoder=0.45, decoder2=0.45, ctc=0.05, ctc2=0.05, lm=0.3)     # the app's fused score
PARTS = ('decoder', 'decoder2', 'ctc', 'ctc2', 'lm')
SPLITS = dict(A=list(range(200)), B=list(range(300, 500)), C=list(range(200, 300)) + list(range(500, 661)))
SPLIT_OF = {i: s for s, ii in SPLITS.items() for i in ii}


def fused(sc): return sum(W[k] * sc[k] for k in W)


def rows(path):
    if not os.path.exists(path): return {}
    out = {}
    for l in open(path):
        try: x = json.loads(l)
        except Exception: continue      # a line cut off by a kill
        out[int(x['i'])] = x
    return out


@functools.lru_cache(None)
def nbest():
    """{clip: {'ref', 'frames', 'hyps'}}; hyps = the app's list, best first, by the beam's own score."""
    out = {}
    for p in (f'{MBR}/nbest_0_200.jsonl', f'{MBR}/nbest_300_200.jsonl', f'{M3}/nbest_C.jsonl'):
        for i, r in rows(p).items():
            r['ref'] = r['ref'].strip()
            r['all'] = r['hyps']        # A and B: also what each model finds alone
            r['hyps'] = sorted((h for h in r['hyps'] if 'fused' in h['rank']), key=lambda h: h['rank']['fused'])
            out[i] = r
    return out


@functools.lru_cache(None)
def meta():
    return {int(m['i']): m for m in json.load(open(f'{CTX}/meta.json'))}


def encodings(split):
    """{clip: (encoder output of model 1, of model 2)} from the caches, memory-mapped."""
    import torch
    if split == 'C':
        return torch.load(f'{M3}/enc_C.pt', weights_only=True, mmap=True)
    off = SPLITS[split][0]
    e = torch.load(f'/home/user/data/enc2_cache_{off}_200.pt', weights_only=True, mmap=True)
    return {off + k: (e['e1'][k], e['e2'][k]) for k in range(200)}


# ---------- words, sounds, lip classes ----------
# FINE keeps every distinction a good lip-reader could make from the front (about 20 classes); COARSE is the usual
# textbook merge (12). The truth for a webcam lies between; every result is given for both.
FINE = {}
for _c, _p in dict(P='P B M', F='F V', T='TH DH', D='T D N', L='L', S='S Z', J='CH JH SH ZH', K='K G NG', h='HH', R='R', E='ER', W='W', U='UW UH',
                   i='IY', I='IH Y', e='EH', E2='EY', A2='AE', a='AA', V='AH', Y='AY', o='AO', O='OW', q='OY', u='AW').items():
    for _x in _p.split(): FINE[_x] = _c
COARSE = {}
for _c, _p in dict(P='P B M', F='F V', T='TH DH', D='T D N L S Z K G NG HH Y', J='CH JH SH ZH', R='R ER', W='W UW UH OW OY',
                   e='IY IH EH EY AE AH', a='AA AY AW AO').items():
    for _x in _p.split(): COARSE[_x] = _c
MID = {}                # the 14 classes of eval/context_homophene.py
for _c, _p in dict(P='P B M', F='F V', T='TH DH', D='T D N L', S='S Z', J='CH JH SH ZH', K='K G NG HH', R='R ER', W='W UW UH', i='IY IH Y', e='EH EY AE',
                   a='AA AH AY', o='AO OW OY', u='AW').items():
    for _x in _p.split(): MID[_x] = _c
MAPS = dict(fine=FINE, mid=MID, coarse=COARSE)


@functools.lru_cache(None)
def cmu():
    d = collections.defaultdict(list)
    for l in open(f'{CTX}/cmudict.dict'):
        p = l.split('#')[0].split()
        if len(p) < 2: continue
        w = re.sub(r'\(\d\)$', '', p[0]).upper(); ph = tuple(re.sub(r'\d', '', x) for x in p[1:])
        if ph not in d[w]: d[w].append(ph)
    return dict(d)


_DIG = {'5': 'FIVE', '9': 'NINE', '10': 'TEN', '11': 'ELEVEN', '20': 'TWENTY', '25': 'TWENTY FIVE', '27': 'TWENTY SEVEN', '28': 'TWENTY EIGHT', '35': 'THIRTY FIVE',
        '60': 'SIXTY', '238': 'TWO HUNDRED THIRTY EIGHT', 'IRRECONCILEABLE': 'IRRECONCILABLE'}   # all the words the dictionary lacks in truths and first guesses


@functools.lru_cache(None)
def phones(w):
    """Pronunciations of a word; for words the dictionary lacks, a possessive or plural rule, else None."""
    d = cmu(); w = w.upper()
    if w in d: return tuple(d[w])
    if w in _DIG:
        out = ((),)
        for x in _DIG[w].split(): out = tuple(a + p for a in out for p in d.get(x, ()))
        return out or None
    for suf, ph in (("'S", ('Z',)), ("S'", ('Z',)), ('S', ('Z',)), ("'", ())):
        if w.endswith(suf) and w[:-len(suf)] in d: return tuple(p + ph for p in d[w[:-len(suf)]])
    return None


@functools.lru_cache(200000)
def looks(words, fine='fine'):
    """Every lip-class string a word sequence (tuple) can have: a set of tuples, None if a word is unknown.
    A class repeated across a word boundary is kept: GOOD DAY has a longer closure than GO DAY."""
    m = MAPS[fine if isinstance(fine, str) else 'fine' if fine else 'coarse']
    out = {()}
    for w in words:
        ps = phones(w)
        if ps is None: return None
        out = {a + tuple(m[x] for x in p) for a in out for p in ps}
        if len(out) > 400: out = set(sorted(out)[:400])
    return frozenset(out)


def lev(a, b, sub=None):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + ((x != y) if sub is None else sub(x, y))))
        prev = cur
    return prev[-1]


def look_distance(a, b, fine='fine'):
    """Fewest lip classes that must change between two word sequences, and the longer length."""
    x, y = looks(tuple(a), fine), looks(tuple(b), fine)
    if x is None or y is None: return None, None
    best = min(((lev(p, q), max(len(p), len(q))) for p in x for q in y), key=lambda t: (t[0], t[1]))
    return best


def regions(ref, hyp):
    """Maximal runs of wrong words: [(ref words, hyp words, ref start, hyp start)]."""
    from hush.wordnet import align
    out, cur = [], None
    pi = pj = 0
    for i, j in align(ref, hyp):
        ok = i is not None and j is not None and ref[i] == hyp[j]
        if ok:
            if cur: out.append(cur); cur = None
        else:
            if cur is None: cur = ([], [], pi, pj)
            if i is not None: cur[0].append(ref[i])
            if j is not None: cur[1].append(hyp[j])
        if i is not None: pi = i + 1
        if j is not None: pj = j + 1
    if cur: out.append(cur)
    return out


def edits(a, b): return lev(a, b)


def region_errors(r): return edits(r[0], r[1])


def boot(num, den, groups=None, n=4000, seed=0):
    """95% interval of 100 * sum(num) / sum(den), resampling sentences or groups (talks)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if groups is not None:
        u, g = np.unique(np.asarray(groups), return_inverse=True)
        num = np.bincount(g, num, len(u)); den = np.bincount(g, den, len(u))
    ix = np.random.default_rng(seed).integers(0, len(num), (n, len(num)))
    return np.percentile(100 * num[ix].sum(1) / np.maximum(den[ix].sum(1), 1e-9), [2.5, 97.5])


FUNCTION = set("""A AN THE AND OR BUT IF THEN THAN SO AS AT BY FOR FROM IN INTO OF OFF ON ONTO OUT OVER TO UP WITH WITHOUT ABOUT AFTER BEFORE UNDER THROUGH
I ME MY MINE MYSELF YOU YOUR YOURS HE HIM HIS SHE HER HERS IT ITS WE US OUR OURS THEY THEM THEIR THEIRS THIS THAT THESE THOSE WHO WHOM WHOSE WHICH WHAT
WHEN WHERE WHY HOW AM IS ARE WAS WERE BE BEEN BEING DO DOES DID DOING DONE HAVE HAS HAD HAVING WILL WOULD SHALL SHOULD CAN COULD MAY MIGHT MUST NOT NO NOR
THERE HERE ALL ANY SOME EACH EVERY BOTH VERY JUST ALSO TOO
I'M I'VE I'LL I'D YOU'RE YOU'VE YOU'LL YOU'D HE'S HE'LL HE'D SHE'S SHE'LL SHE'D IT'S IT'LL IT'D WE'RE WE'VE WE'LL WE'D THEY'RE THEY'VE THEY'LL THEY'D THAT'S
THERE'S HERE'S WHAT'S WHO'S HOW'S WHERE'S LET'S DON'T DOESN'T DIDN'T ISN'T AREN'T WASN'T WEREN'T HAVEN'T HASN'T HADN'T WON'T WOULDN'T CAN'T COULDN'T SHOULDN'T""".split())
NUMBER = set("""ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN FIFTEEN SIXTEEN SEVENTEEN EIGHTEEN NINETEEN TWENTY THIRTY FORTY
FIFTY SIXTY SEVENTY EIGHTY NINETY HUNDRED THOUSAND MILLION BILLION TRILLION FIRST SECOND THIRD FOURTH FIFTH HALF""".split())


@functools.lru_cache(None)
def names():
    """Words of the references that the transcript writes with a capital in the middle of a sentence."""
    cap, low = collections.Counter(), collections.Counter()
    for m in meta().values():
        t = m['ted']
        if isinstance(t, str):
            import ast
            try: t = ast.literal_eval(t)
            except Exception: t = {}
        for s in (t or {}).values():
            for s1 in re.split(r'(?<=[.!?:"])\s+', str(s or '')):
                for w in re.findall(r"[A-Za-z']+", s1)[1:]:
                    (cap if w[0].isupper() else low)[w.upper()] += 1
    return {w for w, n in cap.items() if n > low[w] and w not in FUNCTION and w not in NUMBER and len(w) > 1}


def kind(w):
    if w in NUMBER or any(c.isdigit() for c in w): return 'number'
    if w in names(): return 'name'
    if w in FUNCTION: return 'function'
    return 'content'
