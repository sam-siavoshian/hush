"""New sentences from the beam search's list, judged by the lip models themselves (docs/research/r6_lattice.md).

The search ends with about 70 sentences. The right words are often there, but in sentences that were never put
together. This builds them:
  splice      replace one differing stretch of the best sentence by what another listed sentence has there
  look-alike  replace one word by a dictionary word that looks the same on the lips but was never listed
and scores each new sentence exactly (hush/rescore.py). Repeats from the best sentences until nothing improves.

A sentence here is a tuple of words, a word a tuple of word-piece numbers.
"""
import re
import numpy as np

# ---------- how alike two words look ----------
# Phoneme -> what the lips show (after Jeffers & Barley; Lee & Yook). Vowels by lip shape.
CLASSES = dict(P='P B M', F='F V', T='TH DH', D='T D N L', S='S Z', J='CH JH SH ZH', K='K G NG HH', R='R ER', W='W',
               U='UW UH', i='IY IH Y', e='EH EY AE', a='AA AH AY', o='AO OW OY', u='AW')
VISEME = {p: c for c, ps in CLASSES.items() for p in ps.split()}
ORDER = ''.join(CLASSES)
VOWELS = 'Uieaou'
HIDDEN = 'DKe'          # made inside the mouth (or a neutral vowel): easily missed, so cheap to add or drop


def _sub(a, b):
    if a == b: return 0.0
    if a in VOWELS and b in VOWELS: return 0.4
    if a in 'DKST' and b in 'DKST': return 0.5     # tongue sounds behind open lips
    if {a, b} in ({'S', 'J'}, {'W', 'U'}, {'R', 'W'}, {'J', 'D'}): return 0.5
    return 1.0


SUB = np.array([[_sub(a, b) for b in ORDER] for a in ORDER], np.float32)
GAP = np.array([0.5 if a in HIDDEN else 0.8 for a in ORDER], np.float32)


def visemes(phones):
    return tuple(ORDER.index(VISEME[re.sub(r'\d', '', p)]) for p in phones)


class LookAlikes:
    """Words that look like a given word. prons: {WORD: [viseme tuples]}; prior: {WORD: frequency score}."""
    def __init__(self, prons, prior):
        rows = [(w, v) for w, vs in prons.items() for v in set(vs)]
        self.prons, self.prior = prons, prior
        self.words = [w for w, _ in rows]; self.n = np.array([len(v) for _, v in rows])
        self.a = np.zeros((len(rows), max(self.n)), np.int64)
        for i, (_, v) in enumerate(rows): self.a[i, :len(v)] = v
        self.cum = np.concatenate([np.zeros((len(rows), 1), np.float32), np.cumsum(GAP[self.a], 1)], 1)
        self.cache = {}

    def _dist(self, v):
        """Weighted edit distance from viseme string v to every word at once."""
        prev = self.cum
        for x in v:
            cur = np.empty_like(prev); cur[:, 0] = prev[:, 0] + GAP[x]
            sub = prev[:, :-1] + SUB[x][self.a]; dele = prev[:, 1:] + GAP[x]; best = np.minimum(sub, dele)
            for j in range(self.a.shape[1]): cur[:, j + 1] = np.minimum(best[:, j], cur[:, j] + GAP[self.a[:, j]])
            prev = cur
        return prev[np.arange(len(self.n)), self.n]

    def near(self, word, k=60, slack=0.35):
        """Up to k words by closeness (ties: common words first). slack: most distance allowed per viseme, at least 1."""
        if word not in self.prons: return []
        if word not in self.cache:
            best = {}
            for v in set(self.prons[word]):
                d = self._dist(v)
                for i in np.flatnonzero(d <= max(1.0, slack * len(v))):
                    w = self.words[i]
                    if w != word and d[i] < best.get(w, 9e9): best[w] = float(d[i])
            self.cache[word] = sorted(best, key=lambda w: best[w] - 0.25 * self.prior.get(w, 0.0))[:200]
        return self.cache[word][:k]


def load_lookalikes(cmudict, min_zipf=3.0):
    """Index over the common words of a CMU pronouncing dictionary file."""
    from wordfreq import zipf_frequency
    prons, prior = {}, {}
    for line in open(cmudict, encoding='utf-8'):
        p = line.split('#')[0].split()
        if len(p) < 2: continue
        w = re.sub(r'\(\d\)$', '', p[0])
        if not re.fullmatch(r"[a-z']+", w): continue
        z = prior.get(w.upper())
        if z is None: z = prior[w.upper()] = zipf_frequency(w, 'en')
        if z >= min_zipf: prons.setdefault(w.upper(), []).append(visemes(p[1:]))
    return LookAlikes(prons, prior)


# ---------- sentences as words of pieces ----------

def to_words(toks, starts):
    """Word pieces -> tuple of words. starts: set (or mask) of the pieces that begin a word."""
    out = []
    for t in toks:
        if starts[t] or not out: out.append([t])
        else: out[-1].append(t)
    return tuple(tuple(w) for w in out)


def flat(words):
    return [t for w in words for t in w]


def regions(a, b, cost=None):
    """The stretches where sentence b differs from sentence a: [(i, j, words of b)] = replace a[i:j]."""
    from hush.wordnet import align
    out, i, start, new = [], 0, None, []     # i: next word of a
    for x, y in align(a, b, cost=cost or (lambda p, q: 0.0 if p == q else 1.0)) + [(len(a), None)]:
        if x == len(a) or (x is not None and y is not None and a[x] == b[y]):
            if start is not None: out.append((start, i, tuple(new))); start = None
            i = (x or 0) + 1
        else:
            if start is None: start, new = i, []
            if x is not None: i = x + 1
            if y is not None: new.append(b[y])
    return out


def splice(a, i, j, new):
    return a[:i] + tuple(new) + a[j:]


class Builder:
    """Local search over whole sentences.

    scorer: hush.rescore.SentenceScorer with its input set. starts: per piece, does it begin a word. spell(word) ->
    pieces, text(word pieces) -> WORD. look: a LookAlikes index or None."""
    def __init__(self, scorer, starts, spell, text, look=None, per_round=48, bases=3, rounds=4, look_near=60, word_bonus=0.0):
        self.sc, self.starts, self.spell, self.text, self.look = scorer, starts, spell, text, look
        self.per_round, self.bases, self.rounds, self.look_near, self.word_bonus = per_round, bases, rounds, look_near, word_bonus

    def _add(self, sents, how):
        for w, s in zip(sents, self.sc.score([flat(w) for w in sents])):
            t = ' '.join(self.text(x) for x in w); v = self.sc.total(s) + self.word_bonus * len(w)
            if t not in self.pool or v > self.pool[t]['total']:     # one entry per text, its best spelling in pieces
                self.pool[t] = dict(words=w, s=s, total=v, how=self.pool.get(t, {}).get('how', how), text=t)
            self.seen.add(w)

    def _splices(self, base):
        """Every differing stretch between the base and the pool, with a cheap guess of what the swap brings."""
        out = {}
        parts = lambda e: sum(self.sc.weights[k] * e['s'][k] for k in ('d1', 'd2', 'lm') if k in e['s'])
        b = base['words']; pb = parts(base); at = np.cumsum([0] + [len(w) for w in b])
        for e in self.pool.values():
            if e is base: continue
            pe = parts(e); ea = np.cumsum([0] + [len(w) for w in e['words']])
            for i, j, new in regions(b, e['words']):
                k = self._find(e['words'], new, i)
                gain = float(pe[ea[k]:ea[k + len(new)]].sum() - pb[at[i]:at[j]].sum())
                if gain > out.get((i, j, new), -1e9): out[(i, j, new)] = gain
        return [(b, m, g, 'splice') for m, g in out.items()]

    @staticmethod
    def _find(words, new, near):
        ks = [k for k in range(len(words) - len(new) + 1) if words[k:k + len(new)] == new]
        return min(ks, key=lambda k: abs(k - near)) if ks else 0

    def _lookalikes(self, base):
        b = base['words']; toks = flat(b); at = np.cumsum([0] + [len(w) for w in b]); W = self.sc.weights
        dist = self.sc.distributions(toks)
        mix = sum(W[k] * v for k, v in dist.items()).numpy()
        parts = sum(W[k] * base['s'][k] for k in ('d1', 'd2', 'lm') if k in base['s'])
        out = []
        for i, w in enumerate(b):
            words = [self.spell(x) for x in self.look.near(self.text(w), self.look_near)]
            words += [(int(t),) for t in np.argsort(-mix[at[i]])[:12] if self.starts[t]]
            for n in dict.fromkeys(words):
                if n and n != w:
                    out.append((b, (i, i + 1, (n,)), float(mix[at[i], n[0]] - 1.0 * (len(n) - 1) - parts[at[i]:at[i + 1]].sum()), 'look'))
        return out

    def _with_ctc(self, base, moves):
        """Adds the exact CTC change of each move to its guess (cheap: no network is run)."""
        if not moves: return []
        W = self.sc.weights; c = self.sc.ctc([flat(splice(b, *m)) for b, m, _, _ in moves])
        g0 = sum(W[k] * base['s'][k] for k in c)
        return [(g + sum(W[k] * c[k][n] for k in c) - g0 + self.word_bonus * (len(m[2]) - (m[1] - m[0])), b, m, how) for n, (b, m, g, how) in enumerate(moves)]

    def start(self, toks_list):
        self.pool, self.seen = {}, set()
        sents = list(dict.fromkeys(to_words(t, self.starts) for t in toks_list if t))
        self._add(sents, 'beam')

    def run(self):
        """Local search. Returns the pool best first."""
        expanded = set(); self.trace = []
        for r in range(self.rounds):
            top = sorted(self.pool.values(), key=lambda e: -e['total'])
            bases = [e for e in top[:self.bases] if e['text'] not in expanded]
            if not bases: break
            moves = []
            for e in bases:
                expanded.add(e['text'])
                m = self._splices(e) + (self._lookalikes(e) if self.look else [])
                moves += [(e['total'] + g, b, mv, how) for g, b, mv, how in self._with_ctc(e, m)]
            new = {}
            for v, b, mv, how in sorted(moves, key=lambda x: -x[0]):
                s = splice(b, *mv)
                if s and s not in self.seen and s not in new: new[s] = how
                if len(new) >= self.per_round: break
            for how in ('splice', 'look'):
                part = [s for s, h in new.items() if h == how]
                if part: self._add(part, f'{how}{r + 1}')
            self.trace.append((len(moves), len(new), max(e['total'] for e in self.pool.values())))
        return sorted(self.pool.values(), key=lambda e: -e['total'])
