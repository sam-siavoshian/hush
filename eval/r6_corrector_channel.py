"""A synthetic lip-reading channel: text in, n-best list of what a lip reader might have written out.

Lip reading cannot see voicing or the tongue, so many phonemes look alike. The real decoder fills in what the
camera misses with its language prior, so its errors are fluent, often whole phrases, and often shift word
boundaries. This channel imitates that mechanism rather than copying error tables:

1. truth -> phonemes (CMU pronouncing dictionary, stress removed).
2. "What the camera saw": the phoneme string with noise. Each phoneme is swapped for another one with a probability
   that depends on how alike they look (same mouth shape: likely; different shape: rare), some are dropped or
   inserted (more often the invisible ones: tongue and throat sounds), and a sentence-level difficulty scales all
   of it (some clips are clean, some are bad).
3. A decoder searches word sequences whose pronunciation matches the observation, cost = weighted edit distance
   at phoneme level (look-alike swaps cheap), plus a word bigram prior and a word bonus. Its n-best are then
   re-scored with the beam search's own language model (eval/r6_corrector_lm.py), as in the real beam.

Parameters (noise levels, how much the lips reveal beyond the mouth shape, prior weights) are chosen to make the
synthetic n-best lists match real decodes on statistics that matter for a corrector (eval/r6_corrector_fit.py).
"""
import math, random, re, collections, os, pickle
import numpy as np

DATA = '/home/user/data/corr'

# mouth-shape class of each phoneme (stress removed)
VIS = {}
for cls, ph in dict(P='P B M', F='F V', D='TH DH', T='T D N L', S='S Z', K='K G NG HH Y', C='CH JH SH ZH', R='R',
                    W='W', i='IY IH', e='EH EY AE', a='AA AH AY AW', o='AO OW OY', u='UH UW', r='ER').items():
    for p in ph.split():
        VIS[p] = cls
PHONES = sorted(VIS)
VOWELS = set('IY IH EH EY AE AA AH AY AW AO OW OY UH UW ER'.split())
# classes that are easy to confuse with each other (tongue invisible, neighbouring vowels, rounding)
NEAR = {frozenset(x) for x in ['TS', 'TK', 'SC', 'DT', 'DS', 'ie', 'ea', 'ao', 'ou', 'uW', 'oW', 'rR', 'RW', 'ra', 'KT',
                               'ei', 'au']}
# how easily a phoneme goes unseen (deleted) or is imagined (inserted): by class
HIDE = dict(K=1.6, T=1.2, S=0.8, D=0.8, R=0.8, a=1.0, e=0.8, i=0.9, r=0.6, o=0.5, u=0.6, C=0.4, W=0.4, F=0.3, P=0.25)


def ph_sim(p, q):
    """0 same phoneme, 1 same mouth shape, 2 near shapes, 3 vowel/vowel or consonant/consonant, 4 otherwise."""
    if p == q: return 0
    a, b = VIS[p], VIS[q]
    if a == b: return 1
    if frozenset((a, b)) in NEAR: return 2
    if (p in VOWELS) == (q in VOWELS): return 3
    return 4


SIM = np.array([[ph_sim(p, q) for q in PHONES] for p in PHONES])
PI = {p: i for i, p in enumerate(PHONES)}


class Params:
    """Defaults are overwritten by the fitted values (eval/r6_corrector_fit.py writes channel_params.json)."""
    def __init__(self, **kw):
        self.noise = 0.25        # mean per-phoneme swap probability at difficulty 1
        self.diff_a = 0.9        # sentence difficulty ~ Gamma(shape diff_a, mean 1)
        self.sw = (0.0, 1.0, 0.35, 0.05, 0.01)  # relative swap weights by similarity level 0..4
        self.dele = 0.05         # deletion probability (x HIDE, x difficulty)
        self.ins = 0.03          # insertion probability
        self.burst = 0.15        # chance of a badly seen stretch (several words) in a sentence
        self.burst_mult = 4.0    # noise multiplier inside it
        self.c_sim = (0.0, 1.2, 2.6, 4.0, 6.0)  # decoder cost (nats) of matching a phoneme to one at similarity level
        self.c_del = 2.0         # decoder cost of a phoneme seen but not in the word / in the word but not seen
        self.lm_w = 0.6          # bigram prior weight inside the search
        self.word_bonus = 1.0    # per word
        self.beam_lm_w = 0.3     # beam LM weight in the final score (as in the app)
        self.vis_scale = 1.0     # visual-cost to score scale
        self.__dict__.update(kw)


# ---------------------------------------------------------------- lexicon and word prior

def load_cmudict(path=f'{DATA}/cmudict/cmudict.dict'):
    pron = collections.defaultdict(list)
    for line in open(path, encoding='latin-1'):
        line = line.split('#')[0].strip()
        if not line: continue
        w, *ph = line.split()
        w = re.sub(r'\(\d+\)$', '', w).upper()
        ph = tuple(re.sub(r'\d', '', p) for p in ph)
        if all(p in VIS for p in ph) and ph not in pron[w]:
            pron[w].append(ph)
    return pron


class Lexicon:
    """Words with pronunciations and corpus counts, indexed by mouth-shape string (and its one-deletion variants)."""

    def __init__(self, sentences, min_count=2, max_per_key=40):
        cmu = load_cmudict()
        uni, bi = collections.Counter(), collections.Counter()
        for s in sentences:
            w = ['<s>'] + s.split() + ['</s>']
            uni.update(w); bi.update(zip(w, w[1:]))
        self.uni, self.bi = uni, bi
        self.N = sum(uni.values())
        self.follow = collections.Counter(a for a, _ in bi)  # distinct followers per word (Witten-Bell)
        self.words = {w: cmu[w] for w, c in uni.items() if c >= min_count and w in cmu}
        self.cmu = cmu
        idx = collections.defaultdict(list)
        for w, prons in self.words.items():
            for ph in prons:
                v = ''.join(VIS[p] for p in ph)
                for k in {v} | {v[:i] + v[i + 1:] for i in range(len(v))} if len(v) > 1 else {v}:
                    idx[k].append((uni[w], w, ph))
        self.idx = {k: [(w, ph) for _, w, ph in sorted(v, reverse=True)[:max_per_key]] for k, v in idx.items()}
        self._lp = {}
        self._ulp = {}

    def ulp(self, w):
        c = self.__dict__.setdefault('_ulp', {})
        r = c.get(w)
        if r is None: r = c[w] = self.lp_uni(w)
        return r

    def lp_uni(self, w):
        return math.log((self.uni.get(w, 0) + 0.5) / (self.N + 0.5 * len(self.uni)))

    def lp(self, prev, w):
        """Witten-Bell bigram, natural log."""
        k = (prev, w)
        r = self._lp.get(k)
        if r is None:
            c_prev, t = self.uni.get(prev, 0), self.follow.get(prev, 0)
            pu = math.exp(self.lp_uni(w))
            if c_prev == 0:
                r = math.log(pu)
            else:
                lam = c_prev / (c_prev + t)
                r = math.log(lam * self.bi.get(k, 0) / c_prev + (1 - lam) * pu)
            if len(self._lp) > 2_000_000: self._lp.clear()
            self._lp[k] = r
        return r

    def phones(self, text, rng=None):
        out = []
        for w in text.split():
            p = self.cmu.get(w)
            if not p: return None
            out.append(p[0] if rng is None else rng.choice(p))
        return out


# ---------------------------------------------------------------- what the camera saw

def observe(word_phones, P, rng, d=None):
    """Noisy phoneme string from the true phonemes (list of per-word tuples). Returns the flat observed list."""
    flat = [p for w in word_phones for p in w]
    d = rng.gammavariate(P.diff_a, 1.0 / P.diff_a) if d is None else d
    mult = np.ones(len(flat))
    if rng.random() < P.burst and len(flat) > 4:
        L = rng.randint(4, max(4, min(len(flat), 14)))
        s = rng.randint(0, len(flat) - L)
        mult[s:s + L] = P.burst_mult
    sw = np.array(P.sw)
    out = []
    for p, m in zip(flat, mult):
        e = min(0.95, P.noise * d * m)
        if rng.random() < min(0.9, P.dele * d * m * HIDE[VIS[p]]):
            continue
        if rng.random() < e:
            w = sw[SIM[PI[p]]].copy(); w[PI[p]] = 0
            p = PHONES[int(np.searchsorted(np.cumsum(w), rng.random() * w.sum()))]
        out.append(p)
        if rng.random() < min(0.5, P.ins * d * m):
            q = PHONES[rng.randrange(len(PHONES))]
            if rng.random() < HIDE[VIS[q]] / 1.6: out.append(q)
    return out


# ---------------------------------------------------------------- the decoder

def edit_cost(a, b, P):
    """Weighted edit distance between phoneme tuples a (hypothesis word) and b (observed span)."""
    cs, cd = P.c_sim, P.c_del
    n, m = len(a), len(b)
    prev = [j * cd for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [i * cd * HIDE[VIS[a[i - 1]]] / 1.2] + [0.0] * m
        ai = PI[a[i - 1]]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + cd * HIDE[VIS[a[i - 1]]] / 1.2, cur[j - 1] + cd,
                         prev[j - 1] + cs[SIM[ai, PI[b[j - 1]]]])
        prev = cur
    return prev[m]


def decode(obs, lex, P, beam=20, nbest=20, max_span=14, per_span=8):
    """N-best word sequences for an observed phoneme list: [(words, vis_cost, bigram_lp)]."""
    N = len(obs)
    if N == 0: return []
    vobs = ''.join(VIS[p] for p in obs)
    # lattice: edges[i] = [(j, word, cost)]
    edges = [[] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, min(N, i + max_span) + 1):
            key = vobs[i:j]
            cand = {}
            for k in {key} | ({key[:t] + key[t + 1:] for t in range(len(key))} if len(key) > 1 else set()):
                for w, ph in lex.idx.get(k, ()):
                    if w in cand: continue
                    if abs(len(ph) - (j - i)) > 2: continue
                    cand[w] = edit_cost(ph, obs[i:j], P)
            if cand:
                best = sorted(cand.items(), key=lambda x: x[1] - 0.3 * lex.ulp(x[0]))[:per_span]
                edges[i] += [(j, w, c) for w, c in best]
    # beam search over positions; a hypothesis is (score, vis, lm, words)
    hyps = [[] for _ in range(N + 1)]
    hyps[0] = [(0.0, 0.0, 0.0, ('<s>',))]
    # allow skipping an observed phoneme (seen but nothing there) at a cost
    for i in range(N):
        if not hyps[i]: continue
        # prune: keep the best `beam`, at most 2 per last word
        hyps[i].sort(key=lambda h: -h[0])
        kept, per = [], collections.Counter()
        for h in hyps[i]:
            if per[h[3][-1]] < 2:
                kept.append(h); per[h[3][-1]] += 1
                if len(kept) >= beam: break
        for sc, vc, lm, ws in kept:
            hyps[i + 1].append((sc - P.c_del, vc + P.c_del, lm, ws))  # skip one observed phoneme
            for j, w, c in edges[i]:
                l = lex.lp(ws[-1], w)
                hyps[j].append((sc - c + P.lm_w * l + P.word_bonus, vc + c, lm + l, ws + (w,)))
    fin = []
    for sc, vc, lm, ws in hyps[N]:
        l = lex.lp(ws[-1], '</s>')
        fin.append((sc + P.lm_w * l, vc, lm + l, ws[1:]))
    fin.sort(key=lambda h: -h[0])
    out, seen = [], set()
    for sc, vc, lm, ws in fin:
        if ws in seen or not ws: continue
        seen.add(ws); out.append((' '.join(ws), vc, lm))
        if len(out) >= nbest: break
    return out


def nbest_for(text, lex, P, rng, beam_lm=None, nbest=10, two=True):
    """Synthetic n-best list for one true sentence, in the app's format (text, score, scores), best first.
    Two lip models: two observations of the same sentence (same difficulty, independent noise), each decoded; the
    union of candidates is scored against both. None if a word has no pronunciation."""
    wp = lex.phones(text, rng)
    if wp is None: return None
    d = rng.gammavariate(P.diff_a, 1.0 / P.diff_a)
    obs = [observe(wp, P, rng, d) for _ in range(2 if two else 1)]
    cands = {}
    for t, vc, lm in decode(obs[0], lex, P, nbest=max(20, nbest)):  # search with the first model's view;
        cands.setdefault(t, lm)                                    # the second only scores (cheaper)
    if not cands: return None
    texts = list(cands)
    vis = []
    for t in texts:
        ph = tuple(p for w in lex.phones(t) or [] for p in w)
        vis.append([edit_cost(ph, tuple(o), P) for o in obs])
    vis = np.array(vis)
    blm = beam_lm.logprob(texts) if beam_lm is not None else np.zeros(len(texts))
    out = []
    for t, v, b in zip(texts, vis, blm):
        nw = len(t.split())
        parts = [-P.vis_scale * x + P.lm_w * cands[t] + P.word_bonus * nw for x in v]
        s = float(np.mean(parts) + P.beam_lm_w * b)
        out.append(dict(text=t, score=s, scores=dict(vis1=float(parts[0]), vis2=float(parts[-1]), lm=float(b))))
    out.sort(key=lambda h: -h['score'])
    return out[:nbest]


def build_lexicon(cache=f'{DATA}/lexicon.pkl'):
    if os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    from eval.r6_corrector_split import load, SOURCES
    sents = [s for src in SOURCES for s in load(src, 'train')]
    lex = Lexicon(sents)
    pickle.dump(lex, open(cache, 'wb'))
    return lex
