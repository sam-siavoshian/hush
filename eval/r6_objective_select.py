"""Which prompts to record next. Chosen from the TEXT alone (nobody has seen the clip when a prompt is picked), with the
same number of words to say for every method: 20 x the pool's mean. Methods:
  rand    random order (its spread over seeds is the noise every other method must beat)
  words   the app's rule today (hush/prompts.py): most words not mouthed yet, common words first
  vis     lip shapes in context: new sequences of three viseme classes, weighted by how common they are in English text
  hard    sentences the app's own language model finds most surprising, so that it helps least (a guess at the errors)
  easy    the opposite, as a control
  lossy   an upper bound that a user cannot have: clips on which the unadapted models really have the highest loss
"""
import os, re, sys, collections, functools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from hush.prompts import PACK_DIR, key, pack_names, read_lines

VIS = {}
for _c, _p in dict(P='P B M', F='F V', T='TH DH', D='T D N L', S='S Z', J='CH JH SH ZH', K='K G NG HH', R='R ER', W='W UW UH',
                   i='IY IH Y', e='EH EY AE', a='AA AH AY', o='AO OW OY', u='AW').items():
    for _x in _p.split(): VIS[_x] = _c


@functools.lru_cache(1)
def pron():
    import cmudict
    return cmudict.dict()


def visemes(text):
    """Lip-shape classes of a sentence as one string, '|' between words; words not in CMUdict become '?'."""
    ws = key(text).split()
    return '|' + '|'.join(''.join(VIS[re.sub(r'\d', '', p)] for p in pron()[w][0]) if w in pron() else '?' for w in ws) + '|'


def grams(text, n=3):
    s = visemes(text)
    return [s[i:i + n] for i in range(len(s) - n + 1) if '?' not in s[i:i + n]]


@functools.lru_cache(1)
def library():
    return [s for n in pack_names() for s in read_lines(os.path.join(PACK_DIR, n + '.txt'))]


def greedy(texts, budget, units, weight):
    """Repeatedly take the sentence with the largest gain per word; a unit's worth grows with the square root of its count."""
    left, picked, have, used = list(range(len(texts))), [], collections.Counter(), 0
    U = [collections.Counter(units(t)) for t in texts]; W = [len(key(t).split()) for t in texts]
    while left and used < budget:
        i = max(left, key=lambda i: sum(weight.get(u, 0.0) * ((have[u] + c) ** .5 - have[u] ** .5) for u, c in U[i].items()) / max(1, W[i]))
        left.remove(i); picked.append(i); have.update(U[i]); used += W[i]
    return picked


@torch.no_grad()
def lm_surprise(rec, texts):
    """Language-model cost per word of each sentence."""
    import r6_objective_lib as L
    from hush import adapt as A
    tok = A.Tokenizer(rec.token_list); lm = L.fast_reader(rec).beam_search.scorers['lm']; out = []
    for t in texts:
        seq, tot, st = [rec.model.sos] + tok(t) + [rec.model.eos], 0.0, None
        for i in range(1, len(seq)):
            s, st = lm.batch_score(torch.tensor([seq[:i]]), [st if st is None else st[0]], None); tot -= float(s[0, seq[i]])
        out.append(tot / max(1, len(key(t).split())))
    return out


def choose(method, texts, n=20, seed=0, rec=None, losses=None):
    """Indices of the chosen prompts among texts."""
    words = [len(key(t).split()) for t in texts]; budget = n * float(np.mean(words))
    def fill(order):
        out, used = [], 0
        for i in order:
            if used >= budget: break
            out.append(int(i)); used += words[i]
        return out
    if method == 'rand': return fill(np.random.default_rng(1000 + seed).permutation(len(texts)))
    if method == 'words':
        c = collections.Counter(w for t in library() for w in set(key(t).split()))
        return greedy(texts, budget, lambda t: set(key(t).split()), {w: 1 + min(c.get(w, 0), 50) / 10 for t in texts for w in key(t).split()})
    if method == 'vis':
        return greedy(texts, budget, grams, collections.Counter(g for t in library() for g in grams(t)))
    v = losses if method == 'lossy' else lm_surprise(rec, texts)
    return fill(np.argsort(v) if method == 'easy' else np.argsort(-np.asarray(v)))
