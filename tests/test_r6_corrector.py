"""Unit tests of the r6/corrector research scripts: no downloads, a few seconds."""
import os, sys, random, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import r6_corrector_channel as C
from eval.r6_corrector_stats import align, regions, stats
from eval.r6_corrector_split import part


class TinyLex(C.Lexicon):
    """A Lexicon over a hand-written dictionary (the real one reads CMUdict from disk)."""
    def __init__(self, prons, sentences):
        uni, bi = collections.Counter(), collections.Counter()
        for s in sentences:
            w = ['<s>'] + s.split() + ['</s>']; uni.update(w); bi.update(zip(w, w[1:]))
        self.uni, self.bi, self.N = uni, bi, sum(uni.values())
        self.follow = collections.Counter(a for a, _ in bi)
        self.cmu = {w: [tuple(p.split())] for w, p in prons.items()}
        self.words = self.cmu
        idx = collections.defaultdict(list)
        for w, (ph,) in self.cmu.items():
            v = ''.join(C.VIS[p] for p in ph)
            for k in {v} | {v[:i] + v[i + 1:] for i in range(len(v))}:
                idx[k].append((w, ph))
        self.idx = dict(idx); self._lp = {}


PRONS = {'PAT': 'P AE T', 'BAT': 'B AE T', 'MAT': 'M AE T', 'THE': 'DH AH', 'CAT': 'K AE T', 'SAT': 'S AE T',
         'ON': 'AA N', 'A': 'AH'}
SENTS = ['THE CAT SAT ON THE MAT', 'THE BAT SAT ON A MAT', 'PAT SAT ON THE MAT']


def test_lookalikes_are_cheap():
    assert C.ph_sim('P', 'B') == 1 and C.ph_sim('P', 'P') == 0 and C.ph_sim('P', 'IY') == 4
    P = C.Params()
    assert C.edit_cost(('P', 'AE', 'T'), ('B', 'AE', 'T'), P) < C.edit_cost(('P', 'AE', 'T'), ('K', 'AE', 'T'), P)
    assert C.edit_cost(('P', 'AE', 'T'), ('P', 'AE', 'T'), P) == 0


def test_decoder_finds_truth_without_noise_and_lm_breaks_ties():
    lex = TinyLex(PRONS, SENTS); P = C.Params()
    obs = [p for w in 'THE CAT SAT ON THE MAT'.split() for p in PRONS[w].split()]
    out = C.decode(obs, lex, P, nbest=5)
    assert out[0][0] == 'THE CAT SAT ON THE MAT'
    obs = [p for w in 'THE MAT SAT ON THE MAT'.split() for p in PRONS[w].split()]   # MAT/BAT/PAT look alike
    texts = [t for t, _, _ in C.decode(obs, lex, P, nbest=5)]
    assert 'THE BAT SAT ON THE MAT' in texts and texts[0] != 'THE MAT SAT ON THE MAT'


def test_observe_noise_scales():
    rng = random.Random(0)
    wp = [tuple(PRONS[w].split()) for w in 'THE CAT SAT ON THE MAT'.split()]
    flat = [p for w in wp for p in w]
    clean = C.observe(wp, C.Params(noise=0.0, dele=0.0, ins=0.0, burst=0.0), rng)
    assert clean == flat
    noisy = [C.observe(wp, C.Params(noise=0.5), rng) for _ in range(20)]
    assert sum(o != flat for o in noisy) >= 15


def test_regions_and_stats():
    assert regions('A B C D', 'A X Y D') == [(['B', 'C'], ['X', 'Y'])]
    assert align('A B'.split(), 'A'.split()) == [('A', 'A'), ('B', None)]
    s = stats([('A B C D', ['A X Y D', 'A B C D']), ('E F', ['E F', 'E G'])])
    assert abs(s['wer'] - 2 / 6) < 1e-9 and s['oracle10'] == 0 and s['phrase_share'] == 1.0 and s['exact'] == 0.5


def test_split_is_by_document_and_stable():
    assert part('doc1') == part('doc1')
    shares = collections.Counter(part(f'd{i}') for i in range(20000))
    assert 0.015 < shares['dev'] / 20000 < 0.025 and 0.015 < shares['test'] / 20000 < 0.025


def test_slot_paths_make_new_sentences():
    from eval.r6_corrector_feats import slot_paths
    texts = ['THE BAT SAT', 'THE MAT SAT', 'A BAT SAT', 'THE BAT SET']
    new = slot_paths(texts, [-1.0, -1.2, -1.5, -1.6], max_paths=10)
    assert new and all(t not in texts for t in new) and 'A MAT SAT' in new
