"""The language model inside the beam (hush/fusion.py), with a tiny random LLM and a toy tokenizer: nothing is downloaded."""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import torch

from hush.beam import FastBeamSearch
from hush.fusion import ContextReader, Fusion, WordTree, LOG0
from tests.test_beam import setup

VOCAB = ['<|endoftext|>', '.', ',', '\n'] + [chr(97 + i) for i in range(26)] + [' ' + chr(97 + i) for i in range(26)] + \
        [' the', ' The', ' cat', ' cats', ' ca', 'ts', ' dog', ' do', "'t", ' on', ' in', 'cat', 'The', 'the', ' C', ' T', '日']
PIECES = ['<blank>', '▁THE', '▁CAT', '▁CA', 'T', 'S', 'TS', '▁DO', 'G', '▁DOG', "'", '▁I', 'N', '▁', '<eos>']


class Tok:
    bos_token, eos_token_id = None, 0
    def __len__(self): return len(VOCAB)
    def decode(self, ids): return ''.join(VOCAB[i] for i in ids)
    def convert_tokens_to_ids(self, t): return VOCAB.index(t)
    def __call__(self, text, add_special_tokens=False):     # longest match first
        ids = []
        while text:
            t = max((v for v in VOCAB if text.startswith(v)), key=len, default=None)
            if t is None: text = text[1:]; continue
            ids.append(VOCAB.index(t)); text = text[len(t):]
        return {'input_ids': ids}


@pytest.fixture(scope='module')
def lm():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=len(VOCAB) + 3, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                        num_key_value_heads=2, max_position_embeddings=512, initializer_range=0.5, tie_word_embeddings=True)).eval()


@pytest.fixture
def tree(lm):
    return WordTree(lm, Tok(), PIECES)


def direct(lm, tree, ids):
    """log-probabilities of ids[1:] over the English part of the vocabulary, one plain pass."""
    with torch.no_grad(): lg = lm(input_ids=torch.tensor([ids])).logits[0].float()[:, tree.order]
    lp = lg.log_softmax(-1)
    return [float(lp[k, tree.lex.row[t]]) for k, t in enumerate(ids[1:])]


def test_a_word_scores_what_a_plain_pass_gives(lm, tree):
    ctx = 'the dog.'; node = tree.root(ctx)
    tree.root('something else that must stay invisible')
    for w in ('ON', 'IN', 'ON'):                             # one token, no other spelling
        tree.prepare([(node, w, True)]); lp, nxt = tree.word(node, w)
        ids = Tok()('<|endoftext|>' + ctx)['input_ids'] + [VOCAB.index(' ' + w.lower())]
        assert lp == pytest.approx(direct(lm, tree, ids)[-1], abs=1e-3)
    # the word after it: the LLM must see the context and ' on', and neither ' in' nor the other text
    tree.prepare([(nxt, 'IN', False)])
    assert tree.word(nxt, 'IN')[0] == pytest.approx(direct(lm, tree, ids + [VOCAB.index(' in')])[-1], abs=1e-3)


def test_both_spellings_count_and_long_words_take_several_tokens(lm, tree):
    node = tree.root('a dog'); base = Tok()('<|endoftext|>a dog')['input_ids']
    p = lambda ids: sum(direct(lm, tree, base + ids)[-len(ids):])
    tree.prepare([(node, 'THE', True), (node, "CATS'T", True)])
    assert tree.word(node, 'THE')[0] == pytest.approx(np.logaddexp(p([VOCAB.index(' the')]), p([VOCAB.index(' The')])), abs=1e-3)
    ways = [Tok()(' ' + w)['input_ids'] for w in ("cats't", "Cats't")]        # the spelling that starts better is followed
    way = max(ways, key=lambda ids: p(ids[:1])); assert len(way) > 1
    assert tree.word(node, "CATS'T")[0] == pytest.approx(p(way), abs=1e-3)


def test_the_estimate_never_rises_and_never_undercuts_the_word(tree):
    node = tree.root('the cat')
    for w in ('CATS', 'DOG', 'THE', 'IN'):
        est = [tree.prefix(node, w[:k]) for k in range(1, len(w) + 1)]
        tree.prepare([(node, w, False)])
        assert all(a >= b - 1e-5 for a, b in zip(est, est[1:])) and est[-1] >= tree.word(node, w)[0] - 1e-5
        if '▁' + w in PIECES: assert tree.start[node][PIECES.index('▁' + w)] == pytest.approx(tree.prefix(node, w), abs=1e-3)


def test_shared_words_are_read_once_and_rewind_forgets(tree):
    node = tree.root('the dog'); m = tree.mark()
    tree.prepare([(node, 'ON', True)] * 5); n = tree.n; a = tree.word(node, 'ON')
    tree.prepare([(node, 'ON', True)])
    assert n == m + 1 == tree.n
    tree.rewind(m); assert tree.n == m and tree.cache.get_seq_length() == m
    tree.prepare([(node, 'IN', True), (node, 'ON', True)])
    assert tree.word(node, 'ON')[0] == pytest.approx(a[0], abs=1e-5)


def test_a_whole_sentence_read_ahead_scores_the_same(tree):
    a, b = tree.root('the dog'), tree.root(''); m = tree.mark(); ws = "THE CATS'T ON I DOG".split()
    slow = [tree.sentence(k, ws) for k in (a, b)]; tree.rewind(m)
    n = tree.n_forward; tree.prefetch([a, b], [ws, ws[:2]]); assert tree.n_forward == n + 1
    assert [tree.sentence(k, ws) for k in (a, b)] == pytest.approx(slow, abs=1e-3)


def test_words_nobody_can_spell_do_not_stop_the_search(tree):
    node = tree.root('the')
    tree.prepare([(node, 'É', True)]); assert tree.word(node, 'É') == (LOG0, node)
    assert tree.prefix(node, 'É') == LOG0


def run(tree, words, **kw):
    f = Fusion(tree, PIECES, tree.root('the cats.'), tree.root(''), **kw); st, tot = f.start(), None
    for p in words + ['<eos>']:
        (tot,), new = f.step([st], [(0, PIECES.index(p), 0.0)]); st = new(0)
    return tot, st, f


def test_a_sentence_total_is_the_weighted_difference(tree):
    tot, (nc, np_, a, b, n, pend), f = run(tree, ['▁THE', '▁CA', 'TS', '▁I', 'N'], w_ctx=0.7, w_plain=-0.5, w_word=0.1)
    assert (n, pend) == (3, None)
    assert tot == pytest.approx(0.7 * (a + tree.ends[nc]) - 0.5 * (b + tree.ends[np_]) + 0.3, abs=1e-5)
    whole, st2, _ = run(tree, ['▁THE', '▁CAT', 'S', '▁I', 'N'], w_ctx=0.7, w_plain=-0.5, w_word=0.1)
    assert whole == pytest.approx(tot, abs=1e-4)             # how the lip pieces cut a word does not matter


# ---- inside hush/beam.py, with its tests' tiny lip models (40 pieces)
WORDS = (['<blank>'] + ['▁' + a + b for a in 'ABCDEFGHIJ' for b in 'XY'] + list('CATSDOGNIEHLMPRUVW'))[:39] + ['<eos>']


class Likes:
    """Stands for WordTree: node 0 (the context) finds one word likely, node 1 (the neutral text) none."""
    ends = {0: 0.0, 1: 0.0}
    def __init__(self, word): self.w = word; self.start = {0: np.full(40, -0.5), 1: np.full(40, -0.5)}
    def prepare(self, wants): pass
    def word(self, node, w): return (-1.0 if node == 0 and w.startswith(self.w) else -6.0), node
    def prefix(self, node, s): return -0.5


def lines(hyps): return [(h.yseq.tolist(), round(h.score, 3)) for h in hyps]


@pytest.mark.parametrize('seed', range(3))
def test_zero_weights_leave_the_search_alone(seed):
    bs, x = setup(seed); fast = FastBeamSearch(bs)
    f = Fusion(Likes('BX'), WORDS, 0, 1, w_ctx=0.0, w_plain=0.0, K=60)
    a, b = lines(fast(x, 5, prune=False, parallel=False)), lines(fast(x, 5, parallel=False, fusion=f))
    assert [t for t, s in a if s > -1e6][:5] == [t for t, s in b if s > -1e6][:5]
    assert lines(fast(x, 5, prune=False, parallel=False)) == a      # and nothing of it stays behind


def test_a_word_the_context_likes_rises_and_its_score_is_accounted_for():
    bs, x = setup(1); fast = FastBeamSearch(bs); plain = fast(x, 5, prune=False, parallel=False)
    has = lambda h: any(t in (WORDS.index('▁BX'),) for t in h.yseq.tolist())
    out = fast(x, 5, parallel=False, fusion=Fusion(Likes('BX'), WORDS, 0, 1, w_ctx=4.0, w_plain=-4.0, K=60))
    assert has(out[0]) and sum(map(has, out[:5])) > sum(map(has, plain[:5]))
    for h in out[:5]:
        assert h.score == pytest.approx(sum(bs.weights[k] * v for k, v in h.scores.items() if k != 'context') + h.scores['context'], abs=1e-3)


def test_a_network_without_weight_is_not_run():
    bs, x = setup(2); bs.weights['length_bonus'] = 0.0      # as in the app: a weight without a scorer
    f = Fusion(Likes('BX'), WORDS, 0, 1, w_ctx=0.0, w_plain=0.0, K=60, weights={'lm': 0.0})
    out = FastBeamSearch(bs)(x, 5, parallel=False, fusion=f)
    bs.weights['lm'] = 0.0
    ref = FastBeamSearch(bs)(x, 5, prune=False, parallel=False)
    assert lines(out)[:3] == lines(ref)[:3] and 'lm' not in out[0].scores


def test_the_reader_reads_a_context_once(lm):
    bs, x = setup(1)
    with torch.no_grad():
        for d in (bs.scorers['decoder'], bs.scorers['decoder2'].dec): d.output_layer.bias[-1] += 8     # sentences that end by themselves
    rec = argparse.Namespace(fast_search=True, device='cpu', beam_search=bs, token_list=WORDS)
    r = ContextReader(lm, Tok(), rec, min_gain=None, weights={'lm': 0.1})
    assert r.fusion('') is None and r.fusion(None) is None
    fast = FastBeamSearch(bs); out = [lines(fast(x, 5, fusion=r.fusion('the dog on the cat')))[:3] for _ in range(2)]
    assert out[0] == out[1]
    n = r.tree.n_forward; f = r.fusion('the dog on the cat'); assert r.tree.n_forward == n
    best = next(h for h in fast(x, 5, fusion=f) if len(h.yseq) < 32)     # not one cut off by the end of the video
    a, node = 0.0, f.ctx
    for w in ''.join(WORDS[t] for t in best.yseq.tolist()[1:-1]).replace('▁', ' ').split():
        r.tree.prepare([(node, w, True)]); lp, node = r.tree.word(node, w); a += lp
    assert best.context[2] == pytest.approx(a, abs=1e-3)
    rec.device = 'cuda'
    with pytest.raises(RuntimeError): ContextReader(lm, Tok(), rec)


def test_only_a_context_that_explains_the_first_guess_is_used(lm):
    t = WordTree(lm, Tok(), WORDS); a, b = t.root('the dog on the cat'), t.root('')
    ws = 'AX BY'.split(); gain = (t.sentence(a, ws) - t.sentence(b, ws)) / 2
    f = lambda m: Fusion(t, WORDS, a, b, min_gain=m and (m, 99))
    assert f(gain - 0.01).fits('AX BY') and not f(gain + 0.01).fits('AX BY') and not f(-99).fits('') and f(None).fits('')


def test_recognizer_searches_again_only_if_the_context_fits():
    from hush.recognizer import Recognizer
    bs, x = setup(1); rec = object.__new__(Recognizer)
    rec.beam_search, rec.device, rec.token_list, rec.voting = bs, 'cpu', WORDS, False
    plain = rec.decode(x, 5); f = Fusion(Likes('BX'), WORDS, 0, 1, w_ctx=4.0, w_plain=-4.0, K=60); seen = []
    f.fits = lambda t, sure: seen.append(t) or False
    rec.fusion = f; assert rec.decode(x, 5) == plain and seen == [plain[0]['text']]
    f.fits = lambda t, sure: True
    assert 'BX' in rec.decode(x, 5)[0]['text'].split() and 'context' in rec.decode(x, 5)[0]['scores']
    def broken(*a): raise RuntimeError('out of memory')
    f.step = broken; assert rec.decode(x, 5) == plain


def test_a_search_with_context_that_takes_too_long_is_stopped():
    import time
    from hush.recognizer import Recognizer
    bs, x = setup(1); rec = object.__new__(Recognizer)
    rec.beam_search, rec.device, rec.token_list, rec.voting = bs, 'cpu', WORDS, False
    plain = rec.decode(x, 5); steps = []
    def fusion(**kw):
        f = Fusion(Likes('BX'), WORDS, 0, 1, w_ctx=4.0, w_plain=-4.0, K=60, **kw); step = f.step; steps.clear()
        def slow(*a): out = step(*a); steps.append(1); time.sleep(0.05); return out
        f.step = slow; return f
    rec.fusion = fusion(); late = rec.decode(x, 5); n = len(steps)
    assert n > 8 and late != plain and 'context stopped' not in rec.timing
    rec.fusion = fusion(seconds=0.12); t = time.perf_counter()
    assert rec.decode(x, 5) == plain and 1 <= len(steps) <= 3 and rec.timing['context stopped'] == 0.12
    rec.fusion = fusion(seconds=600); assert rec.decode(x, 5) == late      # a search in time is the same search, also after one was stopped


def test_no_time_left_after_the_gate_means_no_second_search(tree):
    f = Fusion(tree, PIECES, tree.root('the cats.'), tree.root(''), min_gain=(-99, -99), seconds=60)
    assert f.fits('THE CAT')
    f.seconds = 0; assert not f.fits('THE CAT')


def test_a_sure_first_guess_needs_no_second_search(lm):
    bs, _ = setup(1); rec = argparse.Namespace(fast_search=True, device='cpu', beam_search=bs, token_list=WORDS)
    r = ContextReader(lm, Tok(), rec, min_gain=(-99, -99), sure=-0.2); t = 'the dog on the cat'
    f = r.fusion(t); n = r.tree.n_forward
    assert not f.fits('AX BY', -0.1) and f.gain is None and r.tree.n_forward == n        # the LLM is not even asked
    f2 = r.fusion(t + ' ax by'); gain, words = f2.earlier[0]                             # asked later, while nobody waits
    assert words == 2 and np.isfinite(gain) and f2.fits('AX BY', -0.5) and f2.fits('AX BY')


def test_the_llm_gets_every_core_while_the_lip_models_share_them():
    before = torch.get_num_threads(); torch.set_num_threads(3)
    try:
        bs, x = setup(1); fast = FastBeamSearch(bs); f = Fusion(Likes('BX'), WORDS, 0, 1, w_ctx=4.0, w_plain=-4.0, K=60); step, seen = f.step, []
        f.step = lambda *a: seen.append(torch.get_num_threads()) or step(*a)
        fast(x, 5, fusion=f); assert seen and set(seen) == {3} and torch.get_num_threads() == 3
        def broken(*a): raise RuntimeError('out of memory')
        f.step = broken
        with pytest.raises(RuntimeError): fast(x, 5, fusion=f)
        assert torch.get_num_threads() == 3
    finally: torch.set_num_threads(before)


def test_a_smaller_beam_with_context():
    bs, x = setup(1); fast = FastBeamSearch(bs); widest = []
    f = Fusion(Likes('BX'), WORDS, 0, 1, w_ctx=4.0, w_plain=-4.0, K=60, beam=3); step = f.step
    f.step = lambda st, c: widest.append(len(st)) or step(st, c)
    assert fast(x, 5, parallel=False, fusion=f) and max(widest) == 3


def test_a_tree_whose_call_failed_half_way_can_be_rewound(tree):
    node = tree.root('the dog'); m = tree.mark(); tree.prepare([(node, 'ON', True)]); a = tree.word(node, 'ON'); tree.rewind(m)
    tree.prepare([(node, 'IN', True)]); tree.n = m                # the cache grew, the count did not
    tree.rewind(m); assert tree.cache.get_seq_length() == m
    tree.prepare([(node, 'ON', True)]); assert tree.word(node, 'ON')[0] == pytest.approx(a[0], abs=1e-5)


def test_depth_does_not_cut_a_search_with_context():
    bs, x = setup(1); fast = FastBeamSearch(bs); mk = lambda: Fusion(Likes('BX'), WORDS, 0, 1, w_ctx=4.0, w_plain=-4.0, K=60)
    a = lines(fast(x, 5, parallel=False, fusion=mk())); fast.depth = 1.0
    assert lines(fast(x, 5, parallel=False, fusion=mk())) == a


def test_reading_on_after_a_word_fix_never_uses_the_context():
    from hush.recognizer import Recognizer
    from hush.refix import PrefixReader
    bs, x = setup(1); rec = object.__new__(Recognizer)
    rec.beam_search, rec.device, rec.token_list, rec.voting = bs, 'cpu', WORDS, False
    plain = [h['text'] for h in PrefixReader(rec).read(x, [WORDS.index('▁AX')], 5)]
    f = rec.fusion = Fusion(Likes('BX'), WORDS, 0, 1, w_ctx=4.0, w_plain=-4.0, K=60, weights={'lm': 0.0}); f.fits = lambda t, sure: True
    rec.decode(x, 5)
    assert [h['text'] for h in PrefixReader(rec).read(x, [WORDS.index('▁AX')], 5)] == plain and plain


def test_earlier_sentences_of_the_same_text_have_a_say(lm):
    bs, _ = setup(1); rec = argparse.Namespace(fast_search=True, device='cpu', beam_search=bs, token_list=WORDS)
    r = ContextReader(lm, Tok(), rec, min_gain=(0.5, 0.1)); t = 'the dog on the cat'
    f = r.fusion(t); assert f.earlier == (); f.fits('AX BY'); f.gain = (9.0, 2)
    assert r.fusion(t).earlier == ()                                    # read once more: not evidence twice
    f = r.fusion(t); f.gain = (9.0, 2)
    f = r.fusion(t + ' ax by'); assert f.earlier == ((9.0, 2),)         # the text went on
    assert f.fits('AX BY') == (f.gain[0] + 9.0 > 0.5 * 4)
    f.earlier = ((0.5, 2), (0.5, 2)); assert f.fits('AX BY') == (f.gain[0] + 1.0 > 0.1 * 6)        # two before it: enough is less
    assert r.fusion('i sat i sat i sat').earlier == ()                  # another text
    for k in range(9): f = r.fusion(t + ' on' * k); f.gain = (1.0, k)
    assert r.fusion(t + ' on' * 9).earlier == tuple((1.0, k) for k in (5, 6, 7, 8))
