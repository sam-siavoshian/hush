"""The same sentence mouthed again: noticing it (hush/retake.py), --repeats in the app, and the study's decoders
(eval/r6_retake_joint.py). No model files needed."""
import os, sys, threading, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import torch
from espnet.nets.batch_beam_search import BatchBeamSearch
from espnet.nets.pytorch_backend.ctc import CTC
from espnet.nets.pytorch_backend.transformer.decoder import Decoder
from espnet.nets.scorers.ctc import CTCPrefixScorer
from hush import app, cursor
from hush import retake as repeats
from eval import r6_retake_joint as retake

V, D = 12, 16


def small_rec():
    """A Recognizer's parts in miniature: one model (decoder and CTC), random weights, no language model."""
    torch.manual_seed(3)
    dec = Decoder(V, attention_dim=D, attention_heads=2, linear_units=32, num_blocks=1, dropout_rate=0.0, positional_dropout_rate=0.0).eval()
    m = types.SimpleNamespace(decoder=dec, ctc=CTC(V, D, 0.0).eval(), eos=V - 1)
    rec = types.SimpleNamespace(model=m, voting=False, second_weight=0.5, token_list=['<blank>'] + [f'▁W{i}' for i in range(1, V - 1)] + ['<eos>'],
                                cfg=dict(beam=4, ctc_weight=0.1, lm_weight=0.3, penalty=0.0))
    rec.tokens_to_text = lambda y: ' '.join(rec.token_list[i][1:] for i in y[1:] if i not in (0, V - 1))
    rec.beam_search = BatchBeamSearch(beam_size=4, vocab_size=V, weights=dict(decoder=0.9, ctc=0.1), sos=V - 1, eos=V - 1,
                                      scorers=dict(decoder=dec, ctc=CTCPrefixScorer(m.ctc, V - 1)), token_list=rec.token_list, pre_beam_score_key='full').eval()
    return rec


def test_the_same_take_twice_reads_like_one_take():
    rec = small_rec(); e = torch.randn(9, D)
    with torch.no_grad(): one = rec.beam_search(e)
    two = retake.decode(rec, [e, e])
    assert two[0]['text'] == rec.tokens_to_text(one[0].yseq.tolist())
    assert abs(two[0]['score'] - float(one[0].score)) < 1e-4


def test_takes_of_different_lengths_and_weights():
    rec = small_rec(); a, b = torch.randn(9, D), torch.randn(14, D)
    ab, ba = retake.decode(rec, [a, b]), retake.decode(rec, [b, a])
    assert ab[0]['text'] == ba[0]['text'] and abs(ab[0]['score'] - ba[0]['score']) < 1e-4   # order does not matter
    only_a = retake.decode(rec, [a, b], take_weights=[1.0, 1e-9]); one = retake.decode(rec, [a])
    assert only_a[0]['text'] == one[0]['text']
    assert abs(ab[0]['scores']['decoder'] - sum(ab[0]['takes']) / 2) < 1e-4                  # the confidence's scale


def test_scoring_a_text_agrees_with_the_search():
    rec = small_rec(); e = torch.randn(9, D); h = retake.decode(rec, [e])[0]
    toks = [rec.token_list.index('▁' + w) for w in h['text'].split()]
    if len(toks) == h['ntok']:
        assert abs(retake.score(rec, [toks, toks[:1]], e)[0] - h['score']) < 1e-3


def own_list(rec, e):
    """What Recognizer.decode returns for one take."""
    out = []
    with torch.no_grad():
        for h in rec.beam_search(e):
            t = rec.tokens_to_text(h.yseq.tolist())
            if t not in [x['text'] for x in out]:
                out.append(dict(text=t, score=float(h.score), scores={k: float(v) for k, v in h.scores.items()}, ntok=len(h.yseq) - 2,
                                toks=[i for i in h.yseq[1:].tolist() if i != V - 1]))
    return out


def test_pooled_lists_mean_score_of_every_text():
    rec = small_rec(); a, b = torch.randn(9, D), torch.randn(14, D); A, B = own_list(rec, a), own_list(rec, b)
    got = retake.pool(rec, [(a, A), (b, B)], nbest=50)
    assert {h['text'] for h in got} == {h['text'] for h in A[:20] + B[:20] if h['toks']}
    for h in got:
        want = 0.5 * (retake.score(rec, [h['toks']], a)[0] + retake.score(rec, [h['toks']], b)[0])
        assert abs(h['score'] - want) < 1e-3
    assert [h['score'] for h in got] == sorted((h['score'] for h in got), reverse=True)
    same = retake.pool(rec, [(a, A), (a, A)])
    assert same[0]['text'] == A[0]['text'] and abs(same[0]['score'] - retake.score(rec, [A[0]['toks']], a)[0]) < 1e-3


def same_list(rec, e):
    return [dict(text=h['text'], toks=h['toks']) for h in own_list(rec, e) if h['toks'] and len(h['toks']) < len(e)]


class LipsOnly:
    """hush.rescore.SentenceScorer's part that alike() uses, on the small model."""
    weights = dict(d1=0.9, c1=0.1, lm=0.3)
    def __init__(self, rec): self.rec, LipsOnly.inputs = rec, []
    def set_input(self, enc): self.enc = enc; LipsOnly.inputs.append(enc)
    def score(self, toks): return [dict(lips=x, lm=-99.0) for x in retake.score(self.rec, toks, self.enc)]
    def total(self, s, w): assert w['lm'] == 0; return s['lips']


def test_alike(monkeypatch):
    monkeypatch.setattr(repeats, 'SentenceScorer', LipsOnly)
    rec = small_rec(); a, b = torch.randn(9, D), 4 * torch.randn(14, D); A, B = same_list(rec, a), same_list(rec, b)
    assert abs(repeats.alike(rec, (a, A), (a, A))) < 1e-6                     # the same take
    x = repeats.alike(rec, (a, A), (b, B)); assert x == repeats.alike(rec, (b, B), (a, A)) and x <= 0
    assert len(LipsOnly.inputs) == 2
    repeats.alike(rec, (a, A), (b, B), enough=0.0); assert len(LipsOnly.inputs) == 1      # enough after one direction
    assert repeats.alike(rec, (a, []), (b, B)) == float('-inf')


class Keys:
    """The text field: what was typed, and the cursor at its end."""
    def __init__(self): self.text = ''
    def type(self, t): self.text += t
    def press(self, k): self.text = self.text[:-1]
    def release(self, k): pass


@pytest.fixture
def again(monkeypatch):
    """again([conf, ...], alike=..., field=...) -> the app after that many takes. Real _process, _type_result and Typist."""
    def go(confs, likeness=0.0, field=lambda keys: keys.text, texts=None, between=lambda h: None, flag=True, version=lambda n: 0):
        h = app.Hush.__new__(app.Hush)
        h.a = types.SimpleNamespace(min_confidence=-0.87, no_preview=False, learn=False, tta=False, keep_history=False, repeats=flag)
        h.lock = threading.Lock(); h.vocab_dirty = False; h.train = h.rescorer = h.ollama = h.pending = h.last = None
        h.history = []; h.key_down = False; h.said = []; h.say = lambda m, s=0: h.said.append(m); h.stages = []
        t = h.typist = app.Typist.__new__(app.Typist); t.copy_only = False; t.last_len = 0; t.kb = Keys(); t.Key = types.SimpleNamespace(backspace=8)
        texts = texts or [f'READING {i}' for i in range(1, 9)]

        class Rec:
            n = 0; weights_version = 0
            def __call__(self, crops, nbest=10, tta=False, **kw):
                Rec.n += 1; self.weights_version = version(Rec.n); self.last_enc = f'take{Rec.n}'
                return [dict(text=t, score=-i, scores=dict(decoder=confs[Rec.n - 1] * 4), ntok=3, toks=[1]) for i, t in enumerate((texts[Rec.n - 1], 'ELSE'))]
        h.rec = Rec(); h._crops = lambda frames: (np.zeros((40, 96, 96), np.uint8), [None] * 40)
        monkeypatch.setattr(app.quality, 'read_spans', lambda lms: [(0, len(lms))])
        monkeypatch.setattr(repeats, 'alike', lambda rec, a, b, enough=0: likeness)
        monkeypatch.setattr(cursor, 'text_before_cursor', lambda *a: field(t.kb))
        for i in range(len(confs)):
            if i: between(h)
            h._process([0])
        return h
    return go


def test_a_surer_repeat_replaces_the_typed_sentence(again):
    h = again([-0.5, -0.2])
    assert h.typist.kb.text == 'Reading 2. ' and h.history == ['Reading 2.'] and h.last['alts'][0] == 'Reading 1.'


def test_a_less_sure_repeat_changes_nothing_typed_and_is_offered(again):
    h = again([-0.2, -0.5])
    assert h.typist.kb.text == 'Reading 1. ' and h.last['text'] == 'Reading 1.' and h.last['alts'][0] == 'Reading 2.'


@pytest.mark.parametrize('field', [lambda k: None, lambda k: k.text + 'typed by hand', lambda k: 'another document'])
def test_typed_text_is_never_deleted_unless_it_stands_before_the_cursor(again, field):
    h = again([-0.5, -0.2], field=field)
    assert h.typist.kb.text == 'Reading 1. ' and h.last['alts'][0] == 'Reading 2.' and 'new reading' in h.said[-1]


def test_a_new_sentence_is_typed_as_before(again):
    assert again([-0.5, -0.2], likeness=-3.0).typist.kb.text == 'Reading 1. Reading 2. '
    assert again([-0.5, -0.2], flag=False).typist.kb.text == 'Reading 1. Reading 2. '


def test_a_repeat_of_a_waiting_sentence_is_typed_once_sure(again):
    h = again([-2.0, -0.2]); assert h.pending is None and h.typist.kb.text == 'Reading 2. ' and h.last['alts'][0] == 'Reading 1.'
    h = again([-2.0, -1.5]); assert h.pending['text'] == 'Reading 2.' and h.typist.kb.text == ''


def test_no_repeat_after_a_correction_a_pause_or_other_weights(again):
    both = 'Reading 1. Reading 2. '
    assert again([-0.5, -0.2], between=lambda h: h.last.update(at=h.last['at'] - 999)).typist.kb.text == both
    assert again([-0.5, -0.2], version=lambda n: n).typist.kb.text == both
    assert again([-0.5, -0.2], between=lambda h: h.choose_alternative(0)).typist.kb.text == 'Else. Reading 2. '


def test_the_same_reading_twice_is_typed_once(again):
    h = again([-0.5, -0.2], texts=['SAME', 'SAME']); assert h.typist.kb.text == 'Same. ' and 'read the same' in h.said[-1]


def test_a_third_take_is_compared_with_the_kept_reading(again):
    h = again([-0.5, -0.2, -0.4]); assert h.typist.kb.text == 'Reading 2. ' and h.last['alts'] == ['Reading 3.', 'Reading 1.', 'Else.']
