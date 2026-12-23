"""Two takes of a sentence read together (hush/retake.py), and the a key in the app. No model files needed."""
import os, sys, threading, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import torch
from espnet.nets.batch_beam_search import BatchBeamSearch
from espnet.nets.pytorch_backend.ctc import CTC
from espnet.nets.pytorch_backend.transformer.decoder import Decoder
from espnet.nets.scorers.ctc import CTCPrefixScorer
from hush import app, retake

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


def test_alike_is_zero_for_the_same_take_and_lower_for_another():
    rec = small_rec(); a, b = torch.randn(9, D), 4 * torch.randn(14, D); A, B = own_list(rec, a), own_list(rec, b)
    assert abs(retake.alike(rec, (a, A), (a, A))) < 1e-6
    assert retake.alike(rec, (a, A), (b, B)) == retake.alike(rec, (b, B), (a, A)) <= 0
    assert retake.alike(rec, (a, []), (b, B)) == float('-inf')


class FakeTypist:
    def __init__(self): self.text = ''
    def type(self, t): self.text += t
    def replace_tail(self, old, new):
        assert self.text.endswith(old); self.text = self.text[:len(self.text) - len(old)] + new


MP = [None]


@pytest.fixture(autouse=True)
def _patches(monkeypatch):
    MP[0] = monkeypatch


def fake_app(conf_first, conf_both):
    """The app's own _process, _recognize and keys, with a stand-in recognizer and no camera."""
    h = app.Hush.__new__(app.Hush)
    h.a = types.SimpleNamespace(min_confidence=-0.87, no_preview=False, learn=False, tta=False, keep_history=False)
    h.lock = threading.Lock(); h.vocab_dirty = False; h.train = h.rescorer = h.ollama = h.pending = h.last = None
    h.history = []; h.key_down = False; h.typist = FakeTypist(); h.said = []; h.say = lambda m, s=0: h.said.append(m)

    class Rec:
        version, n = 0, 0
        def hyps(self, text, conf): return [dict(text=t, score=-i, scores=dict(decoder=conf * 4), ntok=3) for i, t in enumerate((text, 'SOMETHING ELSE'))]
        def __call__(self, crops, nbest=10, tta=False, **kw):
            self.n += 1; self.last_enc = (self.version, f'take{self.n}'); return self.hyps(f'GUESS {self.n}', conf_first)
    h.rec = Rec(); h._crops = lambda frames: (np.zeros((40, 96, 96), np.uint8), [None] * 40)
    def pool(rec, takes, nbest): rec.encs = [e for e, _ in takes]; return rec.hyps('BOTH TAKES', conf_both)
    MP[0].setattr(retake, 'pool', pool)
    app.quality.read_spans, h._undo = (lambda lms: [(0, len(lms))]), app.quality.read_spans
    return h


def take(h):
    f = app.Take([0]); f.again, h.again = h.again, None
    try: h._process(f)
    finally: spans, app.quality.read_spans = app.quality.read_spans, h._undo; app.quality.read_spans = spans


def test_again_replaces_an_unsure_sentence_and_types_it_when_sure():
    h = fake_app(-2.0, -0.2); spans = h._undo
    try:
        take(h); assert h.pending['text'] == 'Guess 1.' and h.typist.text == ''
        h.say_again(); take(h)
        assert h.rec.encs == ['take1', 'take2'] and h.pending is None and h.typist.text == 'Both takes. '
    finally: app.quality.read_spans = spans


def test_again_still_unsure_waits_and_takes_a_third():
    h = fake_app(-2.0, -1.5); spans = h._undo
    try:
        for _ in range(2): take(h) if h.pending is None else (h.say_again(), take(h))
        assert h.pending['text'] == 'Both takes.' and h.typist.text == ''
        h.say_again(); take(h); assert h.rec.encs == ['take1', 'take2', 'take3']
    finally: app.quality.read_spans = spans


def test_again_corrects_a_typed_sentence_and_only_the_next_take_is_a_repeat():
    h = fake_app(-0.2, -0.2); spans = h._undo
    try:
        take(h); assert h.typist.text == 'Guess 1. '
        h.say_again(); take(h); assert h.typist.text == 'Both takes. ' and h.history == ['Both takes.'] and h.last['text'] == 'Both takes.'
        take(h); assert h.typist.text == 'Both takes. Guess 3. '
        h.say_again(); h.say_again(); take(h); assert h.typist.text.endswith('Guess 4. ')      # pressed twice: a new sentence
    finally: app.quality.read_spans = spans


def test_takes_read_by_different_weights_are_not_combined():
    h = fake_app(-0.2, -0.2); spans = h._undo
    try:
        take(h); h.rec.version = 1; h.say_again(); take(h)
        assert not hasattr(h.rec, 'encs') and any('together' in m for m in h.said)
    finally: app.quality.read_spans = spans


@pytest.mark.parametrize('likeness, both', [(-0.5, True), (-5.0, False)])
def test_auto_again_joins_only_a_repeat_of_the_waiting_sentence(likeness, both):
    h = fake_app(-2.0, -0.2); spans = h._undo; h.a.auto_again = True
    MP[0].setattr(retake, 'alike', lambda rec, a, b: likeness)
    try:
        take(h); take(h)
        assert (h.typist.text == 'Both takes. ' and h.pending is None) if both else (h.typist.text == '' and h.pending['text'] == 'Guess 2.')
    finally: app.quality.read_spans = spans
