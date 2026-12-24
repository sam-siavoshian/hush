"""A sentence cut in two by a pause (hush/joining.py), --join-pauses in the app. No model files needed."""
import os, sys, threading, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from hush import app, cursor, joining


class Keys:
    """The text field: what was typed, and the cursor at its end."""
    def __init__(self): self.text = ''
    def type(self, t): self.text += t
    def press(self, k): self.text = self.text[:-1]
    def release(self, k): pass


A, B, J = ('I THINK', -5.0), ('SEEN THIS BEFORE', -6.0), ('I THINK I SAW THIS BEFORE', -4.0)
BOTH = 'I think. Seen this before. '


@pytest.fixture
def takes(monkeypatch):
    """The app after takes A and B with a rest of `gap` seconds between their videos. Real _process, _type_result, Typist."""
    def go(end=-6.0, joint=J, gap=1.0, flag=True, field=lambda k: k.text, between=lambda h: None, conf=-0.2, during=lambda h: None, n=40, third=None):
        h = app.Hush.__new__(app.Hush)
        h.a = types.SimpleNamespace(min_confidence=-0.87, no_preview=False, learn=False, tta=False, keep_history=False, join_pauses=flag)
        h.lock = threading.Lock(); h.vocab_dirty = False; h.train = h.rescorer = h.ollama = h.pending = h.last = None
        h.history = []; h.key_down = False; h.say = lambda m, s=0: None; h.stages = []; h.reads = []
        t = h.typist = app.Typist.__new__(app.Typist); t.copy_only = False; t.last_len = 0; t.kb = Keys(); t.Key = types.SimpleNamespace(backspace=8)

        class Rec:
            weights_version = 0; last_enc = None
            def __call__(self, crops, nbest=10, tta=False, **kw):
                h.reads.append(len(crops)); whole = len(crops) > n
                if whole: during(h)
                text, score = joint if whole else (A, B, third)[len([r for r in h.reads if r == n]) - 1]
                return [dict(text=x, score=score - i, scores=dict(decoder=(conf if whole else -0.2) * 4), ntok=3, toks=[1]) for i, x in enumerate((text, 'ELSE'))]
        h.rec = Rec(); h._crops = lambda frames: (np.zeros((n, 96, 96), np.uint8), [None] * n)
        monkeypatch.setattr(app.quality, 'read_spans', lambda lms: [(0, len(lms))])
        monkeypatch.setattr(joining, 'end_logp', lambda rec, toks: end)
        monkeypatch.setattr(cursor, 'text_before_cursor', lambda *a: field(t.kb))
        t0 = 0.0
        for i in range(3 if third else 2):
            if i: between(h)
            h._process([(t0, None), (t0 + n / 25, None)]); t0 += n / 25 + gap
        return h
    return go


def test_a_sentence_cut_by_a_pause_becomes_one(takes):
    h = takes(); assert h.typist.kb.text == 'I think I saw this before. ' and h.history == ['I think I saw this before.'] and h.reads == [40, 40, 73]
    assert h.last['text'] == h.history[0] and len(h.last['crops']) == 73
    h.choose_alternative(0); assert h.typist.kb.text == 'Else. '    # the keys act on the whole sentence


@pytest.mark.parametrize('kw', [dict(end=-1.0), dict(gap=2.5), dict(flag=False), dict(n=130), dict(field=lambda k: None),
                                dict(field=lambda k: k.text + 'typed by hand'), dict(between=lambda h: h.last.update(fix=1))])
def test_otherwise_no_second_reading_and_both_are_typed(takes, kw):
    h = takes(**kw); assert h.typist.kb.text == BOTH and h.reads == [kw.get('n', 40)] * 2


@pytest.mark.parametrize('kw', [dict(joint=('SOMETHING ELSE', -8.0)), dict(joint=('', 0.0)), dict(conf=-2.0)])
def test_a_joint_reading_that_is_not_clearly_better_is_not_used(takes, kw):
    h = takes(**kw); assert h.typist.kb.text == BOTH and len(h.reads) == 3


def test_text_typed_during_the_joint_reading_is_not_deleted(takes):
    h = takes(during=lambda h: h.typist.kb.type('mine ')); assert h.typist.kb.text == 'I think. mine Seen this before. '


def test_a_failing_check_loses_nothing(takes):
    def boom(h): raise RuntimeError
    assert takes(during=boom).typist.kb.text == BOTH


def test_a_joined_sentence_is_not_joined_again(takes):
    assert takes(third=('NEW ONE', -5.0)).typist.kb.text == 'I think I saw this before. New one. '


def test_end_probability_agrees_with_the_language_models_own_step():
    import torch
    from espnet.nets.pytorch_backend.lm.transformer import TransformerLM
    from argparse import Namespace
    torch.manual_seed(1)
    try: lm = TransformerLM(9, Namespace(layer=1, unit=16, att_unit=8, embed_unit=8, head=2, dropout_rate=0.0, pos_enc='none', att_dropout_rate=0.0, tie_weights=False)).eval()
    except TypeError as e: pytest.skip(str(e))
    rec = types.SimpleNamespace(beam_search=types.SimpleNamespace(scorers=dict(lm=lm)), token_list=list(range(9)))
    y, st = [8, 3, 5], None
    with torch.no_grad():
        for i in range(1, 4): p, st = lm.score(torch.tensor(y[:i]), st, None)
    assert abs(joining.end_logp(rec, [3, 5]) - float(torch.log_softmax(p, -1)[8])) < 1e-5
    small = torch.ao.quantization.quantize_dynamic(lm, {torch.nn.Linear}, dtype=torch.qint8); rec.beam_search.scorers['lm'] = small   # as on a CPU
    assert np.isfinite(joining.end_logp(rec, [3, 5]))
