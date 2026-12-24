"""hush/flare_vote.py: spelling, Hush's score for given sentences, and the vote. No downloads."""
import argparse
import pytest
import torch
from hush.flare_vote import FlareVoter, HushScores, as_hush_writes


def test_spelling():
    assert as_hush_writes('50 of us') == 'FIFTY OF US'
    assert as_hush_writes("it's the 21st of may, 1999") == "IT'S THE TWENTY FIRST OF MAY NINETEEN NINETY NINE"
    assert as_hush_writes('see you tomorrow') == 'SEE YOU TO MORROW'
    assert as_hush_writes('2,500 people in the 1980s') == 'TWO THOUSAND FIVE HUNDRED PEOPLE IN THE NINETEEN EIGHTIES'
    assert as_hush_writes('') == '' and as_hush_writes('12345678901234567890')  # no crash on nonsense


@pytest.fixture(scope='module')
def rec():
    """A tiny random espnet model and beam search with the real word pieces, wide enough to be exact on its own list."""
    import os
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.pytorch_backend.transformer.decoder import Decoder
    from espnet.nets.pytorch_backend.ctc import CTC
    from espnet.nets.scorers.ctc import CTCPrefixScorer
    from hush.bias import VocabularyBias
    from hush.recognizer import ROOT, Recognizer
    torch.manual_seed(1)
    toks = ['<blank>'] + [w.split()[0] for w in open(os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')).read().splitlines()] + ['<eos>']
    n = len(toks); r = Recognizer.__new__(Recognizer)
    m = argparse.Namespace(decoder=Decoder(n, attention_dim=16, attention_heads=2, linear_units=16, num_blocks=1).eval(), ctc=CTC(n, 16, 0.).eval())
    with torch.no_grad():
        m.decoder.output_layer.bias[n - 1] += 7           # it ends its sentences by itself (at the length limit the beam adds an unscored end)
    r.token_list, r.model, r.model2, r.voting = toks, m, None, False
    s = dict(decoder=m.decoder, ctc=CTCPrefixScorer(m.ctc, n - 1), vocab=VocabularyBias(['kubernetes', 'hello'], toks))
    r.beam_search = BatchBeamSearch(beam_size=5, vocab_size=n, weights=dict(decoder=.9, ctc=.1, vocab=1.), scorers=s, sos=n - 1, eos=n - 1, token_list=toks, pre_beam_score_key='full').eval()
    return r


def test_given_sentences_score_like_the_beam(rec):
    enc = torch.randn(9, 16)
    hyps = [h for h in rec.beam_search(enc) if 3 < len(h.yseq) < 10][:4]
    assert len(hyps) >= 2
    judge = HushScores(rec)
    judge.tok = lambda ids: list(ids)                    # score exactly the pieces the beam chose
    ids = [[int(t) for t in h.yseq.tolist()[1:-1]] for h in hyps]
    with torch.no_grad():
        got = judge(enc, ids)
    for h, g in zip(hyps, got):
        assert g['scores']['decoder'] == pytest.approx(float(h.scores['decoder']), abs=1e-3)
        assert g['scores']['vocab'] == pytest.approx(float(h.scores['vocab']), abs=1e-4)


class FakeFlare:
    """Hears 'good morning'; likes it far better than anything else."""
    def score(self, enc, texts): return [-1. if t.lower() == 'good morning' else -40. for t in texts], [1] * len(texts)


def test_vote(rec, monkeypatch):
    v = FlareVoter.__new__(FlareVoter); v.model, v.weight, v.beam, v.keep, v.judge = FakeFlare(), .9, 5, 10, None; v.threads = None
    heard = torch.zeros(1, 30, 4), [('good morning', 2, -1.), ('good 20', 2, -30.)]
    monkeypatch.setattr(HushScores, '__call__', lambda self, enc, texts: [dict(score=-12., scores=dict(decoder=-12.), ntok=3) for _ in texts])
    own = [dict(text='GOOD WARNING', score=-10., scores=dict(decoder=-10.), ntok=3)]
    out = v(rec, torch.zeros(30, 16), own, heard)
    assert [h['text'] for h in out] == ['GOOD MORNING', 'GOOD WARNING', 'GOOD TWENTY']
    assert out[0]['score'] == pytest.approx(-12.9) and out[0]['scores']['flare'] == -1. and out[1]['scores']['decoder'] == -10.
    assert own[0]['score'] == -10.                       # Hush's own list is left as it was


def test_beside_gives_the_same_as_one_after_the_other():
    v = FlareVoter.__new__(FlareVoter); v.threads = None; v.listen = lambda c, f: ('heard', c, torch.get_num_threads())
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4); assert v.beside('crops', None, torch.get_num_threads) == [('heard', 'crops', 2), 2]
        assert torch.get_num_threads() == 4
        torch.set_num_threads(1); assert tuple(v.beside('crops', None, lambda: 'read')) == (('heard', 'crops', 1), 'read')
    finally:
        torch.set_num_threads(before)
