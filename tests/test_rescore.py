"""Whole-sentence scoring, sentence building and re-reading after a fix (hush/rescore.py, lattice.py, refix.py), on tiny
random models: seconds, no downloads."""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from hush.lattice import regions, splice, to_words, LookAlikes, visemes, Builder

UNITS = ['<blank>', '▁A', '▁B', '▁C', 'D', 'E', '▁F', '<eos>']


def tiny_rec(two=True, beam=6):
    """A recognizer without encoders: random decoders, CTC layers and language model, and the real beam search."""
    from espnet.nets.pytorch_backend.transformer.decoder import Decoder
    from espnet.nets.pytorch_backend.ctc import CTC
    from espnet.nets.pytorch_backend.lm.transformer import TransformerLM
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.scorers.ctc import CTCPrefixScorer
    from hush.ensemble import OwnInputCTC, OwnInputDecoder
    from hush.fast import speed_up
    torch.manual_seed(1); V = len(UNITS); eos = V - 1

    def model():
        m = torch.nn.Module(); m.decoder = Decoder(V, 16, 2, 16, 1, 0.0, 0.0); m.ctc = CTC(V, 16, 0.0, reduce=False); m.eos = eos
        return speed_up(m.eval())
    lm = TransformerLM(V, argparse.Namespace(pos_enc='none', embed_unit=8, att_unit=16, head=2, unit=16, layer=1, dropout_rate=0.0)).eval()
    rec = argparse.Namespace(token_list=UNITS, model=model(), model2=model(), second_weight=0.5, voting=two, cfg=dict(ctc_weight=0.1, lm_weight=0.3))
    rec.tokens_to_text = lambda y: ''.join(UNITS[i] for i in y[1:] if UNITS[i] not in ('<eos>', '<blank>')).replace('▁', ' ').strip()
    d2, c2 = OwnInputDecoder(rec.model2.decoder), OwnInputCTC(rec.model2.ctc, eos)
    s = dict(decoder=rec.model.decoder, ctc=CTCPrefixScorer(rec.model.ctc, eos), lm=lm); w = dict(decoder=0.9, ctc=0.1, lm=0.3)
    if two: s.update(decoder2=d2, ctc2=c2); w = dict(decoder=0.45, decoder2=0.45, ctc=0.05, ctc2=0.05, lm=0.3)
    rec.beam_search = BatchBeamSearch(beam_size=beam, vocab_size=V, weights=w, scorers=s, sos=eos, eos=eos, token_list=UNITS, pre_beam_score_key='full').eval()

    def second(x): d2.x = x; c2.x = x
    rec._set_second = second
    enc = (torch.randn(9, 16), torch.randn(9, 16))
    return rec, (enc if two else enc[0])


@pytest.mark.parametrize('two', [True, False])
def test_scores_equal_the_beam_search(two):
    from hush.rescore import SentenceScorer
    from hush.refix import PrefixReader
    rec, enc = tiny_rec(two)
    hyps = PrefixReader(rec).read(enc, [], nbest=30)
    sc = SentenceScorer(rec); sc.set_input(enc)
    hyps = [h for h in hyps if 0 < len(h['toks']) < 9]
    assert len(hyps) >= 2
    for h, s in zip(hyps, sc.score([h['toks'] for h in hyps])):
        assert abs(sc.total(s) - h['score']) < 1e-3
        assert len(s['d1']) == len(h['toks']) + 1


def test_reading_again_keeps_the_settled_words():
    from hush.refix import PrefixReader
    rec, enc = tiny_rec(); r = PrefixReader(rec); prefix = [3, 4, 2]          # CD B
    free, held = r.read(enc, []), r.read(enc, prefix)
    assert held and all(h['toks'][:3] == prefix and h['text'].split()[:2] == ['CD', 'B'] for h in held)   # B does not grow into BD
    assert len({h['text'] for h in held}) == len(held) and held == sorted(held, key=lambda h: -h['score'])
    assert [h['text'] for h in r.read(enc, [])] == [h['text'] for h in free]   # nothing left over from the last call
    plain = sorted({round(float(h.score), 3) for h in rec.beam_search(enc[0])}, reverse=True)
    assert abs(plain[0] - free[0]['score']) < 1e-3                             # no settled words: the ordinary search


def test_regions_and_splice():
    a, b = 'a b c d'.split(), 'a x y d'.split()
    assert regions(a, b) == [(1, 3, ('x', 'y'))]
    assert regions('a b'.split(), 'z a b'.split()) == [(0, 0, ('z',))]
    assert regions('a b c'.split(), 'a c'.split()) == [(1, 2, ())]
    assert regions(a, a) == []
    for q in ('a c', 'x a b', 'b c d e', 'q'):
        r = regions(tuple(a), q.split()); s = tuple(a)
        for i, j, new in reversed(r): s = splice(s, i, j, new)
        assert list(s) == q.split()
    assert to_words([1, 4, 2], [t.startswith('▁') for t in UNITS]) == ((1, 4), (2,))


def test_lookalikes():
    pr = dict(PAT='P AE1 T', BAT='B AE1 T', MAN='M AE1 N', FISH='F IH1 SH')
    L = LookAlikes({w: [visemes(p.split())] for w, p in pr.items()}, dict(BAT=5.0, MAN=6.0, FISH=6.0, PAT=4.0))
    assert set(L.near('PAT')) == {'BAT', 'MAN'} and L.near('PAT')[0] == 'MAN'   # same lips, the commoner word first
    assert L.near('UNKNOWN') == []


def test_builder_never_ends_below_the_beam():
    from hush.rescore import SentenceScorer
    from hush.refix import PrefixReader
    rec, enc = tiny_rec(beam=2); starts = [t.startswith('▁') for t in UNITS]
    hyps = [h for h in PrefixReader(rec).read(enc, []) if h['toks']]
    sc = SentenceScorer(rec); sc.set_input(enc)
    B = Builder(sc, starts, None, lambda w: ''.join(UNITS[t] for t in w).strip('▁'), rounds=3, per_round=20)
    B.start([h['toks'] for h in hyps]); first = max(e['total'] for e in B.pool.values()); out = B.run()
    assert out[0]['total'] >= first and len({e['text'] for e in out}) == len(out)
