"""Whole-sentence scoring, sentence building and re-reading after a fix (hush/rescore.py, lattice.py, refix.py), on tiny
random models: seconds, no downloads."""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from eval.r6_lattice_words import regions, splice, to_words, LookAlikes, visemes, Builder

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


# ---------- after a word fix (hush/wordnet.py, hush/app.py) ----------
def test_the_rest_after_a_fix():
    from hush.wordnet import rest_after
    H = [('A B C'.split(), -1.0), ('A B D'.split(), -2.0), ('A X'.split(), -3.0)]
    assert rest_after(H, ['A'], ['X']) == ([['X'], ['B', 'C'], ['B', 'D']], [-3.0, -1.0, -2.0])      # what stands stays first
    assert rest_after(H, ['A'], ['Q'], banned={'B'}, old_score=-9.0) == ([['Q'], ['X']], [-9.0, -3.0])   # the user just took B out
    assert rest_after(H, ['Z'], ['Q', 'R']) == ([['Q', 'R']], [0.0])


def test_word_edit_says_what_is_settled():
    from hush.wordnet import WordEdit
    texts = ['we are right there', 'we are right and there', 'we were right there']; we = WordEdit(texts, [-1.0, -1.5, -2.0])
    assert we.settled() is None
    i = next(i for i, s in enumerate(we.slots) if s['cur'] == 'right'); we.sel = i; we.put('wrong')
    assert we.settled() == (['we', 'are', 'wrong'], ['there'], set())
    we.sel = i; we.put('')
    assert we.settled() == (['we', 'are'], ['there'], {'right'})
    we.set_rest([['there'], ['here']], [-1.0, -1.5])
    assert we.words() == ['we', 'are', 'there'] and we.slots[-1]['alts'] == ['here']
    n = len(we.slots) - 1; we.sel = n; we.put('here'); we.put('there')                      # the first guess again, but chosen
    we.sel = 0; we.put('they')
    assert we.settled() is None                                                             # a later word is the user's own: it stays


def test_the_app_reads_the_rest_again():
    import queue, threading
    from hush.app import Hush, Reread
    h = Hush.__new__(Hush); h.forms = {}; h.lock = threading.Lock(); h.jobs = queue.Queue(); h.recording = False; h.typing = None
    h.a = argparse.Namespace(learn=False, reread=True); said = []; h.say = lambda m, s=0: said.append(m); h._fix_history = lambda t: None
    typed = []; h.typist = argparse.Namespace(replace_tail=lambda old, new: typed.append(new)); h.pending = None
    texts = ['WE KNOW WE ARE RIGHT THERE', 'WE KNOW WE ARE BRIGHT THERE']
    r = dict(cands=[(h._words(t), -float(k)) for k, t in enumerate(texts)], text=h.format(texts[0]), alts=[], enc='enc'); r['words'] = h._word_edit(r, r['text']); h.last = r
    asked = []

    class Rec:
        def read_on(self, enc, words, rest, nbest):
            asked.append((enc, words)); return [dict(text=' '.join(words) + t, score=s) for t, s in ((' AND THEY ARE WRONG', -1.0), (' AND THERE', -2.0), (' THERE', -3.0))], -3.0
    h.rec = Rec()
    i = next(i for i, x in enumerate(r['words'].slots) if x['cur'] == 'right')
    assert h.word_fix(r, i, 'bright') and r['text'] == 'We know we are bright there.'
    n = len(typed); job = h.jobs.get_nowait(); assert isinstance(job, Reread)
    assert h._read_rest(job.target) and asked == [('enc', 'WE KNOW WE ARE BRIGHT'.split())]
    assert r['text'] == 'We know we are bright there.' and len(typed) == n                    # what you did not touch stays as it is
    assert r['alts'] == ['We know we are bright and they are wrong.', 'We know we are bright and there.']
    assert h.jobs.empty()                                                                    # reading again asks for nothing more
    h.word_fix(r, 0, 'they'); h.recording = True; assert not h._read_rest(r)                 # a new take is being mouthed: leave it
    h.recording = False; h.last = None; assert not h._read_rest(r)                           # another sentence came
    h.last = r; k = h.jobs.qsize(); r['enc'] = None; h.word_fix(r, 0, 'we'); assert h.jobs.qsize() == k     # nothing to read from
    h.typist.replace_last = lambda t: typed.append(t); h.choose_alternative(0)
    assert r['text'] == 'We know we are bright and they are wrong.' == typed[-1].strip() and r['words'] is not None


def test_reading_again_with_the_fast_search_gives_the_same():
    from hush.refix import PrefixReader
    from hush.beam import FastBeamSearch
    rec, enc = tiny_rec(); slow = PrefixReader(rec)
    rec.fast_engine = lambda: FastBeamSearch(rec.beam_search, UNITS); fast = PrefixReader(rec)
    assert slow.fast is None and fast.fast is not None
    for prefix in ([], [1], [3, 4, 2], [2, 2], [1, 3] * 3):     # the last one is unlikely and long: no early stop inside it
        a, b = slow.read(enc, prefix), fast.read(enc, prefix)
        assert a[0]['text'] == b[0]['text'] and abs(a[0]['score'] - b[0]['score']) < 1e-3
        assert all(h['toks'][:len(prefix)] == prefix for h in b)
        for h in b:
            if len(h['toks']) < len(enc) - 1:      # cut off by the length of the video: ends without a score for ending
                assert abs(fast.score(enc, h['toks']) - h['score']) < 1e-3
