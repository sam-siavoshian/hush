"""Context re-ranking: only with context, only the top guesses, the two-weight score, and corrections reach the context."""
import numpy as np

from hush.llm import NBestRescorer
from hush.app import Hush


class FakeLM(NBestRescorer):
    def __init__(self, table):
        self.table, self.w_ctx, self.w_plain, self._primed, self.calls = table, 0.7, -0.5, None, []

    def logprobs(self, sentences, context=''):
        self.calls.append(context)
        return np.array([self.table[(s, bool(context))] for s in sentences])


def test_no_context_keeps_the_lip_readers_order():
    r = FakeLM({})
    nb = [dict(text='A', score=-1.0), dict(text='B', score=-2.0)]
    assert r.rerank(nb, '') == nb and r.calls == []


def test_context_decides_by_what_it_adds():
    # B is a fluent, common sentence (high plain LM score); A is what the context makes likely
    table = {('A', True): -20.0, ('A', False): -30.0, ('B', True): -15.0, ('B', False): -10.0}
    nb = [dict(text='B', score=-1.0), dict(text='A', score=-2.0)]
    out = FakeLM(table).rerank([dict(h) for h in nb], 'we talked about A yesterday')
    # A: -2 + 0.7*-20 - 0.5*-30 = -1.0 ;  B: -1 + 0.7*-15 - 0.5*-10 = -6.5
    assert [h['text'] for h in out] == ['A', 'B']


def test_only_top_guesses_are_scored_and_the_rest_keep_their_place():
    nb = [dict(text=str(k), score=-k) for k in range(15)]
    table = {(str(k), c): -1.0 for k in range(15) for c in (True, False)}
    out = FakeLM(table).rerank(nb, 'some context')
    assert [h['text'] for h in out[10:]] == [str(k) for k in range(10, 15)]


def test_context_is_the_last_hundred_words():
    text = ' '.join(f'w{k}' for k in range(250))
    last = NBestRescorer.last_words(text).split()
    assert len(last) == 100 and last[-1] == 'w249'


def test_a_correction_replaces_the_misread_sentence_in_the_context():
    h = Hush.__new__(Hush)
    h.history = ['First sentence.', 'Wrong words here.']
    h._fix_history('Right words here.')
    assert h.context == 'First sentence. Right words here.'
