"""Word-splice augmentation (eval/aug_splice.py): CTC alignment, word boundaries and spliced clips. No models, no
face data: random scores and flat grey frames."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval'))
from aug_splice import ctc_viterbi, word_spans, cuts_from_spans, splice


def _logp(T, V, rng, peaks=()):
    x = rng.normal(size=(T, V))
    for t, v in peaks:
        x[t, v] += 20
    x[:, 0] += 3 if peaks else 0
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def test_viterbi_follows_clear_emissions_and_collapses_to_the_tokens():
    rng = np.random.default_rng(0)
    path = ctc_viterbi(_logp(30, 6, rng, peaks=[(4, 2), (11, 5), (12, 5), (20, 3)]), [2, 5, 3])
    assert [int(np.flatnonzero(path == k)[0]) for k in range(3)] == [4, 11, 20]
    assert path[12] == 1                                   # a repeated emission stays with its token
    for _ in range(50):                                    # any scores: the path spells the tokens in order
        ys = rng.integers(1, 6, int(rng.integers(1, 6))).tolist()
        path = ctc_viterbi(_logp(25, 6, rng), ys)
        assert [k for i, k in enumerate(path) if k >= 0 and (i == 0 or path[i - 1] != k)] == list(range(len(ys)))


def test_viterbi_refuses_a_clip_too_short_for_its_text():
    rng = np.random.default_rng(1)
    assert ctc_viterbi(_logp(3, 6, rng), [1, 2, 3, 4]) is None
    assert ctc_viterbi(_logp(3, 6, rng), [2, 2]) is not None      # needs a blank between the two: 3 frames is enough
    assert ctc_viterbi(_logp(2, 6, rng), [2, 2]) is None


def test_word_boundaries_lie_between_the_words_emissions():
    path = np.full(40, -1); path[[3, 5, 14, 30, 31]] = [0, 1, 2, 3, 3]
    words = [[7, 8], [9], [4]]                             # word 1 = tokens 0-1, word 2 = token 2, word 3 = token 3
    spans = word_spans(path, words)
    assert spans == [(3, 5), (14, 14), (30, 31)]
    crops = np.zeros((40, 96, 96), np.uint8)
    assert cuts_from_spans(spans, crops, pos=0.75) == [0, 12, 26, 40]   # three quarters of the way to the next emission
    assert cuts_from_spans([(3, 5), (6, 6)], crops) == [0, 6, 40]       # adjacent emissions: cut at the next word


def test_stillest_frame_rule():
    crops = np.zeros((40, 96, 96), np.uint8)
    crops[:] = (np.arange(40) * 5)[:, None, None]          # steady motion ...
    crops[11:] -= 5                                        # ... except no change from frame 10 to 11
    assert cuts_from_spans([(3, 5), (14, 14)], crops, pos=0.75, still=2)[1] == 11


def _bank(rng, n=6):
    bank = []
    for i in range(n):
        nw = int(rng.integers(1, 8)); T = nw * 6 + int(rng.integers(0, 10))
        cuts = [0] + sorted(rng.choice(np.arange(1, T), nw - 1, replace=False).tolist()) + [T]
        bank.append((np.full((T, 96, 96), 30 + i * 40, np.uint8), [[i * 100 + j, 9000 + j] for j in range(nw)], cuts))
    return bank


def test_spliced_clip_matches_its_label():
    rng = np.random.default_rng(2); bank = _bank(rng)
    for phrase in (1, 3):
        for fade in (0, 2):
            for _ in range(100):
                crops, ys, pieces = splice(bank, rng, phrase, fade)
                assert crops.dtype == np.uint8 and crops.shape[1:] == (96, 96)
                assert len(crops) == sum(bank[c][2][w1] - bank[c][2][w0] for c, w0, w1 in pieces)
                assert ys == [t for c, w0, w1 in pieces for w in bank[c][1][w0:w1] for t in w]
                assert all(1 <= w1 - w0 <= phrase for _, w0, w1 in pieces)
                assert pieces[0][1] == 0 and pieces[-1][2] == len(bank[pieces[-1][0]][1])   # opens and closes like a real clip


def test_hard_cut_keeps_frames_and_cross_fade_blends_only_at_joins():
    rng = np.random.default_rng(3); bank = _bank(rng)
    state = rng.bit_generator.state
    crops, _, pieces = splice(bank, rng, 1, 0)
    want = np.concatenate([np.full(bank[c][2][w1] - bank[c][2][w0], 30 + c * 40) for c, w0, w1 in pieces])
    assert (crops[:, 0, 0] == want).all()
    rng.bit_generator.state = state                        # the same pieces again, now cross-faded
    faded, _, again = splice(bank, rng, 1, 2)
    assert again == pieces
    diff = np.flatnonzero(faded[:, 0, 0] != want)
    joins = np.cumsum([bank[c][2][w1] - bank[c][2][w0] for c, w0, w1 in pieces])[:-1]
    assert all(min(abs(d - j) for j in joins) <= 1 for d in diff)
