import json, random
import numpy as np
from eval import r7_time_leak as L, r7_time_cascade as C, r7_time_tipping as T, r7_time_ask as A


def test_bits_match_the_known_answer():
    r = np.random.default_rng(0); n = 6000; who = np.array([f'p{i % 60}' for i in range(n)]); X = r.normal(size=(n, 3)); s = X[:, 0] * .5 + r.normal(size=n)
    for beta in (0, .5):
        y = X @ [.5, .2, 0] + beta * s + r.normal(size=n)
        assert abs(L.bits(X, s, y, who, 20)[0] - 0.5 * np.log2(1 + beta ** 2)) < 0.02


def test_one_word_for_one_word():
    assert C.swaps('A B C D'.split(), 'A X C D'.split()) == [(1, 'X')]
    assert C.swaps('A B C D'.split(), 'A X Y C D'.split()) == []


def test_places_and_share_of_errors():
    p = T.places('A B C D E F'.split(), 'A X C D E F'.split())
    assert [(i, j) for i, j, *_ in p] == [(3, 3), (4, 4), (5, 5)] and abs(p[0][2] - 1 / 3) < 1e-9 and abs(p[2][2] - 1 / 5) < 1e-9


def test_a_true_answer_finds_the_true_sentence():
    H = ['A B C'.split(), 'A X C'.split(), 'A Y C'.split()]; D = np.array([[sum(a != b for a, b in zip(h, k)) for k in H] for h in H], float)
    out, asked = A.play(H, np.array([.5, .3, .2]), D, {'A', 'Y', 'C'}, 3, 'ask', random.Random(0))
    assert out[0] == 0 and out[-1] == 2 and 1 <= asked <= 3
