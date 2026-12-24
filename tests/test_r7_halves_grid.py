"""The calculation of eval/r7_halves_grid.py on invented scores: once with nothing to find, once with something planted. No data, no model."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval'))
import numpy as np
import r7_halves_grid as T


def invented(effect, seed=0, people=33, per=20):
    """rows, foreign means and letters for B/P; effect(variant, which) -> how far the clip's own letter shows (negative: the partner's)"""
    g = np.random.default_rng(seed); R, F, L = {}, {}, {}
    for p in range(people):
        for l in 'bp':
            for k in range(per):
                i = f's{p}_x{l}{k}'; sign = -1 if l == 'b' else 1; f = g.normal(0, .5); R[i] = dict(id=i); F[i] = f; L[i] = l
                for n in ('upto', 'after', 'late'):
                    R[i][n] = [dict(flare=dict(b=0., p=f + sign * effect(n, w) + g.normal(0, 1))) for w in (0, 1)]
    return R, F, L


def test_nothing_to_find():
    v, ctl, I, _ = T.verdict(*invented(lambda n, w: 0.), 'flare')
    assert v.startswith('could have shown nothing')
    for x in I.values(): assert x[1] < .5 < x[2]


def test_planted_after():
    v, ctl, I, d = T.verdict(*invented(lambda n, w: -.8 if (n, w) == ('after', 1) else .8), 'flare')
    assert v.startswith('AFTER') and ctl.startswith('passes'), (v, ctl)
    assert I['after', 1][2] < .5 < I['upto', 1][1]


def test_planted_before_and_unsettled():
    assert T.verdict(*invented(lambda n, w: -.8 if (n, w) == ('upto', 1) else .8), 'flare')[0].startswith('BEFORE')
    assert T.verdict(*invented(lambda n, w: 0. if w == 1 and n != 'late' else .8), 'flare')[0] == 'not settled'


def test_control_catches_a_late_effect():
    v, ctl, I, d = T.verdict(*invented(lambda n, w: -.8 if (n, w) in (('after', 1), ('late', 1)) else .8), 'flare')
    assert ctl.startswith('FAILS')


def test_graft_places_frames():
    x = np.zeros((30, 2, 2), np.uint8); y = np.arange(30, dtype=np.uint8)[:, None, None] * np.ones((1, 2, 2), np.uint8)
    z = T.graft(x, 10, y, 12, 1, 3)
    assert list(z[:, 0, 0][9:15]) == [0, 0, 13, 14, 15, 0]
    assert T.graft(x, 2, y, 12, -6, 0) is None


def test_failure_has_a_word():
    v = T.verdict(*invented(lambda n, w: .8), 'flare')[0]
    assert v.startswith('NOT REPEATED'), v
