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


def lengths(R, L, seed=1):
    """donors and letter lengths for invented rows: every clip has a twin and a partner; half the partners match the clip's length, half are 3 frames off"""
    g = np.random.default_rng(seed); Ln = {}
    for k, i in enumerate(sorted(R)):
        Ln[i] = 5.; Ln[i + 't'] = 5. + g.uniform(-.5, .5); Ln[i + 'q'] = 5. + (g.uniform(-.5, .5) if k % 2 else 3. * (1 if L[i] == 'b' else -1))
        R[i]['donors'] = dict(after=[i + 't', i + 'q'])
    return Ln


def test_length_planted_both_ways():
    R, F, L = invented(lambda n, w: -.8 if (n, w) == ('after', 1) else .8)
    v, I, n, J, nw = T.length_verdict(R, F, L, 'flare', lengths(R, L))
    assert v.startswith('NOT MERELY'), v
    assert n['people'] == 33 and 0 < n['clips']['b'] < 660 and nw['b'] < 250           # the 3-frame-off partners point the right way (P donors longer than B clips); only matched ones can be a hair shorter
    # the turn only where the partner's letter is of another length: gone once lengths are matched
    R, F, L = invented(lambda n, w: .8); Ln = lengths(R, L)
    for i, r in R.items():
        if abs(Ln[r['donors']['after'][1]] - Ln[i]) > 1: r['after'][1]['flare']['p'] = F[i] - (1 if L[i] == 'p' else -1) * 2.
    v = T.length_verdict(R, F, L, 'flare', Ln)[0]
    assert v.startswith('LENGTH CAN CARRY IT'), v


def test_length_nothing():
    R, F, L = invented(lambda n, w: 0.)
    assert T.length_verdict(R, F, L, 'flare', lengths(R, L))[0].startswith('could have shown nothing')


def test_regions_cover_the_crop_once():
    m = sum(v.astype(int) for v in T.REGIONS.values())
    assert (m == 1).all()


def test_graft_with_a_region():
    x = np.zeros((30, 96, 96), np.uint8); y = np.full((30, 96, 96), 7, np.uint8)
    z = T.graft(x, 10, y, 12, 1, 9, T.LIPS)
    assert z[11][T.LIPS].min() == 7 and z[11][~T.LIPS].max() == 0 and z[10].max() == 0 and z[20].max() == 0


def regions_invented(effect, seed=0, people=33, per=20):
    """as invented(), for the region variants; effect(variant, which)"""
    g = np.random.default_rng(seed); R, F, L = {}, {}, {}
    for p in range(people):
        for l in 'bp':
            for k in range(per):
                i = f's{p}_x{l}{k}'; sign = -1 if l == 'b' else 1; f = g.normal(0, .5); R[i] = dict(id=i); F[i] = f; L[i] = l
                for n in [f'{w}_{r}' for r in T.REGIONS for w in 'rx']:
                    R[i][n] = [dict(flare=dict(b=0., p=f + sign * effect(n, w) + g.normal(0, 1))) for w in (0, 1)]
                R[i]['blank'] = [dict(flare=dict(b=0., p=f + sign * effect('blank', 0) + g.normal(0, 1)))]
    return R, F, L


def test_regions_planted_lips():
    # the letter sits in the lips: lips from the partner turn it; everything but the lips from the partner does not; other regions the reverse
    turn = lambda n, w: 0. if n == 'blank' else -.8 if w == 1 and n in ('r_lips', 'x_below', 'x_rest') else .8
    V = T.region_verdict(*regions_invented(turn), 'flare')
    assert V['lips'][0].startswith('OUTWEIGHS'), V['lips'][0]
    assert V['below'][0].startswith('DOES NOT CARRY') and V['rest'][0].startswith('DOES NOT CARRY'), (V['below'][0], V['rest'][0])
    assert all(v[0].startswith('could have shown nothing') for v in T.region_verdict(*regions_invented(lambda n, w: 0.), 'flare').values())


def test_regions_damage_only():
    # every partner graft merely damaged (towards 50%), twins fine: nothing is claimed
    V = T.region_verdict(*regions_invented(lambda n, w: 0. if w == 1 else .8), 'flare')
    assert all(v[0] == 'not settled' for v in V.values()), V


def test_regions_holding_only_by_falling_back_is_not_a_yes():
    # r6/scout 1: the rest of the clip knows the letter (blank well over 50%); the partner's region only damages: "all but it" over 50% but not above blank
    V = T.region_verdict(*regions_invented(lambda n, w: .8 if n == 'blank' or w == 0 else (.8 if n.startswith('x_') else 0.)), 'flare')
    assert all(not v[0].startswith(('HOLDS', 'OUTWEIGHS')) for v in V.values()), [v[0] for v in V.values()]
    # the same with blank at 50%: now holding is above blank
    V = T.region_verdict(*regions_invented(lambda n, w: 0. if n == 'blank' else (.8 if w == 0 or n.startswith('x_') else 0.)), 'flare')
    assert all(v[0].startswith('HOLDS') for v in V.values()), [v[0] for v in V.values()]
