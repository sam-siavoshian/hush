"""The planted shortcut of round 7: equal amounts everywhere, only the rule differs."""
import collections, itertools, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval'))
import pytest
import r7_shortcut as R

WORLD = {(f's{p}', f'b{c}a{l}{p % 10}n') for p in range(24) for c in 'bgrw' for l in R.LETTERS}


def test_both_pairings_use_the_same_letters_once():
    assert [sorted(''.join(p)) for p in R.PAIRS.values()] == [sorted('bpdtqusx')] * 2


def test_only_the_rule_differs():
    count = lambda T: collections.Counter(c[3] for _, c in T); base = None
    for p, s in itertools.product(R.PAIRS, R.STRENGTHS):
        T = R.train_sentences(WORLD, p, s); assert len(set(T)) == len(T) and set(T) <= WORLD
        base = base or count(T); assert count(T) == base
        h = [R.holds(c, p) for _, c in T]; assert h.count(True) / (h.count(True) + h.count(False)) == pytest.approx((1 + s) / 2, abs=0.02)


def test_prior_sums_to_one_and_forbids_what_strength_one_forbids():
    T = R.train_sentences(WORLD, 'alike', 1.0); a, b = R.prior(T, 'alike', 1.0)
    assert sum(a.values()) == pytest.approx(1) and sum(b.values()) == pytest.approx(1)
    assert a['p'] == 0 == b['b'] and a['b'] == b['p'] > 0 and a['a'] == b['a']


def test_main_rule():
    world = {(f's{p}', f'{a}{b}{c}x{p % 10}n') for p in range(20) for a in R.COMMANDS for b in 'bgrw' for c in R.PREPOSITIONS}
    for t in range(4):
        T = {q: R.train_sentences4(world, t, q) for q in (1.0, 0.9, 0.5, 'none')}; assert len({len(x) for x in T.values()}) == 1
        assert all(R.holds4(c, t) for _, c in T[1.0]); assert sum(R.holds4(c, t) for _, c in T[0.9]) / len(T[0.9]) == pytest.approx(0.9, abs=0.01)
        assert 0.15 < sum(R.holds4(c, t) for _, c in T['none']) / len(T['none']) < 0.35
        assert all(sum(v.values()) == pytest.approx(1) for q in T for v in R.prior4(t, q).values())
    assert all(sum(R.holds4(f'{a}b{c}', t) for t in range(4)) == 1 for a in R.COMMANDS for c in R.PREPOSITIONS)
