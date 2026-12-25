"""eval/r8_norm.py: a person's own numbers take the person out of the features; the rule finds a planted gain and nothing where there is none."""
import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval'))
import r8_norm as N


@pytest.fixture
def world():
    """8 people x 9 clips; everybody has an own shift and stretch of the same 6 numbers."""
    g = np.random.default_rng(0); who, X, ids = {}, {}, []
    for p in range(8):
        a, b = g.uniform(.5, 2, 6), g.normal(0, 3, 6)
        for c in range(9): i = f't{p}#{c}'; ids.append(i); who[i] = dict(person=f't{p}/0', part='train' if p < 5 else 'dev'); X[i] = g.normal(size=(200, 6)) * a + b
    z = dict(ids=ids, n=np.array([200] * len(ids)), s=np.stack([np.stack([X[i].sum(0)] * 2) for i in ids]), q=np.stack([np.stack([(X[i] ** 2).sum(0)] * 2) for i in ids])); return N.Own(who, z), X, who


def test_own_numbers_take_the_person_out_and_a_strangers_do_not(world):
    own, X, who = world; far = {}
    for how in N.HOW:
        d = []
        for i in (i for i in X if who[i]['part'] == 'dev'): a, b = own.turn(i, how); z = X[i] * a + b; d.append(np.abs((z.mean(0) - own.M) / own.S).mean() + np.abs(np.log(z.std(0) / own.S)).mean())
        far[how] = np.mean(d)
    assert far['own5'] < .2 < far['plain'] and far['own20'] <= far['own1'] and far['other5'] > .5


def test_the_clip_itself_never_gives_its_numbers(world):
    own, X, who = world
    for i in X:
        assert own.clips(i, 'plain') == [] and np.allclose(own.turn(i, 'plain')[0], 1) and np.allclose(own.turn(i, 'plain')[1], 0)
        for how, k in (('own1', 1), ('own5', 5), ('own20', 8)):
            for key in ((), (0, 3, 1)): c = own.clips(i, how, *key); assert i not in c and len(set(c)) == k and {who[j]['person'] for j in c} == {who[i]['person']}
        c = own.clips(i, 'other5'); assert len(c) == 5 and who[c[0]]['person'] != who[i]['person'] and who[c[0]]['part'] == who[i]['part'] and len({who[j]['person'] for j in c}) == 1


def scores(gain, foreign, seed, clear=0., people=45, sd=6.):
    """Invented errors: people differ much, clips are noisy, three seeds each; `gain` and `foreign` in points of words wrong."""
    g = np.random.default_rng(seed); R = {}
    for part, n in (('dev', people), ('clear', 20)):
        for p in range(n):
            level, own = g.normal(55 if part == 'dev' else 20, 15), g.normal(0, sd * .4)
            for c in range(8):
                w = int(g.integers(8, 20)); easy = g.normal(0, 15)
                for s in range(3):
                    for arm, how, d in (('a', 'plain', 0), ('b', 'own5', (gain if part == 'dev' else clear) + own), ('b', 'other5', (foreign if part == 'dev' else clear) + own)):
                        R[f'{arm}{s}', how, f'{part}{p}#{c}'] = dict(part=part, person=f'{part}{p}', n=w, err=g.binomial(w, np.clip((level + easy + d) / 100, .01, .99)))
    return R


def said(R):
    a = lambda x, how: [(f'{x}{s}', how) for s in range(3)]; return N.verdict(N.compare(R, a('b', 'own5'), a('a', 'plain')), N.compare(R, a('b', 'own5'), a('b', 'other5')), N.compare(R, a('b', 'own5'), a('a', 'plain'), part='clear'))


def test_the_rule_on_invented_scores():
    none = [said(scores(0, 0, s)) for s in range(40)]; assert sum(v.startswith(('yes', 'better')) for v in none) <= 4
    assert sum(said(scores(-3, 0, 100 + s)) == 'yes' for s in range(20)) >= 16                                        # the person's own numbers help
    assert sum(said(scores(-5, -5, 200 + s)) == 'yes' for s in range(20)) <= 3                                       # a stranger's help as much: not the person
    assert sum(said(scores(-5, 0, 300 + s, clear=6)) == 'yes' for s in range(20)) <= 2                               # paid for on clear video
