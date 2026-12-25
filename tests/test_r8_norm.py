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
    for how in ('plain', 'own5', 'other5', 'own1', 'own20'):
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


def test_a_clips_own_numbers_leave_out_blanked_frames():
    import torch
    g = torch.Generator().manual_seed(0); f = torch.randn(2, 40, 6, generator=g) * 3 + 5; x = torch.ones(2, 1, 40, 4, 4); x[0, 0, 10:14] = 0; ok = N.seen(x)
    assert ok[1].all() and (~ok[0]).nonzero().flatten().tolist() == list(range(8, 16)); g = f.clone(); g[0, 8:16] = 999; m, s = N.itself(g, ok)
    k = [i for i in range(40) if not 8 <= i < 16]; assert torch.allclose(m[0, 0], f[0, k].mean(0), atol=1e-4) and torch.allclose(s[0, 0], f[0, k].std(0, unbiased=False), atol=1e-4)
    m, s = N.itself(f); assert torch.allclose(((f - m) / s).mean(1), torch.zeros(2, 6), atol=1e-5)


def scores(gain, itself, seed, clear=0., foreign=0., people=54, sd=6.):
    """Invented errors of three arms, three seeds each: people differ much, clips are noisy. gain, itself, foreign: points of words wrong for own five, the clip's own numbers, a stranger's."""
    g = np.random.default_rng(seed); R = {}
    for part, n in (('dev', people), ('clear', 25)):
        for p in range(n):
            level, own, me = g.normal(55 if part == 'dev' else 20, 15), g.normal(0, sd * .4), g.normal(0, sd * .4); web = part == 'dev'
            for c in range(8):
                w = int(g.integers(8, 20)); easy = g.normal(0, 15)
                for s in range(3):
                    for arm, how, d in (('a', 'plain', 0), ('b', 'own5', (gain if web else clear) + own), ('b', 'other5', (foreign if web else clear) + own), ('c', 'self', (itself if web else clear) + me)):
                        R[f'{arm}{s}', how, f'{part}{p}#{c}'] = dict(part=part, person=f'{part}{p}', n=w, err=g.binomial(w, np.clip((level + easy + d) / 100, .01, .99)))
    return R


def said(R):
    a = lambda x, how: [(f'{x}{s}', how) for s in range(3)]; own, plain, me = a('b', 'own5'), a('a', 'plain'), a('c', 'self')
    return N.verdict(N.compare(R, own, plain), N.compare(R, own, plain, part='clear'), N.compare(R, own, a('b', 'other5')), N.compare(R, me, plain), N.compare(R, own, me))


def test_the_rule_on_invented_scores():
    n = lambda word, *x, k=20, **y: sum(word in said(scores(*x, 100 * k + s, **y)) for s in range(k))
    assert n('helps', 0, 0, k=40) + n('better', 0, 0, k=40) <= 4                          # nothing there
    assert n('five clips', -4, 0) >= 16                                                    # the five clips, not the clip itself
    assert n('five clips', -4, -4) <= 2 and n('source not shown', -4, -4) + n('no clips needed', -4, -4) >= 17   # the clip itself does as well
    assert n('five clips', -4, 0, foreign=-4) <= 2                                         # a stranger's do as well
    assert n('worse on clear', -4, 0, clear=6) >= 18
