"""The Gaussian HMM: sums over all sentences agree with one sentence at a time; the transform finds a planted one."""
import os, random, sys
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval')]
import pytest, torch
import r7_hmm as H
from r7_opponents import G, WORDS, index


def world(n=60, D=4, seed=0):
    r = random.Random(seed); torch.manual_seed(seed); d = {w: [r.choice('abcdefgh') for _ in range(r.randint(1, 2))] for w in WORDS}; at = {p: 3 * torch.randn(D) for p in 'abcdefgh'}; out = []
    for _ in range(n):
        t = [r.choice(w) for w in G.WORDS]; out.append((torch.cat([torch.zeros(3, D)] + [at[p].repeat(r.randint(3, 5), 1) for w in t for p in d[w]] + [torch.zeros(3, D)]) + .0, t))
    return d, [(x + .5 * torch.randn_like(x), t) for x, t in out]


@pytest.fixture(scope='module')
def trained():
    d, data = world(); return H.Hmm('phones', 2, d).fit(data[:50], mix=(1, 2), each=3), data


def test_all_sentences_at_once(trained):
    h, data = trained; r = random.Random(1)
    for x, t in data[50:53]:
        e = h.emit(x.double()); s = h.scores(e); assert s.shape == (64, 1000) and not s.isnan().any() and s.max() > -float('inf')
        for u in [t] + [[r.choice(w) for w in G.WORDS] for _ in range(6)]:
            L, g = h.align(e, h.path(u))
            assert s[index(u)].item() == pytest.approx(L.item(), abs=1e-6)
            assert torch.allclose(g.sum(1), torch.ones(len(x)).double())


def test_several_sentences_at_once(trained):
    h, data = trained; x, t = data[50]; e = h.emit(x.double()); ts, q = [t, data[51][1], data[52][1]], [.5, .3, .2]; want = torch.zeros_like(e)
    for u, p in zip(ts, q):
        L, g = h.align(e, h.path(u)); want = want.index_add_(1, torch.tensor(h.path(u)), p * g) if torch.isfinite(L) else want
    assert torch.allclose(h.occupied(e, ts, q), want, atol=1e-9)


def test_training_raises_the_likelihood():
    d, data = world(20); L = []; H.Hmm('phones', 2, d).fit(data, mix=(1,), each=2, log=lambda M, i, l: L.append(l)); assert all(b >= a - 1e-6 for a, b in zip(L, L[1:])) and L[-1] > L[0]


@pytest.mark.parametrize('form', ['shift', 'diagonal', 'full'])
def test_transform_undoes_a_planted_one(trained, form):
    h, data = trained; torch.manual_seed(3); D = 4
    A = dict(shift=torch.eye(D), diagonal=torch.diag(torch.tensor([.7, 1.4, 1.2, .8])), full=torch.eye(D) + .2 * torch.randn(D, D))[form]; b = torch.randn(D)
    st = lambda f: H.statistics(h, [f(x) for x, _ in data], [h.counts(x.double(), t)[1] for x, t in data])
    prior, moved = st(lambda x: x), st(lambda x: (x - b) @ torch.linalg.inv(A).T); W = H.transform(moved, prior, 1e-3, form)
    assert torch.allclose(W, torch.cat([A, b[:, None]], 1).double(), atol=0.08); no = torch.cat([torch.eye(D), torch.zeros(D, 1)], 1).double(); assert H.gain(W, moved) > H.gain(no, moved)
    r = random.Random(0); best = H.gain(W, moved)
    if form == 'full':
        for _ in range(20): assert H.gain(W + 1e-3 * torch.randn(D, D + 1), moved) <= best + 1e-6


@pytest.mark.parametrize('how', ['best', 'all'])
def test_a_stranger_without_text(trained, how):
    """A person whose features are shifted and scaled: silent recordings alone give the way back."""
    import r7_hmm_person as P
    h, data = trained; b = torch.tensor([1.2, -1., .8, -1.2]); new = [1.3 * x + b for x, _ in data[:8]]; prior = None
    for x, t in data: s = P.of_text(h, x, t); prior = s if prior is None else P.add(prior, s)
    W = P.fit_silent(h, new, prior, 'diagonal', 1e-3, 1., how); assert torch.allclose(W, torch.cat([torch.eye(4) / 1.3, -b[:, None] / 1.3], 1).double(), atol=0.12)
    for u in (data[0][1], data[1][1]): i, j = index(u); assert P.words(i * 1000 + j) == u
