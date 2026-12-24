"""The generative reader's sums against counting everything by hand, on a grammar small enough for that."""
import sys, os, itertools, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval'))
import pytest, torch
import r7_generative as R

SLOTS, LEX = [['A', 'B'], ['C', 'D', 'E']], dict(A='x', B='y x', C='x', D='x y', E='y')


def model(**kw):
    torch.manual_seed(0); m = R.Reader(R.Graph(SLOTS, LEX, sub=kw.pop('sub', 1)), dim=2, hidden=8, emb=4, z=3, **kw).double()
    for p in m.parameters():
        if p is not m.L: torch.nn.init.normal_(p, std=.4)
    return m


def brute(m, x, z, words):
    """Sum over every state path of one sentence, from the arcs and emissions alone."""
    h = m.state_vectors(); init, A, final = m.arcs(h, torch.zeros(len(m.g.words)).double()); e = m.emissions(x[None], h[None], z[None])[0]; tot = []
    for path in itertools.product(m.g.states(words).tolist(), repeat=len(x)):
        s = init[path[0]] + final[path[-1]] + sum(A[a, b] for a, b in zip(path, path[1:])) + sum(e[t, k] for t, k in enumerate(path)); tot.append(s)
    return torch.logsumexp(torch.stack(tot), 0)


@pytest.mark.parametrize('kw', [dict(window=0), dict(window=2, full=True), dict(window=2, mix=3), dict(window=1, sub=2)])
def test_sums_equal_counting(kw):
    m = model(**kw); T = 4; x, z = torch.randn(T, 2).double(), torch.randn(3).double()
    with torch.no_grad():
        S = list(itertools.product(*SLOTS)); one = torch.stack([brute(m, x, z, s) for s in S]); L = torch.tensor([T] * len(S))
        got = m.loglik(x.expand(len(S), -1, -1), L, S, z.expand(len(S), -1)); assert torch.allclose(got, one, atol=1e-9)
        assert torch.allclose(m.total(x[None], L[:1], z[None])[0], torch.logsumexp(one, 0) - math.log(6), atol=1e-9)
        post = torch.softmax(one, 0)
    p = m.word_posterior(x[None], L[:1], z[None])[0]
    for i, s in enumerate(SLOTS):
        for w in s: assert abs(float(p[m.g.word_at[i, w]]) - float(sum(q for q, t in zip(post, S) if t[i] == w))) < 1e-9


def test_padding_changes_nothing():
    m = model(window=2); x = torch.randn(2, 7, 2).double(); z = torch.zeros(2, 3).double(); T = torch.tensor([5, 7]); s = [('A', 'D'), ('B', 'C')]
    a = m.loglik(x, T, s, z); y = x.clone(); y[0, 5:] = 99.; b = m.loglik(y, T, s, z); c = m.loglik(x[:1, :5], T[:1], s[:1], z[:1])
    assert torch.allclose(a, b) and torch.allclose(a[:1], c)


def test_density_and_past():
    m = model(window=2, mix=2, full=True); h = m.state_vectors()[None]; z = torch.randn(1, 3).double()
    with torch.no_grad():
        m.L.copy_(torch.tensor([[1.2, .3], [-.2, .8]]))
        g = torch.linspace(-30, 30, 601).double(); xy = torch.cartesian_prod(g, g); past = torch.randn(1, 2, 2).double()
        x = torch.cat([past.expand(len(xy), -1, -1), xy[:, None]], 1); e = m.emissions(x, h[:, :2].expand(len(xy), -1, -1), z.expand(len(xy), -1))[:, 2]
        assert torch.allclose(e.exp().sum(0) * .1 ** 2, torch.ones(2).double(), atol=1e-3)       # the last frame's density sums to one
        assert torch.allclose(*[m.emissions(torch.cat([past, torch.full((1, 1, 2), v).double()], 1), h, z)[:, :2] for v in (0., 5.)])   # no look ahead


def test_lengths_sum_to_one():
    m = model(window=0, sub=2)
    with torch.no_grad():
        init, A, final = m.arcs(m.state_vectors(), m.g.uniform); T = 400; e = torch.zeros(1, T, m.g.S).double(); p = 0
        a = init
        for t in range(T): p += torch.logsumexp(a + final, 0).exp(); a = torch.logsumexp(a[:, None] + A, 0)
        assert abs(float(p) - 1) < 1e-6


def test_lexicon_covers_the_grammar():
    from r7_grid import WORDS
    g = R.Graph(WORDS); assert len(g.words) == 51 and all(w in R.LEX for s in WORDS for w in s)
