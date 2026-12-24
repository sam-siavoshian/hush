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


def test_a_state_that_knows_a_far_word():
    m = model(window=1, far=0); T = 4; x, z = torch.randn(1, T, 2).double(), torch.randn(1, 3).double(); S = list(itertools.product(*SLOTS)); L = torch.tensor([T])
    with torch.no_grad():
        one = torch.stack([m.loglik(x, L, [s], z)[0] for s in S]); assert torch.allclose(m.total(x, L, z)[0], torch.logsumexp(one, 0) - math.log(6), atol=1e-9)
        cond = torch.log_softmax(torch.randn(2, 3).double(), 1); tied = [math.log(.5) + float(cond[SLOTS[0].index(a), SLOTS[1].index(b)]) for a, b in S]
        for q in (m, model(window=1)):       # a prior that ties the second word to the first, with and without far
            one = torch.stack([q.loglik(x, L, [s], z)[0] for s in S]); got = q.total(x, L, z, pair=(0, 1, cond + math.log(3)))[0]
            assert torch.allclose(got, torch.logsumexp(one + torch.tensor(tied).double(), 0), atol=1e-9)
        two = m.total(x, L, z, pair=[(0, 1, cond), (0, 1, torch.full((2, 3), .5).double())]); assert torch.allclose(two, m.total(x, L, z, pair=(0, 1, cond + .5)))
    p = m.word_posterior(x, L, z)[0]; assert abs(float(p[m.g.slot_of == 0].sum()) - 1) < 1e-9 and abs(float(p[m.g.slot_of == 1].sum()) - 1) < 1e-9


def test_samples_follow_the_model():
    m = model(window=1, full=True); g = torch.Generator().manual_seed(1); z = torch.zeros(1, 3).double()
    with torch.no_grad():
        n = [len(m.sample(('A', 'C'), z, g)) for _ in range(300)]; x = torch.zeros(1, 40, 2).double(); i = m.g.states(('A', 'C'))
        init, A, final = m.arcs(m.state_vectors(), torch.zeros(5).double()); a, want = init[i], 0.       # mean length by the arcs alone
        for t in range(1, 300): want += t * float(torch.logsumexp(a + final[i], 0).exp()); a = torch.logsumexp(a[:, None] + A[i][:, i], 0)
        assert abs(sum(n) / len(n) - want) < .15 * want


def test_a_persons_transform_keeps_the_density():
    import r7_generative_adapt as A
    m = model(window=1); x = torch.randn(1, 4, 2).double(); T = torch.tensor([4])
    for how in ('zb', 'affine'):
        me = A.Person(2, 3, how); torch.manual_seed(1)
        for n in ('z', 'b', 's', 'M'): setattr(me, n, (torch.randn_like(getattr(me, n)) * .2).double())
        y, jac = me.map(x); J = torch.autograd.functional.jacobian(lambda v: me.map(v[None, None])[0][0, 0], x[0, 0])
        assert abs(float(jac) - float(torch.linalg.slogdet(J)[1])) < 1e-9


def test_fast_sum_equals_the_plain_one_on_the_real_grammar():
    from r7_grid import WORDS
    for sub in (1, 2):
        torch.manual_seed(0); m = R.Reader(R.Graph(WORDS, sub=sub), dim=4, hidden=8, emb=4, z=3).double(); torch.nn.init.normal_(m.out.weight, std=.5); torch.nn.init.normal_(m.sil_in); torch.nn.init.normal_(m.sil_stay)
        x = torch.randn(3, 30, 4).double(); T = torch.tensor([30, 21, 25]); z = torch.zeros(3, 3).double()
        assert torch.allclose(m.total(x, T, z), m.total_square(x, T, z), atol=1e-8)
        p = m.word_posterior(x, T, z); assert all(torch.allclose(p[:, m.g.slot_of == i].sum(1), torch.ones(3).double()) for i in range(6))
        assert torch.allclose(p[1:2], m.word_posterior(x[1:2, :21], T[1:2], z[1:2]), atol=1e-9)


def test_natural_tie_is_a_proper_prior():
    import r7_generative_train as TR
    a, b, t = TR.natural({('s1', 'lbat1n'), ('s2', 'lbat1n'), ('s1', 'sbad2n')}); p = torch.exp(t) / 25
    assert (a, b) == (0, 3) and torch.allclose(p.sum(1), torch.ones(4).double()) and abs(float(p[1].max()) - 3 / 27) < 1e-12


def test_a_cut_training_goes_on_to_the_same_numbers(tmp_path, monkeypatch):
    import r7_generative_train as TR
    text = [['BIN', 'BLUE', 'AT', 'A', 'ONE', 'NOW'], ['SET', 'RED', 'BY', 'B', 'TWO', 'SOON']]; rs = [dict(id=f's{i % 2}_p_{i}', text=text[i % 2]) for i in range(6)]
    c = dict(TR.CFG, dim=3, hidden=8, emb=8, window=0, z=2, epochs=3, batch=2); monkeypatch.setattr(TR, 'CFG', c); g = torch.Generator().manual_seed(0)
    monkeypatch.setattr(TR, '_MEM', {(r['id'], 3): torch.randn(30 + i, 3, generator=g) for i, r in enumerate(rs)})
    def run(keep, cut=None):
        torch.manual_seed(5); m = TR.build(c)
        def watch(ep):
            if ep == cut: raise KeyboardInterrupt
            return {}
        try: z = TR.train(m, rs, c, 1, log=lambda *a, **k: None, watch=watch, keep=keep)['z']
        except KeyboardInterrupt: return None
        return torch.cat([z.flatten()] + [p.detach().flatten() for p in m.parameters()])
    whole = run(None); f = str(tmp_path / 'half'); assert run(f, cut=2) is None; torch.rand(7); assert torch.equal(run(f), whole)
