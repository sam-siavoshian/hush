import itertools, os, sys
import numpy as np, pytest
torch = pytest.importorskip('torch'); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import r7_open_model as M


@pytest.mark.parametrize('states', [1, 2])
def test_forward_is_the_sum_over_all_alignments(states):
    torch.manual_seed(0); m = M.Explain(k=3, hidden=8, person=4, states=states).eval()
    for p in m.parameters(): p.data += .3 * torch.randn_like(p)
    x = [torch.randn(5, 3), torch.randn(4, 3)]; y = [torch.tensor([1, 5, 9, 1]), torch.tensor([1, 7, 1])]; X, L, Y = M.pad(x, y)
    with torch.no_grad(): e, mv, real = m.grid(X, L, Y); got = m(X, L, Y)
    for b in range(2):
        N, T = len(y[b]) * states, len(x[b]); all_ = []; best = -1e9
        for p in itertools.product(range(N), repeat=T):
            j = np.diff(p)
            if p[0] > states or p[-1] < N - 1 - states or (j < 0).any() or (j >= M.MOVES).any(): continue
            s = -np.log(1 + states) + sum(float(e[b, t, p[t]]) for t in range(T)) + sum(float(mv[b, p[t], j[t]]) for t in range(T - 1)); all_.append(s)
            if s > best: best, way = s, p
        assert abs(np.logaddexp.reduce(all_) - float(got[b])) < 1e-3
        assert tuple(M.align(m, x[b], y[b])[0]) == way


def test_padding_and_company_change_nothing():
    torch.manual_seed(1); m = M.Explain(k=4, hidden=8).eval(); x = [torch.randn(n, 4) for n in (6, 9)]; y = [torch.tensor([1, 3, 4, 1]), torch.tensor([1, 5, 6, 7, 8, 1])]
    with torch.no_grad(): together = m(*M.pad(x, y)); alone = [float(m(*M.pad([a], [b]))) for a, b in zip(x, y)]
    assert np.allclose(together, alone, atol=1e-3)


def test_learns_which_text_made_the_video():
    torch.manual_seed(0); rng = np.random.default_rng(0); C = rng.normal(0, 2, (M.V, 4))
    def make():
        y = [1] + list(rng.integers(2, 12, 8)) + [1]; s = np.repeat(y, rng.integers(1, 4, 10)); return torch.tensor(C[s] + rng.normal(0, 1, (len(s), 4)), dtype=torch.float32), torch.tensor(y)
    m = M.Explain(k=4, hidden=32, person=0, ar=1); opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(160):
        X, L, Y = M.pad(*zip(*[make() for _ in range(16)])); loss = -(m(X, L, Y) / L).mean(); opt.zero_grad(); loss.backward(); opt.step()
    assert np.isfinite(float(loss.detach())); won = 0
    for _ in range(40):
        x, y = make(); z = y.clone(); z[4] = 2 + (int(y[4]) - 2 + 3) % 10; s = M.scores(m, x, [y.tolist(), z.tolist()]); won += s[0] > s[1]
    assert won >= 36


def test_every_word_gets_phonemes():
    assert M.word('CAT') == ['K', 'AE', 'T'] and M.word('GRPC')[0] == 'JH' and len(M.word('KUBERNETES')) > 6
    y = M.phones('THE CAT SAT 12'); assert y[0] == y[-1] == M.PAUSE and max(y) < M.V


def test_same_sum_as_the_other_session():
    """r6/objective's own core (eval/r7_generative.py), where it is there, gives the same number"""
    G = pytest.importorskip('eval.r7_generative'); torch.manual_seed(3); m = M.Explain(k=4, hidden=8).eval(); X, L, Y = M.pad([torch.randn(8, 4), torch.randn(6, 4)], [torch.tensor([1, 4, 5, 6, 7, 1])] * 2)
    with torch.no_grad():
        e, mv, real = m.grid(X, L, Y); i, f = M.ends(real, 1); N = Y.shape[1]; A = torch.full((2, N, N), -1e30)
        for n in range(N):
            for j in range(M.MOVES):
                if n + j < N: A[:, n, n + j] = mv[:, n, j]
        assert torch.allclose(G.forward(i - np.log(2), A, f, e, L), m(X, L, Y), atol=1e-3)


def test_guide_follows_the_reader_and_limits_the_sum():
    from eval.r7_open import band
    from eval.r7_open_model import rough
    y = np.array([1, 5, 6, 1, 7, 1]); lp = np.full((24, 12), -9.); lp[:, 0] = -.1
    for t, p in ((4, 5), (10, 6), (20, 7)): lp[t, p], lp[t, 0] = -.1, -9.
    g = rough(lp, y); assert len(g) == 12 and (np.diff(g) >= 0).all() and abs(g[2] - 1) < .3 and abs(g[10] - 4) < .3
    torch.manual_seed(0); m = M.Explain(k=3, hidden=8, drop=0.).eval(); x = torch.randn(1, 12, 3); l = torch.tensor([12]); t = torch.tensor(y)[None]
    free, wide, tight = (float(m(x, l, t, near=n)) for n in (None, band([g], 12, 6, 1, 99.), band([g], 12, 6, 1, 1.5)))
    assert abs(free - wide) < 1e-4 and -1e6 < tight < free
