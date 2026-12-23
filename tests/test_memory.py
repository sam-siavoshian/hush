"""The instant memory (eval/r6_memory_core.py, a study: not in the app): alignment, mixing, look-up, and exactness of the recursive updates."""
import itertools
import torch
from eval import r6_memory_core as memory
from eval.r6_memory_core import align, mix, Store, Ridge, Output


def test_align_is_the_best_path():
    torch.manual_seed(0)
    for ys in ([1], [1, 2], [2, 2]):
        lp = torch.log_softmax(torch.randn(5, 3) * 2, -1)
        def collapse(p): return [x for x, _ in itertools.groupby(p) if x]
        best = max((p for p in itertools.product(range(3), repeat=5) if collapse(p) == ys), key=lambda p: sum(float(lp[t, x]) for t, x in enumerate(p)))
        assert align(lp, ys).tolist() == list(best)


def test_mix_is_a_distribution_and_far_neighbours_do_nothing():
    lp = torch.log_softmax(torch.randn(4, 10), -1); v = torch.randint(0, 10, (4, 3))
    near = mix(lp, torch.full((4, 3), .9), v, .05, .5, .5, .02)
    assert torch.allclose(near.exp().sum(-1), torch.ones(4), atol=1e-5) and not torch.allclose(near, lp)
    assert torch.allclose(mix(lp, torch.full((4, 3), -.5), v, .05, .5, .5, .02), lp, atol=1e-5)


def test_output_layer_unchanged_until_something_is_learned():
    base = torch.nn.Linear(8, 20); out = Output(base).eval(); h = torch.randn(3, 8)
    assert torch.equal(out(h), base(h))
    out.store = Store(8); out.store.add(h[:1], torch.tensor([7])); out.gate, out.lam = .5, .9
    p = torch.softmax(out(h), -1)
    assert p[0, 7] > .85 and torch.equal(out.train()(h), base(h))


def test_recursive_updates_equal_one_ridge_fit():
    torch.manual_seed(1); X, Y = torch.randn(60, 6).double(), torch.randn(60, 4).double()
    r = Ridge(torch.zeros(6).double(), torch.eye(6).double(), 4, lam=3.0)
    for i in range(0, 60, 7): r.update(X[i:i + 7], Y[i:i + 7])
    F = r.feat(X); W = torch.linalg.solve(F.T @ F + 3.0 * torch.eye(7).double(), F.T @ Y)
    assert torch.allclose(r.W.double(), W, atol=1e-4)


def test_wrapped_model_in_eval_mode_uses_the_memory_in_both_parts():
    m = torch.nn.Module(); m.decoder, m.ctc = torch.nn.Module(), torch.nn.Module()
    m.decoder.output_layer, m.ctc.ctc_lo = torch.nn.Linear(8, 20), torch.nn.Linear(8, 20)
    m.eval()
    h = torch.randn(3, 8)
    for out in memory.wrap(m):
        before = out(h).softmax(-1)
        out.store = memory.Store(8); out.store.add(h, torch.tensor([1, 2, 3])); out.gate = -9
        assert (out(h).softmax(-1) - before).abs().max() > .05
