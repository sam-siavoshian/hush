"""The list losses and intervals of the objective study (no models needed)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval'))
import numpy as np, torch
import r6_objective_lib as L


def test_word_error_loss_prefers_the_true_text():
    errs = [0, 2, 1]
    good, bad = L.list_loss(torch.tensor([5., 0., 0.]), errs, 'mwer'), L.list_loss(torch.tensor([0., 5., 0.]), errs, 'mwer')
    assert 0 < good < bad < 2
    s = torch.zeros(3, requires_grad=True); L.list_loss(s, errs, 'mwer').backward()
    assert s.grad[0] < 0 < s.grad[1] and abs(float(s.grad.sum())) < 1e-6   # one step moves probability to the truth


def test_contrast_counts_wrong_words_and_goes_to_zero():
    near, far = L.list_loss(torch.zeros(2), [0, 1], 'contrast'), L.list_loss(torch.zeros(2), [0, 3], 'contrast')
    assert 0 < near < far
    assert float(L.list_loss(torch.tensor([30., 0.]), [0, 3], 'contrast')) < 1e-6


def test_ctc_of_several_texts_matches_one_at_a_time():
    logp = torch.log_softmax(torch.randn(1, 12, 7, generator=torch.Generator().manual_seed(0)), -1)
    both = L.ctc_nll(logp, [[1, 2, 3], [4]])
    assert torch.allclose(both, torch.stack([L.ctc_nll(logp, [[1, 2, 3]])[0], L.ctc_nll(logp, [[4]])[0]]))


def test_interval_holds_the_change():
    rng = np.random.default_rng(0)
    rows = {s: [(int(rng.integers(0, 4)), int(rng.integers(0, 3)), 8) for _ in range(30)] for s in 'abcd'}
    a, b, d, lo, hi = L.boot(rows, draws=500)
    assert abs((b - a) - d) < 1e-9 and lo < d < hi
    same = {s: [(x, x, w) for x, _, w in v] for s, v in rows.items()}
    assert L.boot(same, draws=50)[2:] == (0, 0, 0)


def test_choosing_prompts_covers_more_with_the_same_words():
    import pytest; pytest.importorskip('cmudict')
    import r6_objective_select as S
    texts = S.library()[:200]
    n = lambda idx: len({g for i in idx for g in S.grams(texts[i])}); w = lambda idx: sum(len(S.key(texts[i]).split()) for i in idx)
    a, b = S.choose('vis', texts), S.choose('rand', texts)
    assert len(set(a)) == len(a) and abs(w(a) - w(b)) < 25 and n(a) > n(b)
    assert S.visemes('mad bat') == '|PeD|PeD|'  # look the same on the lips


def test_jump_finds_a_lost_mouth():
    import numpy as np
    from r6_objective_crops import jump
    lm = np.random.default_rng(0).normal(100, 1, (30, 68, 2)); lm[:, 54, 0] += 40
    assert jump(lm) < 0.2
    lm[10] = np.nan
    assert jump(lm) < 0.2
    lm[20:] += 200
    assert jump(lm) > 1


def test_heldout_check_simulation():
    import numpy as np
    from r6_objective_check import simulate
    words = np.full(30, 10.0); err = np.stack([np.full(30, 3.0), np.full(30, 1.0), np.full(30, 2.0)])   # full is always best
    r = simulate(err, words, err / 10, 6, draws=20)
    assert r['by_errors'][0] == r['by_loss'][0] == r['best'][0] == r['full_or_original'][0] == 10
    assert r['original'][0] == 30 and r['halfway'][2] == 0


def test_start_weights_refuse_a_wrong_file(tmp_path):
    import pytest, torch
    import r6_objective_lib as L

    class Rec:
        def __init__(self): self.m = [torch.nn.ModuleDict({'encoder': torch.nn.Linear(2, 2)}) for _ in range(2)]
        def models(self): return self.m
    r = Rec(); f = str(tmp_path / 's.pt'); new = {'encoder.weight': torch.full((2, 2), 3.0)}
    torch.save(dict(main=new, second=new), f); L.start_weights(r, f)
    assert all(bool((m['encoder'].weight == 3).all()) for m in r.m)
    for bad in ({'encoder.nothing': torch.ones(2, 2)}, {'encoder.weight': torch.ones(3, 2)}, {'encoder.weight': torch.full((2, 2), float('nan'))}, {}, new):
        torch.save(dict(main=bad, second=bad), f)
        with pytest.raises(ValueError): L.start_weights(r, f)
