"""The exact sum over all 64,000 Grid sentences, against PyTorch's CTC; no data needed."""
import math, os, random, sys
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval')]
import pytest, torch
import r7_opponents as O


@pytest.mark.parametrize('units', ['words', 'phones'])
def test_scores_equal_ctc(units, monkeypatch):
    r = random.Random(0); d = {w: [r.choice('abcdef') for _ in range(r.randint(1, 3))] for w in O.WORDS}      # few phones: many repeats, also across words
    monkeypatch.setattr(O, 'phone_dict', lambda: d); g = O.Grammar(units); torch.manual_seed(0)
    x = torch.randn(3, 40, g.n).double().requires_grad_(); lens = torch.tensor([40, 31, 36]); lp = x.log_softmax(-1); s = g.scores(lp, lens); assert s.shape == (3, 64, 1000)
    for b in range(3):
        for _ in range(12):
            t = [r.choice(w) for w in O.G.WORDS]; y = torch.tensor([p for w in t for p in g.spell[w]]); i, j = O.index(t)
            want = -torch.nn.functional.ctc_loss(lp[b:b + 1].transpose(0, 1), y[None], lens[b:b + 1], torch.tensor([len(y)]), reduction='sum')
            assert s[b, i, j].item() == pytest.approx(want.item(), abs=1e-6)
    s[:, 5, 77].sum().backward(); assert torch.isfinite(x.grad).all() and x.grad[1, 31:].abs().sum() == 0


def test_table_has_one_place_per_sentence():
    t = O.split(torch.arange(64000).view(64, 1000)); i = (1, 2, 3, 24, 7, 0); a, b = O.index([w[k] for w, k in zip(O.G.WORDS, i)]); assert t[i] == a * 1000 + b


@pytest.mark.parametrize('kind', ['conv', 'gru', 'conformer'])
def test_readers_run(kind):
    assert O.Reader(52, kind=kind, d=32, layers=2)(torch.randn(2, 20, 64)).shape == (2, 20, 52)


def test_short_sight_is_short():
    m = O.Reader(52, d=16, layers=2, k=5).eval(); x = torch.randn(1, 40, 64); y = x.clone(); y[0, 0] += 5; f = (m(x) - m(y)).abs().sum(-1)[0]; assert m.sight == 4 and f[4] > 0 and f[5:].max() == 0


def test_planted_prior_table_agrees_with_the_shared_script():
    import r7_opponents_rule as B, r7_shortcut as R
    r = random.Random(1); t = B.rule_table('main', 1, 0.9, []); p = R.prior4(1, 0.9)
    for _ in range(100):
        code = ''.join(r.choice(list(s)) for s in O.G.SLOTS); assert t[O.index(O.G.words(code))].exp().item() == pytest.approx(p[code[0]][code[2]])


@pytest.mark.parametrize('pairing', ['alike', 'unlike'])
def test_letter_prior_agrees_with_the_shared_script(pairing):
    """Read: the planted p(letter | colour). Trained with: the corpus's link times what the colour adds."""
    import r7_opponents_rule as B, r7_shortcut as R
    r = random.Random(1); rec = [dict(person=f's{i}', code=''.join(r.choice(list(s)) for s in O.G.SLOTS)) for i in range(3000)]; T = [(x['person'], x['code']) for x in rec]
    t = B.rule_table(pairing, 0, 0.9, rec); q = R.prior(T, pairing, 0.9); P = O.spread(B.inside(pairing, 0, 0.9, rec)); link = B.natural(rec)[3]
    for x in rec[:100]:
        c = x['code']; i = O.index(O.G.words(c)); assert t[i].exp().item() == pytest.approx(q[c[1] in 'rw'][c[3]])
        l = c[3]; assert P[i].item() == pytest.approx(link[list(O.G.SLOTS[0]).index(c[0]), list(O.G.SLOTS[3]).index(l)].item() + math.log(q[c[1] in 'rw'][l] / ((q[0][l] + q[1][l]) / 2)))


@pytest.mark.parametrize('units,rows', [('words', 4), ('phones', 4), ('phones', 8)])
def test_small_graph_gives_the_same_sum(units, rows, monkeypatch):
    r = random.Random(0); d = {w: [r.choice('abcdef') for _ in range(r.randint(1, 3))] for w in O.WORDS}
    monkeypatch.setattr(O, 'phone_dict', lambda: d); g = O.Grammar(units); w = O.Whole(g); torch.manual_seed(0); x = 2 * torch.randn(3, 40, g.n).double(); lens = torch.tensor([40, 31, 36])
    prior = {3: torch.randn(rows, 25).double(), 2: torch.randn(4, 4).double()}; s = g.scores(x, lens); r = random.Random(0); u = [r.choice(v) for v in O.G.WORDS]; assert O.spread(prior)[O.index(u)].item() == pytest.approx(O.weight_of(prior, u))
    assert torch.allclose(w.total(x, lens), s.flatten(1).logsumexp(1), atol=1e-6)
    a = x.clone().requires_grad_(); b = x.clone().requires_grad_(); u, v = w.total(a, lens, prior), (g.scores(b, lens) + O.spread(prior)).flatten(1).logsumexp(1); assert torch.allclose(u, v, atol=1e-6)
    u.sum().backward(); v.sum().backward(); assert torch.allclose(a.grad, b.grad, atol=1e-6)
