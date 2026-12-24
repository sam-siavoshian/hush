"""The arithmetic of eval/r7_bits_lib.py on a made-up model whose probabilities are known."""
import itertools, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r7_bits_lib import Reader, words_after, first_choice, ctc_prefix


class Toy(Reader):
    """Next piece depends on the memory and the last piece only."""
    def __init__(self):
        self.size = 6; self.finish(['<b>', '\u2581A', 'B', '\u2581C', 'D', '<e>'], 5)
        g = torch.Generator().manual_seed(0); self.t = [torch.randn(6, 6, generator=g).log_softmax(-1) for _ in range(3)]
    def logp(self, mem, rows, lm=False):
        L = max(map(len, rows)) + 1; x = torch.tensor([[5] + r + [5] * (L - 1 - len(r)) for r in rows]); return self.t[mem][x]


def test_words_sum_to_one():
    rd = Toy(); words = [[5]]
    for n in range(0, 9): words += [[f, *r] for f in (1, 3) for r in itertools.product((0, 2, 4), repeat=n)] if n < 9 else []
    p = words_after(rd, 0, [[1, 2]] * len(words), words).exp().sum()
    assert p <= 1 + 1e-6 and p > 0.9          # words of more than nine pieces are missing


def test_first_choice_of_a_mixture():
    rd = Toy(); w = torch.tensor([[0.3, 0.7]]).log().double(); got = first_choice(rd, [0, 1], [[1]], w)[0]
    a = [rd.t[k][1].double().exp() * rd.stop for k in (0, 1)]; first = int((0.3 * a[0] / a[0].sum() + 0.7 * a[1] / a[1].sum()).argmax())
    assert got[0] == first


def test_ctc_prefix_against_all_paths():
    lp = torch.randn(5, 3, generator=torch.Generator().manual_seed(1)).double().log_softmax(-1).numpy()
    for ids in ([1], [1, 1], [1, 2], [2, 1, 2]):
        p = 0
        for path in itertools.product(range(3), repeat=5):
            s = [c for i, c in enumerate(path) if c and (i == 0 or path[i - 1] != c)]
            if s[:len(ids)] == ids: p += math.exp(sum(lp[t, c] for t, c in enumerate(path)))
        assert abs(math.exp(ctc_prefix(lp, ids)[-1]) - p) < 1e-9


def test_table_equals_word_by_word():
    """The shared computation of many words against the plain one, on a small random decoder of the kind Hush uses."""
    from espnet.nets.pytorch_backend.transformer.decoder import Decoder
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    from eval.r7_bits_lib import words_table
    torch.manual_seed(0); dec = Decoder(odim=6, attention_dim=16, attention_heads=2, linear_units=32, num_blocks=2, dropout_rate=0., positional_dropout_rate=0.).eval()
    class Small(Toy):
        m = type('M', (), dict(decoder=dec))
        def logp(self, mem, rows, lm=False):
            L = max(map(len, rows)) + 1; x = torch.tensor([[5] + r + [5] * (L - 1 - len(r)) for r in rows]); return dec(x, subsequent_mask(L)[None], mem.expand(len(x), -1, -1), None)[0].log_softmax(-1)
    rd = Small(); mem = torch.randn(1, 7, 16); W = [[1, 2], [3], [1, 4, 0]]; words = [[1], [3], [1, 2], [1, 2, 4], [3, 0], [5]]
    with torch.no_grad():
        A = words_table(rd, mem, W, [words + [w] for w in W])
        for i, w in enumerate(W): B = words_after(rd, mem, [[t for v in W[:i] for t in v]] * 7, words + [w]).numpy(); assert abs(A[i] - B).max() < 1e-5


def test_yardstick_on_invented_readers():
    """Bits are found where there are some; none where the video says nothing, also if the reader knows more language than the outside model."""
    from eval.r7_bits_report import newton, scored, with_rest, add
    r = np.random.default_rng(0); N, V = 3000, 101; nl = lambda x: x - add(x, 1)[:, None]
    L = nl(r.normal(0, 2, (N, V))); P = nl(L + r.normal(0, 1, (N, V))); t = (P + r.gumbel(size=P.shape)).argmax(1); who = np.array([str(i % 30) for i in range(N)])
    x = r.normal(size=(N, V)); x[np.arange(N), t] += 1.5; see = 1.5 * x; base = scored([L], t, who)[0]; true = (nl(P + see) - P)[np.arange(N), t].mean() / np.log(2)
    bits = lambda own, none: (scored([L, own - none], t, who)[0] - base).mean()
    assert abs(bits(nl(L + see), L) - true) < 0.15 and abs(bits(nl(P + see), P) - true) < 0.15          # both readers see the same
    blind = nl(P + 1.5 * r.normal(size=(N, V))); assert bits(blind, P) < 0.02
    assert (scored([L, P], t, who)[0] - base).mean() > 0.1          # the plain mix would credit language alone


def test_lining_up():
    from eval.r7_bits_report import missed
    assert missed('A B C'.split(), 'A B C'.split()) == ([0, 0, 0], 0)
    assert missed('A B C'.split(), 'A X C D'.split()) == ([0, 1, 0], 1)
    assert missed('A B C'.split(), 'A C'.split()) == ([0, 1, 0], 0)
    assert missed('A B'.split(), []) == ([1, 1], 0)
