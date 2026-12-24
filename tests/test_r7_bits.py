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
