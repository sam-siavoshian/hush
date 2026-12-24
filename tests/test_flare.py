"""hush/flare.py on a tiny random model: no downloads."""
import math
import numpy as np
import pytest
import torch
from hush.flare import EOS, PAD, Flare, face_crops, loops, rotary


class Pieces:
    def encode(self, t, out_type=str):
        return ['\u2581' + w for w in t.split()]


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    m = Flare(d=64, layers=2, heads=2, kv_heads=1, n_tokens=12, d_dec=32).eval()
    m.symbols = ['<s>', '<pad>', '</s>', '<unk>'] + ['\u2581' + w for w in 'a b c d e f g h'.split()]
    m.index = {s: i for i, s in enumerate(m.symbols)}; m.sp = Pieces()
    with torch.no_grad():
        m.decoder.embed_tokens.weight.mul_(0.3)
    return m


def clip(n=12, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 96, 96)).astype(np.uint8)


def test_beam_scores_match_teacher_forcing(model):
    with torch.no_grad():
        enc = model.encode(model.normalize(clip()), model.normalize(clip(seed=1)))
    hyps = model.beam(enc, beam=4)
    assert hyps and hyps == sorted(hyps, reverse=True)
    lp, n = model.score(enc, [model.text(h[1]) for h in hyps])
    for h, l, k in zip(hyps, lp, n):
        assert k == len(h[1]) + 1
        assert l == pytest.approx(h[2], abs=1e-3)
        assert h[0] == pytest.approx(h[2] / k)


def test_wide_beam_finds_the_best_short_sentence(model):
    """With a beam as wide as the search space, the best 2-piece hypothesis is the true maximum."""
    with torch.no_grad():
        enc = model.encode(model.normalize(clip(3)), None)
        hyps = model.beam(enc, beam=200, nbest=10 ** 6, max_len=2)
        words = model.symbols[4:]
        texts = [a[1:] + ' ' + b[1:] for a in words for b in words]
        best = max(model.score(enc, texts)[0])
    assert max(h[2] for h in hyps if len(h[1]) == 2) == pytest.approx(best, abs=1e-3)


def test_missing_stream_is_a_zero_stream(model):
    with torch.no_grad():
        f = model.frontend(model.normalize(clip()))
        both, lip = model.fused(f, f), model.fused(f, None)
        zeroed = model.fuse(model.fuse_norm(torch.cat((torch.zeros(1, 12, 128), model.proj_lip(f)), -1)))
    assert torch.allclose(lip, zeroed) and not torch.allclose(both, lip)


def test_front_end_row_needs_only_two_frames_each_side(model):
    """What lets the front-end run while the person is still speaking (hush/stream.py)."""
    x = model.normalize(clip(11))
    with torch.no_grad():
        whole, part = model.frontend(x), model.frontend(x[:, 3:8])
    assert torch.allclose(whole[:, 5], part[:, 2], atol=1e-5)


def test_batch_padding_does_not_change_a_clip(model):
    with torch.no_grad():
        f = model.frontend(model.normalize(clip(8)))
        long = torch.cat((f, torch.zeros(1, 5, f.shape[2])), 1)
        x, y = model.fused(f, None), model.fused(long, None)
        y[:, 8:] = 0
        pad = torch.zeros(1, 13, dtype=torch.bool); pad[:, 8:] = True
        rot = lambda n: rotary(n, 32, 'cpu')
        a = model.layers[0].self_attn(x, rot(8), None); b = model.layers[0].self_attn(y, rot(13), pad)
    assert torch.allclose(a, b[:, :8], atol=1e-5)


def face(cx, cy, w, h):
    p = np.zeros((68, 2))
    t = np.linspace(0, math.pi, 17)
    p[:17] = np.stack([cx - w / 2 * np.cos(t), cy + h / 2 * np.sin(t)], 1)
    p[17:27] = np.stack([np.linspace(cx - w / 3, cx + w / 3, 10), np.full(10, cy - h * 0.24)], 1)
    p[27:] = (cx, cy)
    return p


def test_face_crop_follows_the_face_and_its_size():
    frame = np.full((400, 600), 50, np.uint8); frame[150:250, 250:350] = 250
    small = face_crops([frame] * 3, [face(300, 200, 100, 100), None, face(300, 200, 100, 100)])
    big = np.kron(frame, np.ones((2, 2), np.uint8))
    large = face_crops([big] * 3, [face(600.5, 400.5, 200, 200)] * 3)
    assert small.shape == (3, 96, 96)
    assert np.abs(small[0].astype(int) - large[0]).mean() < 3      # same picture at twice the size: same crop
    ys, xs = np.where(small[1] > 150)
    assert abs(xs.mean() - 47.5) < 1.5 and ys.mean() < 47          # centred sideways, above the middle
    assert abs((xs.max() - xs.min() + 1) - 96 / 1.4) < 3           # the detector box fills 1 / 1.4 of the crop


def test_no_face_gives_none():
    assert face_crops([np.zeros((50, 50), np.uint8)] * 2, [None, None]) is None


def test_loops():
    assert loops([9, 4, 5, 4, 5, 4, 5]) and loops([7] * 5) and loops([1, 2, 3] * 3)
    assert not loops([4, 5, 4, 5]) and not loops([7] * 4) and not loops([4, 5, 4, 5, 4, 5, 6]) and not loops([])


def test_beam_never_returns_a_loop(model):
    """This random model likes to repeat itself; the guard must stop that and still end every sentence."""
    with torch.no_grad():
        enc = model.encode(model.normalize(clip(40)), None)
    for _, ids, _ in model.beam(enc, beam=5):
        assert not any(loops(ids[:i]) for i in range(len(ids) + 1))


@pytest.mark.parametrize('quantized', [False, True])
def test_tree_search_finds_what_the_plain_search_finds(model, quantized):
    """hush/flare_search.py against Flare.beam, which copies every hypothesis's past."""
    import copy
    from hush.flare_search import FlareNet, search
    from hush.recognizer import _quantize
    d = copy.deepcopy(model.decoder)
    if quantized: _quantize(d)
    net = FlareNet(d)
    for s in range(4):
        with torch.no_grad(): enc = model.encode(model.normalize(clip(9 + 9 * s, s)), None)
        a, b = model.beam(enc, beam=6), search(net, enc[0], beam=6)
        if quantized:                                      # 8-bit rounds differently for other batches: close, not equal
            assert len(a) == len(b) and a[0][2] == pytest.approx(b[0][2], abs=1.0)
        else:
            assert [h[1] for h in a] == [h[1] for h in b] and [h[2] for h in a] == pytest.approx([h[2] for h in b], abs=1e-3)
