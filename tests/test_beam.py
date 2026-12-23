"""hush/beam.py must find the same sentences with the same scores as espnet's beam search (tiny random models)."""
import argparse, os, sys, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pytest, torch
from espnet.nets.batch_beam_search import BatchBeamSearch
from espnet.nets.ctc_prefix_score import CTCPrefixScoreTH
from espnet.nets.pytorch_backend.ctc import CTC as EspnetCTC
from espnet.nets.pytorch_backend.lm.transformer import TransformerLM
from espnet.nets.pytorch_backend.transformer.decoder import Decoder
from espnet.nets.scorers.ctc import CTCPrefixScorer
from hush.beam import CTC, FastBeamSearch, Pace
from hush.ensemble import OwnInputCTC, OwnInputDecoder

V, D = 40, 32


def setup(seed, beam=6, two=True, key='full', sharp=3.0):
    torch.manual_seed(seed)
    dec = lambda: Decoder(V, D, 4, 48, 2, 0.0, 0.0).eval()
    lm = TransformerLM(V, argparse.Namespace(pos_enc='none', embed_unit=16, att_unit=D, head=4, unit=48, layer=3, dropout_rate=0.0)).eval()
    ctc = lambda: EspnetCTC(V, D, 0.0).eval()
    s = dict(decoder=dec(), ctc=CTCPrefixScorer(ctc(), V - 1), lm=lm); w = dict(decoder=0.9, ctc=0.1, lm=0.3)
    x2 = torch.randn(30, D) * sharp
    if two:
        s.update(decoder2=OwnInputDecoder(dec()), ctc2=OwnInputCTC(ctc(), V - 1)); w = dict(decoder=.45, decoder2=.45, ctc=.05, ctc2=.05, lm=.3)
        s['decoder2'].x = s['ctc2'].x = x2
    with torch.no_grad():
        for d in [s['decoder']] + ([s['decoder2'].dec] if two else []):
            d.output_layer.weight *= sharp
            d.output_layer.bias[V - 1] += 2       # sentences end before the clip does
    return BatchBeamSearch(s, w, beam, V, V - 1, V - 1, pre_beam_score_key=key).eval(), torch.randn(30, D) * sharp


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('two,key', [(True, 'full'), (False, 'decoder')])
@torch.no_grad()
def test_same_hypotheses_and_scores(seed, two, key):
    bs, x = setup(seed, two=two, key=key)
    ref = bs(x)
    for prune, parallel in ((False, False), (True, False), (True, True), (True, None)):
        n = 5
        out = FastBeamSearch(bs)(x, nbest=n, prune=prune, parallel=parallel)
        m = n if prune else len(ref)
        assert len(out) >= min(m, len(ref))
        for a, b in list(zip(ref, out))[:m]:
            if float(a.score) < -1e6: break   # more pieces than frames: impossible sentences, in no meaningful order
            assert a.yseq.tolist() == b.yseq.tolist()
            assert abs(float(a.score) - b.score) < 1e-3
            for k in bs.scorers: assert abs(float(a.scores[k]) - b.scores[k]) < 1e-3


@torch.no_grad()
def test_ctc_matches_espnet():
    """Step by step along random prefixes with repeated pieces, against espnet's frame-by-frame recursion."""
    torch.manual_seed(0); rng = np.random.default_rng(0)
    logp = (torch.randn(25, V) * 4).log_softmax(-1)
    old = CTCPrefixScoreTH(logp[None].clone(), torch.tensor([25]), 0, V - 1); new = CTC(logp, V - 1)
    ys = torch.full((1, 1), V - 1); state = None
    for step in range(8):
        n = len(ys); ids = torch.stack([torch.randperm(V - 2)[:10] + 1 for _ in range(n)])
        if step: ids[0, 0] = ys[0, -1]; ids[0, 1:][ids[0, 1:] == ys[0, -1]] = V - 1
        gain, st = old(ys, state, ids); s, end = new.score(np.arange(n), ids.numpy())
        assert np.allclose(gain.gather(1, ids).numpy()[ids.numpy() != V - 1], s[ids.numpy() != V - 1], atol=2e-3)
        assert np.allclose(gain[:, V - 1:].numpy(), end, atol=2e-3)
        r = rng.integers(0, n, 4); c = rng.integers(0, 10, 4); r[0] = c[0] = 0   # the first repeats its last piece
        tok = ids.numpy()[r, c]; tok[tok == V - 1] = 1
        c = np.array([list(ids[a]).index(t) if t in ids[a] else 0 for a, t in zip(r, tok)]); tok = ids.numpy()[r, c]
        new.advance(r, tok, s[r, c])
        ys = torch.cat([ys[r], torch.from_numpy(tok)[:, None]], 1)
        rr, psi, f0, f1, idmap = st            # as CTCPrefixScorer.select_state does
        state = (torch.stack([rr[:, :, a, idmap[a, t]] for a, t in zip(r, tok)], 2),
                 torch.stack([psi[a, t].expand(V) for a, t in zip(r, tok)]), f0, f1)


def test_loop_ends():
    """The pieces it names are exactly those after which hush/flare.py's test for a loop is true."""
    import random
    from hush.beam import loop_ends
    from hush.flare import loops
    rng = random.Random(0)
    for _ in range(3000):
        ids = [rng.randrange(3) for _ in range(rng.randrange(0, 14))]
        if rng.random() < .5: ids = ids[:4] * 3
        assert loop_ends(np.array(ids, dtype=np.int64)) == {t for t in range(3) if loops(ids + [t])}


def test_pace_finds_the_faster_way_and_notices_a_change():
    p = Pace(); picked = []
    for i in range(140):
        side = p.side_by_side(); picked.append(side)
        p.note(side, (0.01 if side else 0.03) if i < 60 else (0.03 if side else 0.01), 10)
    assert sum(picked[10:60]) >= 44 and sum(picked[100:]) <= 4


@torch.no_grad()
def test_a_scorer_with_weight_zero_is_left_out():
    bs, x = setup(1); ref = bs(x); bs.weights['lm'] = 0.0
    out = FastBeamSearch(bs)(x, nbest=5)
    del bs.full_scorers['lm'], bs.scorers['lm']
    ref = bs(x)
    assert 'lm' not in out[0].scores
    for a, b in list(zip(ref, out))[:5]: assert a.yseq.tolist() == b.yseq.tolist() and abs(float(a.score) - b.score) < 1e-3


@torch.no_grad()
def test_personal_language_model_and_unknown_scorers():
    from hush.plm import attach
    bs, x = setup(2)

    class Favourite:                       # stands in for PersonalLM: changes the log-probabilities, sees the prefix
        def fuse(self, logp, ys):
            out = logp.clone(); out[:, 7] += 1.0 + 0.1 * (ys[:, -1] % 3); return out
    attach(bs, Favourite())
    ref, fast = bs(x), FastBeamSearch(bs)(x, nbest=5)
    for a, b in list(zip(ref, fast))[:5]: assert a.yseq.tolist() == b.yseq.tolist() and abs(float(a.score) - b.score) < 1e-3
    from espnet.nets.scorers.length_bonus import LengthBonus
    bs.scorers['length_bonus'] = LengthBonus(V)
    assert not FastBeamSearch.supports(bs)     # the caller then uses espnet's search


def test_pace_hardly_ever_tries_a_way_that_crawls():
    p = Pace(); shared = 0
    for i in range(1000):
        side = p.side_by_side(); shared += not side
        p.note(side, 0.02 if side else 3.0, 10)
    assert shared == 1


def test_slow_report_names_the_stages():
    from hush.app import slow_report
    s = slow_report(3.2, 0.4, 0.0, 0.1, 8.8, 1.3, ['encoder 1 2.0s, search 6.1s'])
    assert 'queued 0.4s' in s and 'search 6.1s' in s and 'app used 1.3 cores' in s


@torch.no_grad()
def test_depth_keeps_everything_near_the_best():
    for seed in range(6):
        bs, x = setup(seed); fast = FastBeamSearch(bs); full = {tuple(h.yseq.tolist()): h.score for h in fast(x, nbest=30)}
        fast.depth = 4.0; near = {tuple(h.yseq.tolist()): h.score for h in fast(x, nbest=30)}; best = max(full.values())
        want = {k for k, v in full.items() if v > best - 3.99}
        assert want and want <= near.keys() and all(abs(near[k] - full[k]) < 1e-3 for k in want)


class LeftOnTheGPU(torch.Tensor):
    """A tensor that a Mac's GPU still holds: only .to() works, everything else fails as in torch."""
    device = property(lambda self: torch.device('mps'))

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        name = getattr(func, '__name__', '')
        with torch._C.DisableTorchFunctionSubclass():
            if name in ('to', 'cpu'): return args[0].as_subclass(torch.Tensor).clone()
            if name in ('size', 'dim', '__get__'): return func(*args, **(kwargs or {}))
        raise RuntimeError('Expected all tensors to be on the same device, but found at least two devices, mps:0 and cpu!')


@pytest.mark.parametrize('pos', (3, 40))      # inside the table, and beyond its end
def test_reading_after_training_on_the_mac_gpu(pos):
    """model.to('cpu') does not bring the decoder's position table back (a user's crash after 17 minutes of training)."""
    from espnet.nets.pytorch_backend.transformer.embedding import PositionalEncoding
    from hush.beam import DecoderNet
    pe = PositionalEncoding(8, 0.0, max_len=20); net = DecoderNet.__new__(DecoderNet)
    net.dec = types.SimpleNamespace(embed=[torch.nn.Embedding(5, 8), pe]); tokens = torch.tensor([1, 2])
    want = PositionalEncoding(8, 0.0, max_len=100)(net.dec.embed[0](tokens)[:, None].expand(2, pos + 1, 8))[:, pos]
    pe.pe = pe.pe.as_subclass(LeftOnTheGPU)
    assert torch.equal(net.embed(tokens, pos), want) and pe.pe.device.type == 'cpu'
