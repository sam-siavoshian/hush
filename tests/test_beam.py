"""hush/beam.py must find the same sentences with the same scores as espnet's beam search (tiny random models)."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pytest, torch
from espnet.nets.batch_beam_search import BatchBeamSearch
from espnet.nets.ctc_prefix_score import CTCPrefixScoreTH
from espnet.nets.pytorch_backend.ctc import CTC as EspnetCTC
from espnet.nets.pytorch_backend.lm.transformer import TransformerLM
from espnet.nets.pytorch_backend.transformer.decoder import Decoder
from espnet.nets.scorers.ctc import CTCPrefixScorer
from hush.beam import CTC, FastBeamSearch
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
    for prune, parallel in ((False, False), (True, False), (True, True)):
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


def test_a_crawling_shared_way_is_given_up_at_once(monkeypatch):
    """With busy cores, threads that share a product crawl: the choice must not cost the first sentence."""
    from hush import beam
    import types
    f = beam.FastBeamSearch.__new__(beam.FastBeamSearch)
    calls = []
    net = types.SimpleNamespace(out=torch.nn.Linear(1, 1), start=lambda x: None, stop=lambda: None, step=lambda *a: None)
    f.parts = dict(a=('net', net, None), b=('net', net, None)); f.bs = types.SimpleNamespace(beam_size=2)
    clock = [0.0]
    monkeypatch.setattr(beam.time, 'perf_counter', lambda: clock[0])
    def with_(parallel, job, shared):
        def run(jobs): calls.append(parallel); clock[0] += 0.01 if parallel else shared
        return job(run)
    for shared, want, n in ((1.0, True, 1), (0.008, True, 15), (0.005, False, 15)):
        monkeypatch.setattr(beam, '_MEASURED', {}); calls.clear()
        f._with = lambda p, job, s=shared: with_(p, job, s)
        assert f._measure(None) is want and calls.count(False) == n
