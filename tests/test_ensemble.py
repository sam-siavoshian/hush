import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from hush.ensemble import map_keys, OwnInputDecoder


def test_map_keys():
    sd = {'frontend.trunk.conv1.weight': 1, 'proj_encoder.weight': 2, 'encoder.encoders.0.x': 3, 'decoder.y': 4}
    assert map_keys(sd) == {'encoder.frontend.trunk.conv1.weight': 1, 'encoder.embed.0.weight': 2,
                            'encoder.encoders.0.x': 3, 'decoder.y': 4}


class FakeDecoder:
    def batch_score(self, ys, states, xs):
        return xs, states

    def score(self, y, state, x):
        return x, state


def test_second_decoder_uses_its_own_input():
    d = OwnInputDecoder(FakeDecoder())
    d.x = torch.ones(7, 4)
    xs, _ = d.batch_score(torch.zeros(3, 2, dtype=torch.long), [None] * 3, torch.zeros(3, 9, 5))
    assert xs.shape == (3, 7, 4) and float(xs.sum()) == 3 * 28
    x, _ = d.score(torch.zeros(2), None, torch.zeros(9, 5))
    assert x is d.x


def test_language_model_counts_half_as_much_when_two_models_vote(monkeypatch):
    """And as before with one model, also when a personal model for the first model only turns voting off."""
    import types
    from hush import ensemble, recognizer
    net = types.SimpleNamespace(to=lambda d: net, eval=lambda: net, scorers={})
    monkeypatch.setattr(ensemble, 'build_beam_search', lambda *a: (net, None))
    monkeypatch.setattr(recognizer, 'get_beam_search_decoder', lambda *a: net)
    r = recognizer.Recognizer.__new__(recognizer.Recognizer)
    r.auto_lm, r.voting, r.quantize, r.device, r.beam_search = True, True, False, 'cpu', None
    r.model = r.model2 = r.token_list = None; r.lm_files, r.second_weight = (None, None), 0.5
    r.cfg = dict(beam=20, ctc_weight=0.1, lm_weight=None, penalty=0.0)
    r.set_vocabulary([]); assert r.cfg['lm_weight'] == 0.15
    r._set_voting(False); assert r.cfg['lm_weight'] == 0.3
    r._set_voting(True); assert r.cfg['lm_weight'] == 0.15
    r.auto_lm = False; r.cfg['lm_weight'] = 0.4   # chosen by the caller: kept
    r.set_vocabulary([]); assert r.cfg['lm_weight'] == 0.4
