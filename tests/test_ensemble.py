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
