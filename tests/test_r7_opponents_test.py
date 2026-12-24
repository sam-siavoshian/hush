"""Statistics of the test reading, and that it refuses to start before the best readers are named in a push."""
import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval')]
import numpy as np, pytest
import r7_opponents_test as T


def people(shift, n=10, seed=0):
    r = np.random.default_rng(seed); return {f's{s}_{v}_c{k:05d}': float(r.random() < 0.3 + 0.02 * s + shift) for s in range(1, n + 1) for k in range(15) for v in 'pl'}


def test_a_real_difference_and_none():
    a, b = people(0.3), people(0., seed=1); x = T.compare(a, b, 2000); assert x['low'] > 0 and x['p'] < 0.05 and x['mean'] == pytest.approx(np.mean(list(x['people'].values())))
    assert T.compare(a, a, 500) == dict(mean=0., low=0., high=0., people={f's{s}': 0. for s in range(1, 11)}, p=1.)


def test_interval_covers():
    hit = 0
    for k in range(60):
        r = np.random.default_rng(k); m = r.normal(0, .1, 10); a = {f's{s}_{v}_c{q}': float(m[s] + r.normal(0, .3)) for s in range(10) for q in range(15) for v in 'pl'}; x = T.compare(a, n=400, seed=k); hit += x['low'] <= 0 <= x['high']
    assert hit >= 48                                                                              # somewhat under 95%, as the plan says: ten people


def test_average_over_turns(): assert T.average([{'s1_p_a': 1., 's1_p_b': 0.}, {'s1_p_a': 0.}]) == {'s1_p_a': .5, 's1_p_b': 0.}


def test_gate_is_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(T, 'NAMED', 'docs/research/not_there.json')
    with pytest.raises(SystemExit): T.gate(fetch=False)
