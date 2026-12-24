"""The learned mouth detector (hush/activity.py). No camera, no lip model, no data: python -m pytest tests/test_activity.py -q"""
import argparse, os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hush import activity as act
from hush.segmenter import MouthActivity


def face(opening=0.0, at=(320, 200), size=1.0):
    """A plain 68-point face; opening: how far the mouth is open, in pixels at size 1."""
    p = np.zeros((68, 2)); p[36:42] = (-32, 0); p[42:48] = (32, 0); p[36] = (-42, 0); p[45] = (42, 0); p[27:36] = (0, 35); p[33] = (0, 42); p[8] = (0, 110 + opening)
    a = np.linspace(np.pi, -np.pi, 12, endpoint=False); p[48:60] = np.c_[28 * np.cos(a), 75 - 9 * np.sin(a) + opening * (np.sin(a) < 0)]
    b = np.linspace(np.pi, -np.pi, 8, endpoint=False); p[60:68] = np.c_[20 * np.cos(b), 75 + (opening / 2) - np.sin(b) * opening / 2]
    return p * size + at


def fed(d, frames, fps=30.0, t0=0.0):
    ev = []
    for i, f in enumerate(frames):
        e = d.update(f, t0 + i / fps)
        if e: ev.append((round(t0 + i / fps, 2), e))
    return ev


class Says:
    """Stands in for the network: log-odds as a function of time, 25 ticks a second."""
    def __init__(self, f): self.f, self.k = f, -1
    def step(self, x): self.k += 1; return self.f(self.k / act.FPS)


def detector(f, **kw):
    d = act.make_activity(); d = act.LearnedActivity(d.net.w, **kw); d.net = Says(f); return d


@pytest.mark.parametrize('fps', [15, 24, 25, 30, 60])
def test_any_camera_rate_gives_25_ticks_a_second_in_order(fps):
    tk = act.Ticker(); t = [q for i in range(fps * 4) for q, _, _ in tk.push(i / fps, face(), None)]
    assert abs(len(t) - 100) <= 2 and np.allclose(np.diff(t), 1 / 25)


def test_ticks_start_again_after_the_camera_stalled():
    tk = act.Ticker(); tk.push(0.0, face()); tk.push(0.033, face())
    assert [q for q, _, _ in tk.push(60.0, face())] == [60.0]    # not 1,500 invented ticks


def test_features_ignore_where_and_how_big_the_face_is_but_not_movement():
    a, b = act.Features(), act.Features(); n = 2 * len(act.POINTS)
    x = [a.step(face(o)) for o in (0, 4, 8)]; y = [b.step(face(o, at=(500, 330), size=1.7)) for o in (0, 4, 8)]
    assert np.allclose(x[2][:2 * n], y[2][:2 * n], atol=0.02) and np.abs(x[2][n:2 * n]).max() > 0.1
    assert a.step(None)[n:2 * n].max() == 0 and np.isfinite(a.last).all()
    assert np.abs(a.step(face(0))[n:2 * n]).max() == 0          # no movement across a lost face
    assert np.abs(a.step(face(0, at=(900, 200)))[n:2 * n]).max() == 0   # nor across a jump to another face


def test_the_numpy_network_is_the_trained_one():
    torch = pytest.importorskip('torch'); torch.manual_seed(0)
    inp, gru, out = torch.nn.Linear(9, 7), torch.nn.GRU(7, 5, batch_first=True), torch.nn.Linear(5, 1); x = torch.randn(1, 40, 9)
    w = {f'{m}.{k}': v.detach().numpy() for m, q in (('inp', inp), ('gru', gru), ('out', out)) for k, v in q.named_parameters()}
    net = act.TinyGRU(dict(w, mu=np.zeros(9), sd=np.ones(9)))
    with torch.no_grad(): want = out(gru(torch.relu(inp(x)))[0])[0, :, 0].numpy()
    assert np.allclose([net.step(v) for v in x[0].numpy()], want, atol=1e-5)


def test_a_sentence_gives_one_start_and_one_stop_and_keeps_the_time_of_the_last_speech():
    d = detector(lambda t: 4.0 if 1 <= t < 3 else -4.0, stop_after_s=0.7)
    ev = fed(d, [face()] * 180); assert [e for _, e in ev] == ['start', 'stop']
    assert 1.0 <= ev[0][0] <= 1.3 and 3.6 <= ev[1][0] <= 3.9 and abs(d.t_last_active - 3.0) < 0.1


def test_a_pause_shorter_than_the_wait_does_not_end_the_take_and_a_twitch_is_no_sentence():
    ev = fed(detector(lambda t: 4.0 if 1 <= t < 2 or 2.5 <= t < 3.5 else -4.0, stop_after_s=0.7), [face()] * 180)
    assert [e for _, e in ev] == ['start', 'stop']
    assert fed(detector(lambda t: 4.0 if 1 <= t < 1.08 else -4.0), [face()] * 90) == []
    assert [e for _, e in fed(detector(lambda t: 4.0 if 1 <= t < 1.3 else -4.0), [face()] * 90)] == ['start', 'discard']


def test_without_a_face_a_take_ends_whatever_the_network_says():
    ev = fed(detector(lambda t: 4.0, stop_after_s=0.7), [face()] * 60 + [None] * 60)
    assert [e for _, e in ev] == ['start', 'stop'] and ev[1][0] < 3.2
    ev = fed(detector(lambda t: 4.0), [face()] * 60 + [None] * 6 + [face()] * 30); assert [e for _, e in ev] == ['start']


def test_a_restless_resting_face_raises_only_the_stop_threshold():
    f = lambda t: 4.0 if 6 <= t < 8 else 1.2                       # at rest just above the usual stop threshold
    assert [e for _, e in fed(detector(f, on=2.0, off=0.5, rest=None), [face()] * 330)] == ['start']         # never ends
    d = detector(f, on=2.0, off=0.5, rest=0.1); ev = fed(d, [face()] * 330)
    assert [e for _, e in ev] == ['start', 'stop'] and ev[0][0] <= 6.3 and d.off < d.off_now <= d.on


def test_the_shipped_weights_are_small_and_a_still_or_shaking_face_does_not_speak():
    assert os.path.getsize(act.WEIGHTS) < 2e6
    d = act.make_activity(); assert isinstance(d, act.LearnedActivity)
    r = np.random.default_rng(0)
    assert fed(d, [face() + r.normal(0, 0.15, (68, 2)) for _ in range(300)]) == []
    assert fed(act.make_activity(), [None] * 100) == []


def test_the_rule_is_the_default_and_the_fallback_when_the_weights_are_missing(monkeypatch, tmp_path):
    a = argparse.Namespace(mouth_detector='rule'); assert isinstance(act.make_activity(a), MouthActivity)
    assert act.make_activity(a, wait_for_commas=True).stop_after_s == 1.3 and act.make_activity(wait_for_commas=True).stop_after_s == 1.3
    from hush.app import parse_args
    assert isinstance(act.make_activity(parse_args([])), MouthActivity) and isinstance(act.make_activity(argparse.Namespace()), MouthActivity)
    assert isinstance(act.make_activity(parse_args(['--mouth-detector', 'learned'])), act.LearnedActivity)
    bad = tmp_path / 'w.npz'; bad.write_bytes(b'not weights')
    for p in (str(tmp_path / 'none.npz'), str(bad)):
        monkeypatch.setattr(act, 'WEIGHTS', p); assert isinstance(act.make_activity(), MouthActivity)


def test_the_silent_test_passes_only_when_both_criteria_fixed_beforehand_hold():
    import hashlib
    from eval import r6_activity_silent as S
    assert hashlib.sha256(open(act.WEIGHTS, 'rb').read()).hexdigest()[:16] == S.FROZEN
    o = lambda false, missed: dict(sentences=100, false=false, missed=missed)
    ok = lambda r, l: all(v for _, v, _ in S.verdict({('silent', 'rule'): r, ('silent', 'learned'): l}))
    assert ok(o(5, 1), o(5, 3)) and not ok(o(5, 1), o(6, 1)) and not ok(o(5, 1), o(0, 4))
