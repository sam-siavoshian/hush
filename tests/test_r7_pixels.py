import numpy as np
from eval import r7_pixels as P


def test_steps_take_out_a_shift_and_whiten(monkeypatch):
    rng = np.random.default_rng(0); clips = {i: rng.normal(size=(60, 128)) @ np.diag(np.linspace(2, .5, 128)) for i in range(40)}; shift = {'v': 0.}
    monkeypatch.setattr(P.G, 'feats', lambda i, dim, kind: (clips[i] + shift['v']).astype(np.float32)[:, :dim])
    A = sum(P.centred(c).T @ P.centred(c) for c in clips.values()) / 2400; B = sum(P.centred(P.motion(P.centred(c))).T @ P.centred(P.motion(P.centred(c))) for c in clips.values()) / 2400
    monkeypatch.setattr(P, 'stats', lambda: (np.sqrt(np.diag(A)), P.whitener(A), P.whitener(B)))
    for k in P.KINDS:
        shift['v'] = 0.; a = P.feats(3, 64, k); shift['v'] = 5.; assert a.shape == (60, 64) and np.allclose(a, P.feats(3, 64, k), atol=1e-4)      # a person's constant look is gone
    X = np.concatenate([P.feats(i, 64, 'pxwhite') for i in clips]); assert np.allclose(X.T @ X / len(X), np.eye(64), atol=1e-3)


def test_motion_is_the_difference_over_five_frames():
    x = np.arange(10.)[:, None] ** 2; m = P.motion(x); assert len(m) == 10 and m[5, 0] == 49 - 9 and m[0, 0] == 4 and m[9, 0] == 81 - 49
