import numpy as np
from hush import silent as S


def _clip(T=30, amp=6.0):
    """A dark 'mouth' ellipse that opens and closes on a textured face."""
    rng = np.random.default_rng(0)
    base = (rng.random((96, 96)) * 20 + 120).astype(np.float32)
    import cv2
    base = cv2.GaussianBlur(base, (0, 0), 2)
    out = []
    for t in range(T):
        f = base.copy()
        h = 3 + amp * (0.5 + 0.5 * np.sin(2 * np.pi * t / 10))
        cv2.ellipse(f, (48, 52), (16, int(round(h))), 0, 0, 360, 40, -1)
        out.append(cv2.GaussianBlur(f, (0, 0), 1))
    return np.stack(out).astype(np.uint8)


def test_magnify_changes_measured_movement():
    c = _clip()
    a0 = S.motion_stats(c)['amp']
    assert S.magnify(c, 1.0) is c and S.magnify(c, 1.5).shape == c.shape and S.magnify(c, 1.5).dtype == np.uint8
    assert S.motion_stats(S.magnify(c, 0.5))['amp'] < a0 < S.motion_stats(S.magnify(c, 1.6))['amp']


def test_speed():
    c = _clip(50)
    assert len(S.speed(c, 1.25)) == 40 and len(S.speed(c, 0.8)) == 62 and S.speed(c, 1.0) is c


def test_dtw_follows_a_time_stretch():
    rng = np.random.default_rng(1)
    a = np.cumsum(rng.normal(size=(40, 16)), 0)
    b = a[np.round(np.linspace(0, 39, 60)).astype(int)]
    ia, ib = S.dtw(a, b)
    assert ia[0] == 0 and ib[0] == 0 and ia[-1] == 39 and ib[-1] == 59 and (np.diff(ia) >= 0).all() and (np.diff(ib) >= 0).all()
    assert np.abs(ia - ib * 39 / 59).max() <= 2


def test_mode_map_recovers_a_known_change():
    rng = np.random.default_rng(2)
    D = 12
    A = np.eye(D) + 0.2 * rng.normal(size=(D, D)); shift = rng.normal(size=D)
    voiced = [np.cumsum(rng.normal(size=(50, D)), 0).astype(np.float32) for _ in range(8)]
    silent = [(v - shift) @ np.linalg.inv(A) for v in voiced]            # voiced = silent A + shift
    err = lambda m: np.mean([np.abs(S.apply_mode_map(m, s) - v).mean() for s, v in zip(silent[6:], voiced[6:])])
    none = np.mean([np.abs(s - v).mean() for s, v in zip(silent[6:], voiced[6:])])
    lin = err(S.fit_mode_map(silent[:6], voiced[:6], 'linear', ridge=1e-4))
    assert lin < 0.1 * none
    assert err(S.fit_mode_map(silent[:6], voiced[:6], 'mean')) < none * 1.5
    assert S.apply_mode_map(S.fit_mode_map(silent[:6], voiced[:6], 'affine'), silent[0]).shape == silent[0].shape
