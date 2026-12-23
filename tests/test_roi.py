"""Mouth-crop geometry and frame-rate resampling (no model weights): python -m pytest tests/test_roi.py -q"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hush.roi import REF, capture_fps, interpolate, mouth_crops, resample_to_25fps


def test_resample_30_to_25_keeps_duration_and_order():
    ts = 100.0 + np.arange(90) / 30.0          # 3 s at 30 fps, arbitrary clock origin
    idx = resample_to_25fps(ts)
    assert len(idx) == 75 and idx[0] == 0 and np.all(np.diff(idx) >= 1)
    assert np.abs(ts[idx] - ts[0] - np.arange(75) / 25.0).max() <= 0.5 / 30 + 1e-9  # nearest frame


def test_resample_25_is_identity_and_15_repeats_frames():
    assert np.array_equal(resample_to_25fps(np.arange(50) / 25.0), np.arange(50))
    idx = resample_to_25fps(np.arange(30) / 15.0)
    assert len(idx) == 49 and set(np.diff(idx)) <= {0, 1}


def test_capture_fps_ignores_a_few_dropped_frames():
    ts = np.delete(np.arange(120) / 30.0, [10, 11, 50])
    assert abs(capture_fps(ts) - 30) < 0.5
    assert abs(capture_fps(np.arange(40) / 15.0) - 15) < 0.5
    assert capture_fps([0.0]) == 0.0


def test_interpolate_fills_gaps_and_ends():
    a, b = np.zeros((68, 2)), np.full((68, 2), 4.0)
    out = interpolate([None, a, None, None, None, b, None])
    assert np.allclose(out[0], a) and np.allclose(out[3], 2.0) and np.allclose(out[6], b)
    assert interpolate([None, None]) is None


def test_crop_is_centred_on_the_lips_at_the_training_scale():
    """A face twice the reference size, shifted and rotated: the crop must still show the mouth centred."""
    rng = np.random.default_rng(0)
    th = np.radians(8); R = 2.0 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    lm = REF @ R.T + np.array([300.0, 40.0])
    img = np.full((720, 1280), 60, np.uint8)
    cx, cy = lm[48:68].mean(0)
    yy, xx = np.mgrid[:720, :1280]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 < 10 ** 2] = 250       # bright dot on the mouth centre
    T = 20
    crops = mouth_crops([img] * T, [lm + rng.normal(0, 0.3, lm.shape) for _ in range(T)])
    assert crops.shape == (T, 96, 96) and crops.dtype == np.uint8
    ys, xs = np.nonzero(crops[T // 2] > 200)
    assert abs(xs.mean() - 47.5) < 1.5 and abs(ys.mean() - 47.5) < 1.5
    assert 3.5 < np.sqrt(len(xs) / np.pi) < 6.5                 # radius 10 px in the frame -> 5 px at model scale


def test_steady_crops_take_out_jumps_and_keep_slow_movement():
    """Landmarks that jump about on a still, textured face: the picture in the crop jumps, unless it is steadied."""
    import cv2
    from hush.roi import steady_offset, steady_steps
    rng = np.random.default_rng(0); T = 60
    img = cv2.GaussianBlur(rng.integers(0, 255, (400, 500), dtype=np.uint8), (0, 0), 3); img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    lm = REF + np.array([120.0, 80.0]); jump = np.where(np.arange(T)[:, None] % 9 == 4, rng.normal(0, 8, (T, 2)), 0)
    plain, steady = (mouth_crops([img] * T, [lm + j for j in jump], steady=s) for s in (False, True))
    move = lambda c: np.abs(steady_steps(c)).mean()
    assert move(plain) > 1.0 and move(steady) < 0.35 * move(plain)
    drift = np.zeros((T, 2)); drift[1:, 0] = 0.25                 # 6 pixels a second, all the way
    assert np.abs(steady_offset(drift, T // 2)).max() < 0.01


def test_crop_survives_missing_landmarks():
    lm = REF + np.array([200.0, 100.0]); img = np.zeros((480, 640), np.uint8)
    assert mouth_crops([img] * 6, [None, lm, None, lm, None, None]).shape == (6, 96, 96)
    assert mouth_crops([img] * 3, [None, None, None]) is None
