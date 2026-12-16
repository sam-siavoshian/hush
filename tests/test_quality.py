"""Fast checks (no model weights needed except the tokenizer): python -m pytest tests -q"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hush import quality
from hush.roi import resample_to_25fps


def fake_face(shift=0.0, mouth_open=0.0):
    lm = np.zeros((68, 2))
    lm[36:42] = [100, 100]; lm[42:48] = [160, 100]; lm[30] = [130 + shift, 140]
    lm[48:68] = np.array([[110 + i * 2, 170] for i in range(20)], dtype=float)
    lm[48] = [110, 170]; lm[54] = [150, 170]; lm[62] = [130, 168]; lm[66] = [130, 168 + mouth_open]
    return lm


def test_brightness_untouched_when_normal():
    rng = np.random.default_rng(0)
    c = np.clip(rng.normal(107, 42, (20, 96, 96)), 0, 255).astype(np.uint8)
    assert np.array_equal(quality.fix_brightness(c), c)


def test_brightness_fixes_dark_clip():
    rng = np.random.default_rng(0)
    c = np.clip(rng.normal(30, 10, (20, 96, 96)), 0, 255).astype(np.uint8)
    f = quality.fix_brightness(c)
    assert 95 < f.mean() < 120 and f.std() > 30


def test_yaw_and_turned():
    assert abs(quality.yaw(fake_face())) < 0.01
    assert quality.yaw(fake_face(shift=25)) > 0.3
    assert quality.mostly_turned([fake_face(shift=25)] * 10)
    assert not quality.mostly_turned([fake_face()] * 10)


def test_coverage():
    assert quality.face_coverage([None, fake_face(), fake_face(), None]) == 0.5


def test_split_only_long_clips():
    assert quality.split_points([fake_face()] * 100) == []
    lms = [fake_face(mouth_open=(5 if (i // 10) % 2 else 0)) for i in range(25 * 20)]
    for i in range(240, 260):  # a still pause around 10 s
        lms[i] = fake_face()
    cuts = quality.split_points(lms)
    assert cuts and all(c > 0 for c in cuts)
    pieces = np.diff([0] + cuts + [len(lms)])
    assert pieces.max() <= 9 * 25 + 1


def test_resample_handles_irregular_frames():
    ts = np.cumsum(np.r_[0, np.random.default_rng(1).uniform(0.02, 0.06, 200)])
    idx = resample_to_25fps(ts)
    assert len(idx) == int(np.floor((ts[-1] - ts[0]) * 25)) + 1
    assert idx.min() >= 0 and idx.max() < len(ts) and np.all(np.diff(idx) >= 0)


def test_load_pairs_skips_bad_files():
    from hush.adapt import load_pairs
    d = tempfile.mkdtemp()
    np.save(os.path.join(d, 'a.npy'), np.zeros((30, 96, 96), np.uint8)); open(os.path.join(d, 'a.txt'), 'w').write('hello there')
    np.save(os.path.join(d, 'b.npy'), np.zeros((3, 96, 96), np.uint8)); open(os.path.join(d, 'b.txt'), 'w').write('too short')
    open(os.path.join(d, 'c.npy'), 'w').write('corrupt'); open(os.path.join(d, 'c.txt'), 'w').write('bad file')
    np.save(os.path.join(d, 'd.npy'), np.zeros((30, 96, 96), np.uint8)); open(os.path.join(d, 'd.txt'), 'w').write('   ')
    np.save(os.path.join(d, 'e.npy'), np.zeros((30, 96, 96), np.uint8))  # no text
    assert [t for _, t in load_pairs(d)] == ['hello there']


def test_split_at_every_pause_in_a_multi_sentence_take():
    # three 3 s "sentences" separated by 0.8 s still pauses: 10.6 s in all
    talk = lambda n=75: [fake_face(mouth_open=(5 if (i // 4) % 2 else 0)) for i in range(n)]
    still = [fake_face()] * 20
    lms = talk() + still + talk() + still + talk()
    cuts = quality.split_points(lms)
    assert len(cuts) == 2
    assert 75 <= cuts[0] <= 95 and 170 <= cuts[1] <= 190
    assert quality.split_points(talk(60) + still + talk(60)) == []  # 5.6 s: short takes stay whole


def test_correction_text_is_normalized_for_training():
    from hush.adapt import normalize_text
    assert normalize_text("Hi, I’m late. See you tomorrow?") == "HI I'M LATE SEE YOU TOMORROW"


def test_confidence_two_models():
    from hush.quality import confidence
    one = dict(scores={'decoder': -4.0}, ntok=3)
    two = dict(scores={'decoder': -4.0, 'decoder2': -8.0}, ntok=3)
    assert confidence(one) == -1.0 and confidence(two) == -1.5
