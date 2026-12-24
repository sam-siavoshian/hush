"""The crops must stay on the user's mouth: during a take the app stays with one face, and a take in which the mouth still jumps
to another place is never used for training (docs/research/r6_face_jump.md). No model needed."""
import os, sys, types, threading
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hush import app, autolearn, landmarks, quality


def face(x=100.0, size=1.0):
    """A face whose eyes are 60 * size apart, mouth 40 * size wide, centred at x."""
    lm = np.zeros((68, 2)); lm[36:42] = [-30, 0]; lm[42:48] = [30, 0]
    lm[48:68] = [[-19 + 2 * i, 70] for i in range(20)]; lm[48] = [-20, 70]; lm[54] = [20, 70]
    return lm * size + [x, 100]


def follow(frames, stay):
    """The x of the face the real FaceLandmarks68.track uses in each frame; MediaPipe itself is replaced."""
    f = landmarks.FaceLandmarks68.__new__(landmarks.FaceLandmarks68); f.video_mode = True; f._last_t = -1; f._last = None; it = iter(frames)
    def detect(img, t):
        out = []
        for lm in next(it):
            pts = [types.SimpleNamespace(x=0.0, y=0.0) for _ in range(478)]
            for i, (x, y) in zip(landmarks.MP_TO_68, lm): pts[i] = types.SimpleNamespace(x=x / 640, y=y / 480)
            out.append(pts)
        return types.SimpleNamespace(face_landmarks=out, face_blendshapes=None)
    f.lm = types.SimpleNamespace(detect_for_video=detect); out = []
    for i in range(len(frames)):
        f.stay = stay and i > 0
        lm, _ = f.track(np.zeros((480, 640, 3), np.uint8), i * 33); out.append(None if lm is None else round(float(lm[36:48, 0].mean())))
    return out


USER, OBJECT = face(100), face(400, 1.3)


def test_a_larger_face_that_appears_during_a_take_is_not_followed():
    frames = [[USER], [USER, OBJECT], [OBJECT, face(105)], [face(110)]]
    assert follow(frames, stay=False) == [100, 400, 400, 110]   # as before, and still between takes
    assert follow(frames, stay=True) == [100, 100, 105, 110]


def test_the_user_is_found_again_after_being_hidden():
    assert follow([[USER, face(400, .5)], [face(400, .5)], [], [face(400, .5), face(110)], [face(115), OBJECT]], stay=True) == [100, 400, None, 110, 115]


def test_a_user_who_moved_far_is_followed_as_before():
    assert follow([[USER], [], [face(300)], [face(310)]], stay=True) == [100, None, 300, 310]


def test_face_jump():
    assert quality.face_jump([face(100 + 5 * i) for i in range(20)]) == pytest.approx(5 / 40)      # leaning over
    assert quality.face_jump([USER] * 5 + [None] + [OBJECT] * 2 + [USER] * 5) > quality.MAX_JUMP
    assert quality.face_jump([USER] * 5 + [None] * 3 + [face(110)] * 5) < quality.MAX_JUMP          # lost for a moment, same place
    assert quality.face_jump([]) == quality.face_jump([None, USER, None]) == 0


@pytest.fixture
def take(monkeypatch):
    """take(landmarks, training=...) -> the app after that take. Real _process; crops, reading and typing are stand-ins."""
    def go(lms, training=False):
        h = app.Hush.__new__(app.Hush); h.kept = []; h.typed = []; h.said = []; h.say = lambda m, s=0: h.said.append(m)
        h.a = types.SimpleNamespace(min_confidence=-0.87, no_preview=False, learn=True, tta=False, keep_history=False, repeats=False)
        h.lock = threading.Lock(); h.vocab_dirty = False; h.rescorer = h.ollama = h.pending = h.last = None; h.history = []
        h.train = types.SimpleNamespace(on_clip=lambda c: h.kept.append('cal')) if training else None
        h._crops = lambda frames: (np.zeros((len(lms), 96, 96), np.uint8), lms); h.take_enc = None
        h._recognize = lambda *a: [dict(text='HELLO THERE', score=0, scores=dict(decoder=-0.4), ntok=3)]
        h._type_result = lambda r: (h.typed.append(r['text']), setattr(h, 'last', r))
        monkeypatch.setattr(autolearn, 'save', lambda c, t: h.kept.append('auto')); monkeypatch.setattr(app, 'save_training_pair', lambda c, t, p: h.kept.append(p) or 'k')
        h._process([0]); return h
    return go


GOOD, BAD = [USER] * 30, [USER] * 20 + [OBJECT] * 10


def test_training_refuses_a_take_that_left_the_mouth(take):
    assert take(GOOD, training=True).kept == ['cal']
    h = take(BAD, training=True); assert h.kept == [] and h.status == 'ready' and 'again' in h.said[-1]


def test_dictation_types_such_a_take_but_never_trains_on_it(take):
    h = take(GOOD); h._save_correction(h.last, 'Hello.'); assert h.kept == ['auto', 'fix'] and not h.said
    h = take(BAD); h._save_correction(h.last, 'Hello.')
    assert h.typed and h.kept == [] and not h.last.get('fix') and 'check the text' in h.said[0]


def test_the_app_stays_with_one_face_only_during_a_take():
    h = app.Hush.__new__(app.Hush); seen = []
    h.lm = types.SimpleNamespace(stay=None, track=lambda rgb, t: (seen.append(h.lm.stay), (None, None))[1])
    h.a = types.SimpleNamespace(video=''); h.act = h.train = h.take = h.stop_at = None; h.preroll = []; h.buf = []; h.dark_frames = 0
    for rec in (False, True, False):
        h.recording = rec; h.step(len(seen) / 30, np.zeros((48, 64, 3), np.uint8))
    assert seen == [False, True, False]
