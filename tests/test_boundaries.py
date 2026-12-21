"""Where a take starts and ends (hush/app.py step/start/release/stop, hush/segmenter.py). No model, no camera:
python -m pytest tests/test_boundaries.py -q"""
import os, sys, queue, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hush import app as happ
from hush.segmenter import MouthActivity

FPS = 30.0


def face(mouth_open=0.0):
    lm = np.zeros((68, 2))
    lm[36:42] = [100, 100]; lm[42:48] = [160, 100]; lm[30] = [130, 140]
    lm[48:68] = np.array([[110 + i * 2, 170] for i in range(20)], dtype=float)
    lm[48] = [110, 170]; lm[54] = [150, 170]; lm[62] = [130, 168]; lm[66] = [130, 168 + mouth_open]
    return lm


def talking(i):
    return face(mouth_open=8.0 * (i % 4 < 2))   # the mouth opens and closes every 4 frames


class FakeTracker:
    """Stands in for MediaPipe: the mouth moves on the frames listed in `moving`."""
    def __init__(self, moving=()):
        self.moving, self.i = set(moving), -1

    def track(self, rgb, t_ms=None):
        self.i += 1
        return (talking(self.i) if self.i in self.moving else face()), None


def make_app(handsfree=False, moving=(), post_roll=happ.POST_ROLL_S):
    h = happ.Hush.__new__(happ.Hush)
    h.a = argparse.Namespace(video='', post_roll=post_roll, handsfree=handsfree)
    h.lm = FakeTracker(moving); h.act = MouthActivity() if handsfree else None
    h.recording = False; h.key_down = False; h.stop_at = None
    h.buf = []; h.preroll = []; h.jobs = queue.Queue(); h.dark_frames = 0; h.train = None
    h.status = 'ready'; h.warn = ''; h.warn_until = 0
    return h


def feed(h, first, last):
    frame = np.full((240, 320, 3), 128, np.uint8)
    for i in range(first, last):
        h.step(i / FPS, frame)


def take(h):
    frames = h.jobs.get_nowait()
    return [round(f[0] * FPS) for f in frames]   # the camera frame numbers in the take


def test_push_to_talk_keeps_video_before_the_press_and_after_the_release():
    h = make_app()
    feed(h, 0, 40); h.start()            # key pressed after frame 39
    feed(h, 40, 70); h.release()         # key let go after frame 69
    assert h.recording and h.jobs.empty()            # still recording: the last word is finishing
    feed(h, 70, 100)
    assert not h.recording
    got = take(h)
    assert got[0] == 40 - happ.PRE_ROLL              # the frames from before the press
    post = got[-1] - 69
    assert abs(post / FPS - happ.POST_ROLL_S) <= 1 / FPS and post >= 1   # ... and after the release
    assert got == list(range(got[0], got[-1] + 1))   # every frame once, in order


def test_post_roll_can_be_turned_off():
    h = make_app(post_roll=0.0)
    feed(h, 0, 40); h.start(); feed(h, 40, 70); h.release()
    assert not h.recording and take(h)[-1] == 69


def test_pressing_again_during_the_post_roll_continues_the_take():
    h = make_app()
    feed(h, 0, 40); h.start(); feed(h, 40, 70); h.release()
    feed(h, 70, 72)
    assert h.recording
    h.stop_at = None                     # what the key listener does on a new press while a take is running
    feed(h, 72, 120)
    assert h.recording and h.jobs.empty()
    h.release(); feed(h, 120, 150)
    got = take(h)
    assert got[0] == 40 - happ.PRE_ROLL and got[-1] > 119


def test_esc_during_the_post_roll_drops_the_take():
    h = make_app()
    feed(h, 0, 40); h.start(); feed(h, 40, 70); h.release()
    h.stop(discard=True); feed(h, 70, 100)
    assert not h.recording and h.jobs.empty() and h.stop_at is None


def test_handsfree_take_has_lead_in_and_only_a_short_still_tail():
    moving = range(60, 120)              # 2 s of mouthing after 2 s of rest
    h = make_app(handsfree=True, moving=moving)
    feed(h, 0, 200)
    assert not h.recording
    got = take(h)
    assert got == sorted(set(got))                         # no frame twice
    assert 60 - happ.PRE_ROLL_HF - 6 <= got[0] <= 60 - 5   # starts well before the first movement
    # ends TAIL_S after the last movement (the segmenter's 5-frame smoothing reaches a few frames past it),
    # not after the whole wait that decided the sentence was over
    assert 119 <= got[-1] <= 119 + 5 + round(happ.TAIL_S * FPS) + 1
    assert got[-1] < 119 + round(MouthActivity().stop_after_s * FPS)
    assert h.jobs.empty()                                  # one take, not two


def test_segmenter_events_and_last_movement():
    act = MouthActivity(); events = []
    for i in range(200):
        ev = act.update(talking(i) if 60 <= i < 120 else face(), i / FPS)
        if ev:
            events.append((ev, i))
    assert [e for e, _ in events] == ['start', 'stop']
    start, stop = events[0][1], events[1][1]
    assert 60 <= start <= 66
    assert 119 / FPS <= act.t_last_active <= 126 / FPS
    assert stop / FPS - act.t_last_active > act.stop_after_s


def test_short_twitch_is_discarded():
    act = MouthActivity(); events = []
    for i in range(150):
        ev = act.update(talking(i) if 60 <= i < 66 else face(), i / FPS)
        if ev:
            events.append(ev)
    assert events in (['start', 'discard'], [])
