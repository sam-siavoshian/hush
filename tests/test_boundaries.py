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


# ------------------------------------------------------------------ training mode: a start that is refused
class FakeTraining:
    """Stands in for hush.trainer.TrainingSession: starts are allowed from camera frame `allow_from` on."""
    def __init__(self, h, allow_from):
        self.h, self.allow_from, self.stops, self.missed = h, allow_from, 0, 0

    def can_start(self):
        return self.h.lm.i >= self.allow_from

    def on_stop(self):
        self.stops += 1

    def on_missed(self):
        self.missed += 1


def training_app(allow_from, moving=range(60, 150)):
    h = make_app(handsfree=True, moving=moving)
    h.act = MouthActivity(stop_after_s=1.3)
    h.train = FakeTraining(h, allow_from)
    return h


def test_training_a_refused_start_is_retried_and_loses_no_video():
    """The next sentence begins before training mode allows a take (within 0.8 s of the last stop). The segmenter
    reports 'start' only once, so the sentence used to be lost without a word. Now the take starts as soon as it is
    allowed, with the video from the refused start on."""
    h = training_app(allow_from=0); feed(h, 0, 260)
    whole = take(h)                                   # never refused: the reference
    h = training_app(allow_from=85); feed(h, 0, 84)   # refused at frame ~62; allowed from frame 85
    assert not h.recording and h.jobs.empty()
    feed(h, 84, 260)
    assert take(h) == whole                           # the same take, pre-roll included
    assert h.train.stops == 1 and h.train.missed == 0 and h.held is None


def test_training_a_sentence_that_was_never_allowed_is_reported_not_silently_lost():
    h = training_app(allow_from=10 ** 9); feed(h, 0, 260)
    assert h.jobs.empty() and not h.recording
    assert h.train.missed == 1 and h.train.stops == 0
    assert h.held is None                             # and no video is kept waiting


def test_training_a_refused_twitch_is_not_reported():
    h = training_app(allow_from=10 ** 9, moving=range(60, 68)); feed(h, 0, 200)   # too short to be a sentence
    assert h.jobs.empty() and h.train.missed == 0 and h.held is None


def test_training_holds_only_a_few_seconds_of_video_while_refused():
    h = training_app(allow_from=10 ** 9, moving=range(60, 400)); feed(h, 0, 390)
    assert h.held == []                               # gave up holding (paused, or training runs) ...
    feed(h, 390, 500)
    assert h.train.missed == 1                        # ... but it is still reported at its end


# ------------------------------------------------------------------ hands-free: jitter on a small face
def jittery_stream(scale=1.0, px=0.15, seed=0):
    """1 s of rest, 2 s of talking, 3 s of rest at 30 fps; every landmark jitters by `px` pixels (std) whatever the
    size of the face, as a landmark tracker's does. scale 1: a mouth 40 pixels wide."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(180):
        lm = (talking(i) if 30 <= i < 90 else face()) * scale
        out.append(lm + rng.normal(0, px, lm.shape))
    return out


def events(act, lms):
    return [(i, ev) for i, lm in enumerate(lms) for ev in [act.update(lm, i / FPS)] if ev]


def test_resting_jitter_on_a_small_face_does_not_keep_a_take_going():
    """Jitter of a fraction of a pixel is a large share of a 40-pixel mouth: the take used to run on through the rest
    (and into the next sentence). Movement under hush.segmenter.NOISE_PX pixels a frame no longer counts."""
    lms = jittery_stream()
    before = events(MouthActivity(noise_px=0.0, start_ratio=4.0), lms)
    assert [ev for _, ev in before] == ['start']                  # never stopped in 3 s of rest
    now = events(MouthActivity(), lms)
    assert [ev for _, ev in now] == ['start', 'stop']
    assert 0.8 < (now[1][0] - 90) / FPS < 1.2                     # the usual wait after the last movement


def test_the_noise_rule_changes_nothing_on_a_large_face():
    lms = jittery_stream(scale=3.0)                               # a mouth 120 pixels wide, the same jitter in pixels
    a, b = MouthActivity(noise_px=0.0), MouthActivity()
    assert events(a, lms) == events(b, lms) and [ev for _, ev in events(MouthActivity(), lms)] == ['start', 'stop']
    assert a.t_last_active == b.t_last_active


def test_a_sentence_after_a_jittery_rest_still_starts_a_take():
    """Once takes end on a jittery face, the noise floor is learned from the rest. The start threshold is a multiple
    of it (hush.segmenter.START_RATIO) and must stay below quiet speech."""
    quiet = lambda i: face(mouth_open=2.0 * (i % 4 < 2))          # lips that open by 2 pixels: a quiet sentence
    rng = np.random.default_rng(1)
    lms = [(quiet(i) if 400 <= i < 460 else face()) + rng.normal(0, 0.15, (68, 2)) for i in range(520)]
    assert [ev for _, ev in events(MouthActivity(), lms)] == ['start', 'stop']
    assert events(MouthActivity(start_ratio=4.0), lms) == []     # with the old multiple it was never noticed


def test_a_detector_may_ask_for_more_video_from_before_the_start_but_never_gets_the_take_before_twice():
    class At:   # stands in for hush.activity.LearnedActivity: says start and stop on given frames
        PRE_ROLL = 30
        def __init__(self, events): self.events, self.i, self.active, self.t_last_active = events, -1, False, 0.0
        def update(self, lm, t):
            self.i += 1; ev = self.events.get(self.i)
            if ev == 'stop': self.t_last_active = t - 0.7
            return ev
    h = make_app(handsfree=True); h.act = At({60: 'start', 121: 'stop', 131: 'start', 201: 'stop'}); feed(h, 0, 210)
    a, b = take(h), take(h)
    assert a[0] == 60 - 29 and a[-1] <= 121 - 21 + round(happ.TAIL_S * FPS) + 1
    assert b[0] == a[-1] + 1 and 131 - b[0] < 29        # 29 frames back would be inside the first take
    h = make_app(handsfree=True); h.act = At({60: 'start', 121: 'stop'}); del At.PRE_ROLL; feed(h, 0, 130)
    assert take(h)[0] == 60 - happ.PRE_ROLL_HF + 1      # the rule's takes are as before
