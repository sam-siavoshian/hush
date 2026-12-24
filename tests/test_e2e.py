"""End to end through the real app (hush/app.py Hush.run) on real face video, headless (eval/e2e_harness.py):
real camera reader (VideoFileCamera), real MediaPipe landmarks, real takes, worker, typing, alternatives, word fixes, teach,
autolearn, training and study sessions. Only the lip-reading model is a stand-in that reports how many frames it
got, so the whole file runs in 2-4 minutes. The same harness with the real models: eval/e2e_run.py.

    python -m pytest tests/test_e2e.py -q

Every run uses a temporary HOME; the real ~/.hush is never opened (checked by an audit hook)."""
import os, sys, re, glob, threading, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest

from eval import e2e_harness as H

pytestmark = pytest.mark.skipif(not glob.glob(f'{H.CREMAD}/1001_*.flv'), reason='needs the CREMA-D videos')
FRAME = 1 / 29.97


@pytest.fixture(scope='module')
def streams(tmp_path_factory):
    d = tmp_path_factory.mktemp('streams')
    keys = H.cremad_keys('1001')
    out = {'three': H.build_stream(str(d / 'three.avi'), keys[:3])}
    # training mode waits 1.3 s of stillness, then 0.8 s before the next take: someone reading the next prompt
    out['slow'] = H.build_stream(str(d / 'slow.avi'), keys[3:6], rest_s=3.0)
    # 40 s of one person talking (12 sentences, shorter rests): for the 30 s limit
    out['long'] = H.build_stream(str(d / 'long.avi'), keys, rest_s=1.2)
    # 36 s of talking without a pause long enough to end a hands-free take
    out['nonstop'] = H.build_stream(str(d / 'nonstop.avi'), keys * 3, rest_s=0, trim=(0.15, 0.25))
    return out


@pytest.fixture
def home(tmp_path):
    h = tmp_path / 'home'; h.mkdir()
    yield str(h)
    assert H.privacy_violations() == [], 'the real ~/.hush was touched'


class Rec(H.FakeRecognizer):
    pass


class Unsure(Rec):
    conf = -2.0


def run(home, stream, argv=(), script=None, recognizer=Rec, answers=(), **cam):
    cam = H.ScriptedCamera(stream['path'], **cam)
    r = H.Run(list(argv), cam, home, recognizer=recognizer, answers=answers, timeout=180)
    with r:
        if script:
            script(r, cam, stream['sentences'])
        r.go()
    assert not r.hung, 'the app hung'
    assert r.crash is None, r.crash
    assert cam.error is None, cam.error
    return r


def ptt(r, cam, sents, early=0.3, late=0.05):
    """The usual way: press a little before the first sound, let go right after the last one."""
    for s in sents:
        cam.at(s['on'] - early, r.press, 'press').at(s['off'] + late, r.release, 'release')


def frames_in(text):
    return [int(n) for n in re.findall(r'Take of (\d+) frames', text)]


def files(home, sub, ext='.txt'):
    return sorted(glob.glob(os.path.join(home, '.hush', sub, '*' + ext)))


# ------------------------------------------------------------------------------------------------ push-to-talk
def test_push_to_talk_types_every_sentence_with_pre_and_post_roll(home, streams):
    from hush import app
    r = run(home, streams['three'], script=ptt)
    sents = streams['three']['sentences']
    assert len(r.takes) == 3 and len(frames_in(r.screen.text)) == 3
    assert r.screen.text.endswith('frames. ') and r.typed_while_held() == []
    for take, s in zip(r.takes, sents):
        press, rel = s['on'] - 0.3, s['off'] + 0.05
        assert abs(take['t0'] - (press - app.PRE_ROLL * FRAME)) < 1.5 * FRAME        # 9 frames from before the press
        assert rel + app.POST_ROLL_S - FRAME <= take['t1'] <= rel + app.POST_ROLL_S + 1.5 * FRAME  # 0.23 s after
        assert np.all(np.diff(take['times']) > 0)                                       # every frame once, in order
    assert [m for _, m in r.messages] == []
    # confident sentences are kept for training from use, labelled with what was typed
    auto = files(home, 'auto')
    assert len(auto) == 3 and open(auto[0]).read().startswith('Take of')


def test_press_again_during_the_post_roll_continues_the_take(home, streams):
    def script(r, cam, s):
        cam.at(s[0]['on'] - 0.3, r.press).at(s[0]['off'], r.release)
        cam.at(s[0]['off'] + 0.1, r.press)            # within the 0.23 s post-roll
        cam.at(s[1]['off'] + 0.05, r.release)
    r = run(home, streams['three'], script=script)
    assert len(r.takes) == 1, r.takes
    t = r.takes[0]
    s = streams['three']['sentences']
    assert t['t0'] < s[0]['on'] and t['t1'] > s[1]['off']


def test_press_right_after_the_post_roll_starts_a_new_take(home, streams):
    from hush import app
    def script(r, cam, s):
        cam.at(s[0]['on'] - 0.3, r.press).at(s[0]['off'], r.release)
        cam.at(s[0]['off'] + app.POST_ROLL_S + 2 * FRAME, r.press)
        cam.at(s[1]['off'] + 0.05, r.release)
    r = run(home, streams['three'], script=script)
    assert len(r.takes) == 2 and len(frames_in(r.screen.text)) == 2


def test_a_tap_is_too_short_and_types_nothing(home, streams):
    def script(r, cam, s):
        cam.at(s[0]['on'], r.press).at(s[0]['on'] + 0.05, r.release)
    r = run(home, streams['three'], script=script, recognizer=Rec)
    assert r.screen.text == ''
    # 0.3 s of pre-roll + 0.05 s + 0.23 s of post-roll is under the 0.6 s minimum
    assert any('Too short' in m for _, m in r.messages)


def test_the_talk_key_is_never_held_while_typing(home, streams):
    # the next sentence is started while the last one is still being read: its text waits for the key to go up
    class Slow(Rec):
        def __call__(self, crops, nbest=10, tta=False, **kw):
            if self.warm.is_set():
                time.sleep(0.6)
            return super().__call__(crops, nbest, tta, **kw)
    def script(r, cam, s):
        cam.at(s[0]['on'] - 0.3, r.press).at(s[0]['off'], r.release)
        cam.at(s[0]['off'] + 0.4, r.press).at(s[1]['off'], r.release)
    r = run(home, streams['three'], script=script, recognizer=Slow, realtime=True)
    assert len(frames_in(r.screen.text)) == 2
    assert r.typed_while_held() == []


# ------------------------------------------------------------------------------------------------ 30 s limit
def test_the_30_second_limit_cuts_a_take_and_keeps_listening(home, streams):
    long = streams['long']
    end = long['sentences'][-1]['off'] + 0.05
    assert end > 34
    def script(r, cam, s):
        cam.at(0.5, r.press).at(end, r.release)
    r = run(home, long, script=script)
    assert r.takes[0]['t1'] - r.takes[0]['t0'] == pytest.approx(30, abs=2 * FRAME)
    # the key was still held: what was mouthed after the cut is a take of its own, not lost
    assert len(r.takes) == 2, r.takes
    assert r.takes[1]['t1'] >= end
    assert r.typed_while_held() == []
    assert not files(home, 'auto', '.npy') or all(len(np.load(f)) <= 250 for f in files(home, 'auto', '.npy'))


def test_releasing_the_key_on_the_frame_the_limit_ends_the_take(home, streams):
    long = streams['long']
    def script(r, cam, s):
        cam.at(0.5, r.press)
        # the frame on which the 30 s limit ends the take: let go there (inline events run just before that frame)
        cam.at(0.5 - 9 * FRAME + 30 + FRAME, r.release)
        cam.at(s[-2]['on'] - 0.3, r.press).at(s[-2]['off'] + 0.05, r.release)
    r = run(home, long, script=script)
    assert r.takes[-1]['t0'] > 30
    assert len(r.takes) in (2, 3)
    assert r.app.stop_at is None and not r.app.recording


# ------------------------------------------------------------------------------------------------ hands-free
@pytest.mark.parametrize('detector', ['rule', 'learned'])
def test_hands_free_finds_each_sentence_and_trims_the_wait(home, streams, detector):
    from hush import app
    r = run(home, streams['three'], argv=['--handsfree', '--mouth-detector', detector])
    sents = streams['three']['sentences']
    assert len(r.takes) == 3, r.takes
    for take, s in zip(r.takes, sents):
        assert take['t0'] < s['on'] and take['t1'] > s['off']
        # the still wait before the stop (0.8 s) is not read: at most TAIL_S after the last movement
        assert take['t1'] < s['end'], (take, s)
    assert len(frames_in(r.screen.text)) == 3


@pytest.mark.parametrize('detector', ['rule', 'learned'])
def test_hands_free_past_the_30_second_limit_keeps_listening(home, streams, detector):
    st = streams['nonstop']
    assert st['duration'] > 33
    r = run(home, st, argv=['--handsfree', '--mouth-detector', detector])
    assert len(r.takes) >= 2, r.takes
    long = [t for t in r.takes if t['t1'] - t['t0'] > 29.9]
    assert long, r.takes
    after = r.takes[r.takes.index(long[0]) + 1]
    assert after['t0'] - long[0]['t1'] < 0.05                 # the next take starts on the very next frame
    assert after['t1'] >= st['sentences'][-1]['off']           # ... and the rest is read


@pytest.mark.parametrize('detector', ['rule', 'learned'])
def test_hands_free_face_lost_mid_take(home, streams, detector):
    s = streams['three']['sentences'][1]
    r = run(home, streams['three'], argv=['--handsfree', '--mouth-detector', detector], blackout=[(s['on'] + 0.1, s['off'] + 0.5)])
    assert any('Face lost' in m or 'No face' in m for _, m in r.messages) or len(frames_in(r.screen.text)) >= 2


# ------------------------------------------------------------------------------------------------ face, fps
def test_face_lost_for_most_of_a_take_types_nothing_for_it(home, streams):
    s = streams['three']['sentences'][1]
    r = run(home, streams['three'], script=ptt, blackout=[(s['on'] - 0.25, s['off'] + 0.25)])
    assert any('Face lost' in m for _, m in r.messages)
    assert len(frames_in(r.screen.text)) == 2          # the other two sentences are typed


def test_a_short_face_dropout_is_bridged(home, streams):
    s = streams['three']['sentences'][1]
    r = run(home, streams['three'], script=ptt, blackout=[(s['on'] + 0.2, s['on'] + 0.4)])
    assert not any('Face lost' in m for _, m in r.messages)
    assert len(frames_in(r.screen.text)) == 3


def test_low_frame_rate_warns(home, streams):
    r = run(home, streams['three'], script=ptt, every=2)      # a camera delivering 15 fps
    warn = [m for _, m in r.messages if 'frames per second' in m]
    assert warn and 'Only 15 frames' in warn[0]
    assert len(frames_in(r.screen.text)) == 3


def test_full_frame_rate_does_not_warn(home, streams):
    r = run(home, streams['three'], script=ptt)
    assert not any('frames per second' in m for _, m in r.messages)


# ------------------------------------------------------------------------------------------------ fixing results
def typed_once(r, n=1):
    return r.typed_count(n)


def test_choosing_an_alternative_replaces_it_and_saves_a_correction(home, streams):
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        cam.key_at(s[0]['off'] + 0.5, '2', wait=r.typed_count(1))
    r = run(home, streams['three'], script=script)
    n = frames_in(r.takes[0]['typed'][0])[0]
    assert r.screen.text == f'Other guess 2 of {n}. '
    fixes = files(home, 'calib')
    assert len(fixes) == 1 and open(fixes[0]).read() == f'Other guess 2 of {n}'
    assert files(home, 'auto') == []                  # the clip kept from use was moved, not doubled
    assert r.app.history == [f'Other guess 2 of {n}.']
    assert r.app.last['alts'][0] == f'Take of {n} frames.'


def test_teach_types_the_correction_and_learns_rare_words(home, streams):
    def script(r, cam, s):
        ptt(r, cam, s[:2])
        cam.key_at(s[1]['off'] + 0.5, 't', wait=r.typed_count(2))
    r = run(home, streams['three'], script=script, answers=["I'm meeting Szczepanski tomorrow"])
    assert r.questions and 'What did you actually say' in r.questions[0]
    first = r.takes[0]['typed'][0]
    assert r.screen.text == first + "I'm meeting Szczepanski tomorrow. "
    fixes = files(home, 'calib')
    assert len(fixes) == 1 and open(fixes[0]).read() == "I'm meeting Szczepanski tomorrow"
    assert len(files(home, 'auto')) == 1             # the first sentence's clip stays, the corrected one moved
    vocab = open(os.path.join(home, '.hush', 'vocabulary.txt')).read().lower()
    assert 'szczepanski' in vocab
    assert r.app.history[-1] == "I'm meeting Szczepanski tomorrow."


def test_correcting_the_same_sentence_twice_keeps_only_the_last_correction(home, streams):
    """A second correction (another alternative, or t after 1-3) replaces the first one's training clip: the same
    video must not be saved twice with two different texts."""
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        cam.key_at(s[0]['off'] + 0.5, '1', wait=r.typed_count(1))
        cam.key_at(s[0]['off'] + 0.6, '2', wait=r.typed_count(2))
        cam.key_at(s[0]['off'] + 0.7, 't', wait=r.typed_count(3))
    r = run(home, streams['three'], script=script, answers=['What I really said'])
    assert r.screen.text == 'What I really said. '
    fixes = files(home, 'calib')
    assert [open(f).read() for f in fixes] == ['What I really said']
    assert files(home, 'auto') == []


def test_correcting_an_unsure_result_twice_keeps_only_the_last_correction(home, streams):
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        cam.key_at(s[0]['off'] + 0.5, '1', wait=lambda: r.app.pending is not None)
        cam.key_at(s[0]['off'] + 0.6, '2', wait=r.typed_count(1))
    r = run(home, streams['three'], script=script, recognizer=Unsure)
    fixes = files(home, 'calib')
    assert len(fixes) == 1 and open(fixes[0]).read() + '. ' == r.screen.text


def test_teach_answered_after_a_newer_sentence_leaves_the_newer_one_alone(home, streams):
    """The talk key works while the terminal question waits: if another sentence was typed before the answer, the
    backspaces would delete that newer sentence. The correction is still saved for the sentence it was about."""
    holder = {}
    def answer():
        r = holder['r']; t = time.monotonic()
        while len(r.screen.typed()) < 2 and time.monotonic() - t < 60:
            time.sleep(0.01)
        return 'What I meant the first time'
    def script(r, cam, s):
        holder['r'] = r
        ptt(r, cam, s[:2])
        cam.key_at(s[0]['off'] + 0.4, 't', wait=r.typed_count(1))
    r = run(home, streams['three'], script=script, answers=[answer])
    first, second = r.takes[0]['typed'][0], r.takes[1]['typed'][0]
    assert r.screen.text == first + second                    # nothing deleted
    assert any('left as it is' in m for _, m in r.messages)
    fixes = files(home, 'calib')
    assert [open(f).read() for f in fixes] == ['What I meant the first time']
    n = frames_in(first)[0]
    assert len(np.load(fixes[0][:-4] + '.npy')) == n          # the clip of the first sentence
    assert r.app.history == [first.strip(), second.strip()]


def test_no_learn_saves_nothing(home, streams):
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        cam.key_at(s[0]['off'] + 0.5, '1', wait=r.typed_count(1))
    run(home, streams['three'], argv=['--no-learn'], script=script)
    assert files(home, 'auto') == [] and files(home, 'calib') == []


def test_an_unsure_result_waits_for_enter(home, streams):
    def script(r, cam, s):
        ptt(r, cam, s[:2])
        cam.key_at(s[0]['off'] + 0.5, 13, wait=lambda: r.app.pending is not None)
    r = run(home, streams['three'], script=script, recognizer=Unsure)
    assert len(frames_in(r.screen.text)) == 1 and r.app.pending is not None   # the second still waits
    assert files(home, 'auto') == []                  # unsure results are not kept as training clips


def test_an_unsure_result_can_be_dropped_or_replaced(home, streams):
    def script(r, cam, s):
        ptt(r, cam, s[:2])
        cam.key_at(s[0]['off'] + 0.5, 27, wait=lambda: r.app.pending is not None)
        cam.key_at(s[1]['off'] + 0.5, '1', wait=lambda: r.app.pending is not None and r.app.status != 'dropped')
    r = run(home, streams['three'], script=script, recognizer=Unsure)
    assert r.screen.text.startswith('Other guess 1 of') and r.screen.text.count('.') == 1
    assert len(files(home, 'calib')) == 1


class FirstUnsure(Rec):
    """Unsure about the first sentence only."""
    def __call__(self, crops, nbest=10, tta=False, **kw):
        first = self.warm.is_set() and not getattr(self, 'had_first', False)
        if self.warm.is_set(): self.had_first = True
        self.conf = -2.0 if first else -0.2
        return super().__call__(crops, nbest, tta, **kw)


def test_an_unsure_result_is_not_wiped_by_the_next_sentence(home, streams):
    """Mouthing on without answering a "Not sure": the next sentence is typed, and the unsure one used to vanish
    without a word. It stays selectable, the user is told, and Enter still types it."""
    def script(r, cam, s):
        ptt(r, cam, s[:2])
        cam.key_at(s[2]['on'], 13, wait=r.typed_count(1))      # Enter, after the second sentence was typed
    r = run(home, streams['three'], script=script, recognizer=FirstUnsure)
    first, second = [frames_in(f'Take of {n} frames')[0] for n in r.app.rec.calls[1:3]]
    assert [s for _, s, _ in r.screen.typed()] == [f'Take of {second} frames. ', f'Take of {first} frames. ']
    assert any('still waits' in m for _, m in r.messages)
    assert r.app.pending is None
    assert r.app.history == [f'Take of {second} frames.', f'Take of {first} frames.']


def test_an_unsure_result_survives_the_next_sentence_until_esc(home, streams):
    seen = {}
    def script(r, cam, s):
        ptt(r, cam, s[:2])
        cam.at(s[2]['on'], lambda: seen.update(pending=r.app.pending), wait=r.typed_count(1))
        cam.key_at(s[2]['on'] + 0.1, 27, wait=r.typed_count(1))
    r = run(home, streams['three'], script=script, recognizer=FirstUnsure)
    assert seen['pending'] is not None and seen['pending']['text'].startswith('Take of')
    assert r.app.pending is None and len(frames_in(r.screen.text)) == 1


def test_a_second_unsure_result_says_which_one_it_replaced(home, streams):
    r = run(home, streams['three'], script=lambda r, cam, s: ptt(r, cam, s[:2]), recognizer=Unsure)
    first = r.app.rec.calls[1]
    assert any(m == f'Dropped the earlier unsure sentence: Take of {first} frames.' for _, m in r.messages)
    assert r.app.pending is not None and r.screen.text == ''


# ------------------------------------------------------------------------------------------------ word-level fixes
WORD_LIST = [('WE CHANGED THE CALENDAR FOR THE NEW GUYS', -5.0), ('WE CHANGE THE CALENDAR FOR THE NEW GUYS', -6.0),
             ('WE CHANGED THE CALENDAR OF THE NEW GUYS', -7.0), ('WE CHANGED THE CALENDAR FOR THE NEW GUY', -8.0)]


class Words(Rec):
    """A realistic list: the alternatives differ from the first guess in one word each."""
    def __call__(self, crops, nbest=10, tta=False, **kw):
        super().__call__(crops, nbest, tta, **kw)
        self.asked = nbest
        sc = self.conf * (self.ntok + 1)
        return [dict(text=t, score=s, scores=dict(decoder=sc), ntok=self.ntok) for t, s in WORD_LIST][:nbest]


class UnsureWords(Words):
    conf = -2.0


def keys(cam, t, seq, wait):
    for i, k in enumerate(seq):
        cam.key_at(t + 0.02 * i, k, wait=wait)


def backspaces(r, since):
    return sum(1 for _, kind, k, _ in r.screen.log[since:] if kind == 'press' and k == H.Key.backspace)


def test_tab_and_x_fix_one_word_and_retype_only_from_that_word(home, streams):
    from hush import wordnet
    marks = {}
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        cam.at(s[0]['off'] + 0.45, lambda: marks.update(n=len(r.screen.log)), wait=r.typed_count(1))
        keys(cam, s[0]['off'] + 0.5, [9, 'x'], r.typed_count(1))              # Tab: "changed" is in doubt; x: "change"
    r = run(home, streams['three'], script=script, recognizer=Words)
    assert r.screen.text == 'We change the calendar for the new guys. '
    assert r.app.rec.asked >= wordnet.DEPTH
    typed = [s for _, s, _ in r.screen.typed()]
    assert typed == ['We changed the calendar for the new guys. ', ' the calendar for the new guys. ']
    assert backspaces(r, marks['n']) == len('d the calendar for the new guys. ')   # "We change" was never touched
    fixes = files(home, 'calib')
    assert [open(f).read() for f in fixes] == ['We change the calendar for the new guys']
    assert files(home, 'auto') == []                  # the clip kept from use was moved, not doubled
    assert r.app.history == ['We change the calendar for the new guys.']
    assert r.app.last['words_ms'] < 50                # building the slots is not felt


def test_several_word_fixes_and_a_typed_word_make_one_training_pair(home, streams):
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        seq = [9, 'x', 9, 'x', '.', '.', '.', 'e'] + list('quiet tactics') + [13]
        keys(cam, s[0]['off'] + 0.5, seq, r.typed_count(1))
    r = run(home, streams['three'], script=script, recognizer=Words)
    # q, t, c and space were letters of the word, not quit / teach / copy-only / start recording
    assert r.screen.text == 'We change the calendar of the new quiet tactics. '
    assert len(r.takes) == 1 and r.questions == [] and not r.app.typist.copy_only
    fixes = files(home, 'calib')
    assert [open(f).read() for f in fixes] == ['We change the calendar of the new quiet tactics']
    assert files(home, 'auto') == []
    assert r.app.history == ['We change the calendar of the new quiet tactics.']


def test_esc_cancels_a_typed_word_and_the_old_keys_work_after_word_fixes(home, streams):
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        seq = [9, 'e', 'z', 'z', 27,          # typing cancelled: nothing changes
               27,                            # nothing selected any more
               'x',                           # so x does nothing
               '2',                           # the second sentence alternative, as before
               9, 'x']                        # and its words can be fixed: "changed" is still in doubt in it
        keys(cam, s[0]['off'] + 0.5, seq, r.typed_count(1))
    r = run(home, streams['three'], script=script, recognizer=Words)
    assert r.screen.text == 'We change the calendar of the new guys. '
    fixes = files(home, 'calib')
    assert len(fixes) == 1 and open(fixes[0]).read() + '. ' == r.screen.text
    assert any('Select a word first' in m for _, m in r.messages)


def test_word_fixes_on_an_unsure_sentence_are_typed_and_saved_on_enter(home, streams):
    seen = {}
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        waiting = lambda: r.app.pending is not None
        keys(cam, s[0]['off'] + 0.5, [9, 'x'], waiting)
        cam.at(s[0]['off'] + 0.7, lambda: seen.update(text=r.screen.text, pending=r.app.pending['text'],
                                                      fixes=files(home, 'calib')),
               wait=lambda: r.app.pending is not None and r.app.pending.get('edited'))
        cam.key_at(s[0]['off'] + 0.8, 13, wait=lambda: 'text' in seen)
    r = run(home, streams['three'], script=script, recognizer=UnsureWords)
    assert seen == dict(text='', pending='We change the calendar for the new guys.', fixes=[])   # nothing typed before Enter
    assert r.screen.text == 'We change the calendar for the new guys. ' and r.app.pending is None
    assert [open(f).read() for f in files(home, 'calib')] == ['We change the calendar for the new guys']


def test_no_learn_saves_no_word_fix(home, streams):
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        keys(cam, s[0]['off'] + 0.5, [9, 'x'], r.typed_count(1))
    r = run(home, streams['three'], argv=['--no-learn'], script=script, recognizer=Words)
    assert r.screen.text == 'We change the calendar for the new guys. '
    assert files(home, 'auto') == [] and files(home, 'calib') == []


# ------------------------------------------------------------------------------------------------ context
class StubRescorer:
    """Records what the app gives the context re-ranker and prefers the last guess (to see the order is used)."""
    def __init__(self, name):
        self.calls = []; self.primed = []

    def rerank(self, nbest, context=''):
        self.calls.append((context, [h['text'] for h in nbest]))
        return nbest[::-1] if context else nbest

    def prime(self, context):
        self.primed.append(context)


def test_context_reranking_gets_what_was_typed_before(home, streams, monkeypatch):
    import hush.llm
    monkeypatch.setattr(hush.llm, 'NBestRescorer', StubRescorer)
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        cam.key_at(s[0]['off'] + 0.5, '1', wait=r.typed_count(1))     # a correction changes the context
        ptt(r, cam, s[1:2])
    r = run(home, streams['three'], argv=['--context'], script=script)
    rs = r.app.rescorer
    assert isinstance(rs, StubRescorer)
    assert rs.calls[0][0] == ''                               # nothing written yet
    fixed = r.app.history[0]
    assert fixed.startswith('Other guess 1')
    assert rs.calls[1][0] == fixed                            # the corrected sentence is the context
    assert r.screen.text.split('. ')[1].startswith('Other guess')   # the re-ranked order was typed


def test_joined_pieces_keep_comparable_scores(home):
    """A take longer than 6 s is read in pieces and joined; the joined guesses must carry scores on the same scale,
    or the context re-ranker (which adds to the score) always prefers an alternative over the best guess."""
    import argparse
    from hush import app
    h = app.Hush.__new__(app.Hush)
    h.a = argparse.Namespace(tta=False)

    class R:
        def __call__(self, crops, nbest=10, tta=False, **kw):
            v = int(crops[0, 0, 0])
            return [dict(text=f'P{v} H{i}', score=-10.0 * (v + 1) - i, scores=dict(decoder=-0.2 * 6 - i), ntok=5)
                    for i in range(4)]
    h.rec = R()
    crops = np.zeros((300, 96, 96), np.uint8); crops[150:] = 1
    lms = [None] * 300
    orig = app.quality.read_spans
    app.quality.read_spans = lambda lm: [(0, 150), (150, 300)]
    try:
        nb = h._recognize(crops, lms)
    finally:
        app.quality.read_spans = orig
    assert nb[0]['text'] == 'P0 H0. P1 H0'
    # every alternative differs from the best in one piece: its score is the best's minus that piece's loss
    for alt in nb[1:]:
        assert alt['score'] < nb[0]['score']
        loss = sum(int(i) for i in re.findall(r'H(\d)', alt['text']))   # guess i of a piece scores i below its best
        assert alt['score'] == pytest.approx(nb[0]['score'] - loss)


@pytest.mark.skipif(not os.path.exists(f'{H.TAKES}/1001_ITS_NEU_XX.npz'), reason='needs the cached CREMA-D landmarks')
def test_a_long_pause_inside_a_take_is_not_read_as_a_piece_of_its_own():
    """Holding the key across two sentences with 2.5 s of rest between them (real landmarks of CREMA-D 1001 ITS +
    IWL, the rest as in eval/bound_lib.cremad_stream). In the app with the real models this take used to come out as
    "I think I've seen this before. What's going on. I would like a new alarm clock." and, the invented middle
    piece being the least confident, the whole take was held back as "not sure". quality.read_spans leaves the
    still video of a pause out (eval/seg_pause.py); the old cuts (quality.split_points) still show the problem."""
    import json
    from hush import quality
    from hush.roi import resample_to_25fps
    al = json.load(open(H.ALIGN))

    def lm_of(k):
        z = np.load(f'{H.TAKES}/{k}.npz')
        return [None if np.isnan(l).any() else l for l in z['lm']], float(z['fps'])
    ka, kb = '1001_ITS_NEU_XX', '1001_IWL_NEU_XX'
    a, fps = lm_of(ka); b, _ = lm_of(kb)
    off_a = al[ka]['off']
    run = H._rest_run(ka, len(a), fps, True, off_a + 0.3); loop = run[-2::-1] + run[1:]
    rest = [a[loop[i % len(loop)]] for i in range(int(np.ceil((2.5 - (len(a) / fps - off_a)) * fps)))]
    lms = a + rest + b
    ts = np.arange(len(lms)) / fps
    t_b = (len(a) + len(rest)) / fps
    t0, t1 = al[ka]['on'] - 0.6, t_b + al[kb]['off'] + 0.28          # pressed 0.3 s early, the 9-frame pre-roll
    idx = [i for i in range(len(ts)) if t0 <= ts[i] <= t1]
    take = [lms[idx[j]] for j in resample_to_25fps(ts[idx])]
    end_a, start_b = (off_a - t0) * 25, (t_b + al[kb]['on'] - t0) * 25
    in_rest = lambda pieces: [p for p in pieces if p[0] >= end_a and p[1] <= start_b]
    cuts = quality.split_points(take)
    assert in_rest(zip([0] + cuts, cuts + [len(take)]))        # the old cuts: a piece of nothing but rest
    spans = quality.read_spans(take)
    assert not in_rest(spans), (spans, end_a, start_b)
    assert len(spans) == 2                                      # one piece per sentence ...
    assert spans[0][0] == 0 and spans[1][1] == len(take)        # ... the take's own start and end untouched
    assert spans[0][1] >= end_a + 0.2 * 25 and spans[1][0] <= start_b - 0.2 * 25   # with room around each sentence
    assert spans[1][0] - spans[0][1] > 25                       # and over a second of rest not read at all


def test_a_still_piece_does_not_set_the_take_confidence(home):
    """A take of two sentences with a long rest between them: the rest is not given to the model, so it cannot be the
    least confident piece that holds the whole take back as "Not sure"."""
    import argparse
    from hush import app, quality
    from tests.test_boundaries import face, talking
    h = app.Hush.__new__(app.Hush)
    h.a = argparse.Namespace(tta=False)
    seen = []

    class R:
        def __call__(self, crops, nbest=10, tta=False, **kw):
            still = int(crops[0, 0, 0]) == 9          # the rest is marked in the pixels
            seen.append((len(crops), still))
            conf = -3.0 if still else -0.2
            return [dict(text='INVENTED' if still else 'A SENTENCE', score=-5.0, scores=dict(decoder=conf * 6), ntok=5)]
    h.rec = R()
    lms = [talking(i) for i in range(70)] + [face()] * 30 + [talking(i) for i in range(4)] + [face()] * 45 \
        + [talking(i) for i in range(70)]             # 2.8 s, 1.2 s rest, a blip, 1.8 s rest, 2.8 s
    crops = np.zeros((len(lms), 96, 96), np.uint8); crops[85:135] = 9
    nb = h._recognize(crops, lms)
    assert nb[0]['text'] == 'A SENTENCE. A SENTENCE'
    assert not any(still for _, still in seen)
    assert quality.confidence(nb[0]) > quality.LOW_CONF


# ------------------------------------------------------------------------------------------------ video file mode
def test_video_file_mode_reads_the_whole_file(home, streams):
    cam_path = streams['three']['path']
    r = run(home, streams['three'], argv=['--video', cam_path, '--no-preview'])
    assert len(r.takes) == 1 and r.takes[0]['t1'] - r.takes[0]['t0'] > streams['three']['duration'] - 0.1


# ------------------------------------------------------------------------------------------------ training, study
def test_training_mode_with_your_own_sentences_redo_and_train_keys(home, streams):
    os.makedirs(os.path.join(home, '.hush'))
    with open(os.path.join(home, '.hush', 'my_sentences.txt'), 'w') as f:
        f.write('\n'.join(t.capitalize() + '.' for t in H.SENT.values()) + '\n')
    def script(r, cam, s):
        cam.key_at(s[0]['end'] - 0.3, 'r', wait=lambda: len(r.app.train.saved) >= 1)   # redo the first one
        cam.key_at(s[2]['end'] - 0.2, 't')                                              # train now: too few clips
    r = run(home, streams['slow'], argv=['--train'], script=script, realtime=True)
    saved = files(home, 'calib')
    assert len(saved) == len(r.app.train.saved) == 2     # three recorded, the first one redone
    mine = {t.capitalize() for t in H.SENT.values()}
    assert all(open(f).read() in mine for f in saved)
    assert any('Record at least 10 clips' in m for _, m in r.messages)
    assert r.app.train.proc is None and r.screen.text == ''


def test_training_mode_records_a_sentence_that_starts_right_after_the_last_stop(home, tmp_path):
    """Training mode ends a take 1.3 s after the lips went still and refuses a new one for 0.8 s. With about 2.2 s
    of rest the next sentence starts inside that gap: its start used to be refused and never asked for again, so
    the sentence was lost without a word. The refused start is now retried (Hush.step)."""
    st = H.build_stream(str(tmp_path / 'quick.avi'), H.cremad_keys('1001')[6:9], rest_s=2.2)
    os.makedirs(os.path.join(home, '.hush'))
    with open(os.path.join(home, '.hush', 'my_sentences.txt'), 'w') as f:
        f.write('\n'.join(t.capitalize() + '.' for t in H.SENT.values()) + '\n')
    r = run(home, st, argv=['--train'], realtime=True)
    assert len(r.takes) == 3, r.takes
    for take, s in zip(r.takes, st['sentences']):
        assert take['t0'] < s['on'] - 0.1 and take['t1'] > s['off']      # each whole, with its lead-in
    assert len(files(home, 'calib')) == 3
    assert not any('not recorded' in m for _, m in r.messages)


def test_space_starts_and_stops_a_take_and_q_quits(home, streams):
    def script(r, cam, s):
        cam.key_at(s[0]['on'] - 0.3, ' ').key_at(s[0]['off'] + 0.05, ' ')
        cam.key_at(s[1]['on'] - 0.3, ' ')
        cam.key_at(s[1]['on'] + 0.3, 'q', wait=r.typed_count(1))   # quit in the middle of a take
    r = run(home, streams['three'], argv=['--keep-history'], script=script)
    assert len(r.takes) == 1 and abs(r.takes[0]['t1'] - (streams['three']['sentences'][0]['off'] + 0.05)) < 2 * FRAME
    assert len(frames_in(r.screen.text)) == 1
    assert r.cam.now < streams['three']['sentences'][1]['off']     # it stopped reading the camera
    hist = sorted(glob.glob(os.path.join(home, '.hush', 'history', '*')))
    assert [os.path.splitext(f)[1] for f in hist] == ['.json', '.npy']


def test_training_mode_saves_labelled_clips(home, streams):
    r = run(home, streams['three'], argv=['--train', '--packs', 'everyday'])
    saved = files(home, 'calib')
    msgs = [m for _, m in r.messages]
    assert saved or any('Too short' in m or 'much longer' in m for m in msgs)
    assert files(home, 'auto') == []                       # training clips are not autolearn clips
    assert r.screen.text == ''                             # training mode types nothing


def test_study_mode_saves_to_its_own_folder_and_never_trains(home, streams):
    r = run(home, streams['three'], argv=['--train', '--study', 'diagnostic'])
    assert files(home, 'calib') == [] and files(home, 'auto') == []
    assert os.path.exists(os.path.join(home, '.hush', 'study', 'diagnostic', 'plan.json'))
    assert r.screen.text == ''


# ------------------------------------------------------------------------------------------------ key races
def test_key_events_racing_the_camera_keep_takes_consistent():
    """The key listener thread and the camera thread both start and end takes. Hammer the interleavings (as the real
    listener does: key_down first, then start / release; a press while recording cancels the post-roll)."""
    from hush import app
    from tests.test_boundaries import make_app
    frame = np.full((48, 64, 3), 128, np.uint8)
    for post in (0.0, app.POST_ROLL_S):
        h = make_app(post_roll=post)
        stop = threading.Event()

        def keys():
            while not stop.is_set():
                h.key_down = True
                if not h.recording: h.start()
                else: h.stop_at = None
                time.sleep(0.0005)
                h.key_down = False
                if h.recording: h.release()
                time.sleep(0.0005)
        th = threading.Thread(target=keys); th.start()
        t = 0.0
        try:
            for i in range(3000):
                h.step(t, frame); t += FRAME
        finally:
            stop.set(); th.join()
        for i in range(20):                      # key up: the post-roll runs out
            h.step(t, frame); t += FRAME
        assert not h.recording and h.stop_at is None
        takes = []
        while not h.jobs.empty():
            takes.append(h.jobs.get_nowait())
        assert takes and len({id(tk) for tk in takes}) == len(takes)          # no take queued twice
        for tk in takes:
            assert np.all(np.diff([f[0] for f in tk]) > 0)                     # each frame once, in order


# ------------------------------------------------------------------------------------------------ the app window
class WindowRun(H.Run):
    """The same headless session with the app window's app (hush/ui/server.py HushUI) and its local server: what the
    page asks for goes over HTTP, as the page sends it."""

    def __enter__(self):
        import hush.app as happ
        from hush.ui import server
        real = happ.Hush

        def make(a):
            self.hub = server.Hub(a)
            self.hub.app = app = server.HushUI(a, self.hub); self.hub.phase = 'ready'
            self.httpd, _ = server.serve(self.hub, 0)
            self._undo.append(self.httpd.shutdown)
            return app
        happ.Hush = make
        try:
            return super().__enter__()
        finally:
            happ.Hush = real

    def _listener(self):
        return self.screen.listeners[0]   # the talk key; the window adds a second listener (Esc stops a take)

    def post(self, path, **body):
        import json, http.client
        c = http.client.HTTPConnection('127.0.0.1', self.httpd.server_address[1], timeout=10)
        c.request('POST', '/api/' + path, body=json.dumps(body), headers={'Content-Type': 'application/json'})
        r = c.getresponse(); return r.status, json.loads(r.read())


def window(home, stream, script, argv=(), recognizer=Words):
    cam = H.ScriptedCamera(stream['path'])
    r = WindowRun(list(argv), cam, home, recognizer=recognizer, timeout=180)
    with r:
        script(r, cam, stream['sentences'])
        r.go()
    assert not r.hung, 'the app hung'
    assert r.crash is None, r.crash
    assert cam.error is None, cam.error
    return r


def test_the_app_window_fixes_one_word_and_copies_the_sentence(home, streams, monkeypatch):
    seen = {}; clips = []
    monkeypatch.setitem(sys.modules, 'pyperclip', type('P', (), {'copy': staticmethod(clips.append)}))
    def fix(r):
        s = r.post('focus', focused=True)[1]['history'][0]          # you look at Hush's window
        seen['words'] = [(w['text'], w['flag'], w['alts']) for w in s['words']]
        slot = next(w['slot'] for w in s['words'] if w['text'] == 'changed')
        seen['log'] = len(r.screen.log)
        code, st = r.post('history/word', id=s['id'], slot=slot, text='change')
        seen['fixed'] = (code, st['history'][0]['text'], st['message']['text'])
        r.post('focus', focused=False)                              # and go back to the app you write in
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        cam.at(s[0]['off'] + 0.5, lambda: fix(r), wait=r.typed_count(1))
    r = window(home, streams['three'], script)
    assert ('changed', True, ['change']) in seen['words'] and ('We', False, []) in seen['words']
    assert seen['fixed'] == (200, 'We change the calendar for the new guys.', 'Copied. Paste it over the old sentence.')
    # no key reached the other app, in Hush's window or after it was left: the fixed sentence is on the clipboard
    assert r.screen.text == 'We changed the calendar for the new guys. ' and len(r.screen.log) == seen['log']
    assert clips == ['We change the calendar for the new guys. ']
    assert [open(f).read() for f in files(home, 'calib')] == ['We change the calendar for the new guys']
    assert files(home, 'auto') == []
    assert r.app.history == ['We change the calendar for the new guys.']
    assert r.hub.history[-1]['text'] == 'We change the calendar for the new guys.' and r.hub.history[-1]['fixed']


def test_the_app_window_saves_no_word_fix_with_no_learn(home, streams):
    def fix(r):
        s = r.hub.state()['history'][0]
        r.post('history/word', id=s['id'], slot=1, text='change')
    def script(r, cam, s):
        ptt(r, cam, s[:1])
        cam.at(s[0]['off'] + 0.5, lambda: fix(r), wait=r.typed_count(1))
    r = window(home, streams['three'], script, argv=['--no-learn'])
    assert r.screen.text == 'We change the calendar for the new guys. '      # the window was not in front: typed at once
    assert files(home, 'auto') == [] and files(home, 'calib') == []
