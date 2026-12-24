"""The recording session of eval/r6_activity_silent.py without a camera, models or data. The same end to end: eval/r6_activity_standin.py."""
import os, sys, json, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from eval import r6_activity_silent as S
from hush import joining, landmarks


def test_the_sentences_and_the_time_they_take():
    P = S.prompts(); n = {k: sum(x == k for x, _ in P) for k in ('inside', 'between', 'plain')}
    assert n == dict(inside=18, between=10, plain=6) and all(('//' in t) == (k != 'plain') for k, t in P) and len({t for _, t in P}) == 34
    assert not any(c.isdigit() for _, t in P for c in t) and S.bare("Can't stop // now.") == "CAN'T STOP NOW"
    words = sum(len(S.bare(t).split()) for _, t in P); secs = S.QUIET_S + 34 * (S.REST_S + 3.0) + words / 2.0 + 28 * 1.5   # 3 s to read each and press the key, 2 words a second
    assert 330 < secs < 540


def test_the_criteria_for_joining():
    R = lambda cut, off, on, harm=0: [dict(kind='inside', cut=i < cut, words=8, off=off, on=on) for i in range(18)] + [dict(kind='between', cut=True, words=8, off=0, on=int(i < harm)) for i in range(10)]
    v = lambda *a: S.judge_joining(R(*a))[0]
    assert v(12, 3, 1) == 'PASS' and v(9, 3, 1) == 'NO CONCLUSION' and v(12, 1, 1) == 'NOT SHOWN' and v(12, 1, 3) == 'NOT SHOWN'
    assert v(12, 3, 1, 2) == 'PASS' and v(12, 3, 1, 3) == 'NOT SHOWN'


def test_takes_go_to_the_sentence_they_were_made_in():
    E = [dict(i=0, a=10, b=14, ok=False), dict(i=0, a=14, b=18, ok=True), dict(i=1, a=20, b=26, ok=True), dict(i=2, a=28, b=31, ok=True)]
    T = [dict(by='rule', t0=a, t1=b) for a, b in ((2, 4), (11, 13), (14.5, 17), (20.5, 22), (23, 25), (26.2, 27.5))] + [dict(by='learned', t0=2, t1=4)]
    A, false = S.assign(dict(events=E, takes=T), 'rule')
    assert false == 2 and [[t['t0'] for t in A[i]] for i in range(3)] == [[14.5], [20.5, 23], []]


@pytest.fixture
def session(monkeypatch, tmp_path):
    """A session of three sentences: the lips move from 0.5 s after a sentence is shown; at a // they rest for 1.2 s."""
    monkeypatch.setattr(S, 'OWN', str(tmp_path / 'own')); monkeypatch.setattr(S, 'QUIET_S', 2.0)
    P = [('inside', 'one two // three four'), ('plain', 'five six'), ('between', 'seven // eight')]; st = types.SimpleNamespace(show=None, now=0.0, again=True, open=0.0)
    face = np.random.default_rng(0).uniform(200, 280, (68, 2)); face[48], face[54], face[62], face[66] = (220, 260), (270, 260), (245, 255), (245, 262)

    class Cam:
        i = 0; done = False
        def read(self, seq):
            self.i += 1; st.now = self.i / 30; return self.i, st.now, np.zeros((8, 8, 3), np.uint8)

    class Tracker:
        def __init__(self, **k): pass
        def track(self, rgb, ms):
            q = st.now - st.show if st.show else -1; lm = face.copy()
            if 0.5 < q < 2 or 3.2 < q < 4.7: lm[55:60, 1] += 6 * np.sin(st.now * 25)
            return lm, None
        def close(self): pass

    def screen(frame, lm, title, text, note):
        if '//' not in text and text != 'five six': st.show = None; return ord(' ') if 'begin' in title else -1
        if st.show is None: st.show = st.now
        if st.now - st.show < 6.2: return -1
        st.show = None
        if text.startswith('one') and st.again: st.again = False; return ord('r')
        return ord(' ')
    monkeypatch.setattr(landmarks, 'FaceLandmarks68', Tracker)
    from hush import app
    monkeypatch.setattr(app.Hush, '_crops', lambda self, fr: (np.zeros((max(1, int((fr[-1][0] - fr[0][0]) * 25)), 96, 96), np.uint8), None))
    return lambda: S.record(Cam(), screen, P)


def test_a_whole_session(session, monkeypatch, capsys):
    assert session(); st = json.load(open(f'{S.OWN}/session.json')); A, _ = S.assign(st, 'rule')
    assert [(e['i'], e['ok']) for e in st['events']] == [(0, False), (0, True), (1, True), (2, True)] and len(A[0]) == 2 and len(A[2]) == 2
    assert set(os.path.splitext(f)[1] for f in os.listdir(S.OWN)) == {'.npy', '.json'}
    monkeypatch.setattr(joining, 'end_logp', lambda rec, toks: -5.0)

    class Rec:
        cfg = dict(lm_weight=0.3); adapter_loaded = False; last_enc = None; weights_version = 0; n = 0
        def __call__(self, c, nbest=10, **k):
            return [dict(text='ONE TWO THREE FOUR' if len(c) > 75 else 'ONE', score=-1.0 if len(c) > 75 else -5.0, scores=dict(decoder=-0.1), ntok=1, toks=[1])]
    out = S.read_own(Rec()); assert 'inside 1/1, between 1/1' in out and 'JOINING: NO CONCLUSION' in out and 'copy from here' in capsys.readouterr().out
    assert 'one two' not in out.lower()   # numbers only


def test_an_existing_recording_is_not_overwritten(session, monkeypatch):
    session(); before = os.listdir(S.OWN)
    with pytest.raises(SystemExit): S.own_session(rec=object())
    assert os.listdir(S.OWN) == before
