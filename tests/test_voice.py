"""Voice training (hush/voice.py): sound stays in memory, only crops + text are kept, wrong text can be dropped."""
import os, types
import numpy as np
import pytest

from hush import voice


class FakeMic:
    def __init__(self, sound):
        self.sound, self.asked, self.closed = sound, [], False

    def cut(self, t0, t1):
        self.asked.append((t0, t1)); return self.sound

    def close(self):
        self.closed = True


def _session(tmp_path, monkeypatch, heard=('The quick brown fox jumps.', -0.2), sound=None):
    monkeypatch.setattr(voice, 'VOICE_DIR', str(tmp_path / 'voice'))
    monkeypatch.setattr(voice, 'CONSENT', str(tmp_path / 'voice' / 'opted_in.txt'))
    monkeypatch.setattr(voice, 'load_report', lambda: None)
    said = []
    app = types.SimpleNamespace(status='', act=None, say=lambda m, *a, **k: said.append(m), _crops=lambda frames: ('crops', 'lms'))
    mic = FakeMic(np.full(voice.RATE * 2, 0.1, np.float32) if sound is None else sound)
    s = voice.VoiceSession(app, types.SimpleNamespace(adapter=''), mic=mic, transcriber=lambda samples: heard)
    return s, app, mic, said


def _take(s, app, secs=2.0, t0=100.0):
    app._crops([(t0, None, None), (t0 + secs, None, None)])   # the app makes the crops, then hands them over
    s.on_clip(np.zeros((int(secs * 25), 96, 96), np.uint8))


def test_a_sentence_said_aloud_is_kept_as_crops_and_text_only(tmp_path, monkeypatch):
    s, app, mic, said = _session(tmp_path, monkeypatch)
    _take(s, app)
    files = sorted(os.listdir(tmp_path / 'voice'))
    assert [f.rsplit('.', 1)[1] for f in files] == ['npy', 'txt']          # no sound file, nothing else
    assert open(tmp_path / 'voice' / files[1]).read() == 'THE QUICK BROWN FOX JUMPS'
    assert np.load(tmp_path / 'voice' / files[0]).shape == (50, 96, 96)
    t0, t1 = mic.asked[0]
    assert t0 == pytest.approx(100.0 - voice.PAD_S) and t1 == pytest.approx(102.0 + voice.PAD_S)   # the take's own time span
    assert voice.voice_count() == 1 and s.kept and s.heard == 'THE QUICK BROWN FOX JUMPS'


def test_wrong_text_can_be_dropped(tmp_path, monkeypatch):
    s, app, mic, said = _session(tmp_path, monkeypatch)
    _take(s, app)
    s.on_key(ord('r'))
    assert voice.voice_count() == 0 and os.listdir(tmp_path / 'voice') == []


@pytest.mark.parametrize('heard,sound,secs', [
    (('I paid 25 dollars for it today.', -0.1), None, 2.0),         # numbers are written unlike they are said
    (('[BLANK_AUDIO]', -0.1), None, 2.0),
    (('Thank you.', -0.1), None, 2.0),                               # too short
    (('The quick brown fox jumps.', -1.4), None, 2.0),               # the recognizer was not sure
    (('The quick brown fox jumps.', -0.1), None, 9.0),               # five words in nine seconds: most was missed
    (('The quick brown fox jumps.', -0.1), np.zeros(32000, np.float32), 2.0),   # nothing said aloud
    (('The quick brown fox jumps.', -0.1), None, 14.0),              # several sentences in one take
])
def test_doubtful_sentences_are_not_kept(tmp_path, monkeypatch, heard, sound, secs):
    s, app, mic, said = _session(tmp_path, monkeypatch, heard, sound)
    _take(s, app, secs)
    assert voice.voice_count() == 0 and said and not s.saved


def test_microphone_keeps_a_bounded_window_in_memory():
    m = voice.Microphone.__new__(voice.Microphone)   # no sound device here: only the buffer
    import collections, threading
    m.blocks, m.lock, m.secs = collections.deque(), threading.Lock(), 0.0
    for i in range(400):                               # 400 s of sound, one second per block
        m.push(float(i + 1), np.full(voice.RATE, i, np.float32))
    assert m.secs <= voice.KEEP_S + 1 and len(m.blocks) <= voice.KEEP_S + 1
    cut = m.cut(390.5, 392.25)
    assert len(cut) == int(1.75 * voice.RATE) and cut[0] == 390 and cut[-1] == 392
    assert m.cut(10.0, 12.0) is None                  # long gone


def test_off_until_opted_in(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(voice, 'VOICE_DIR', str(tmp_path / 'voice'))
    monkeypatch.setattr(voice, 'CONSENT', str(tmp_path / 'voice' / 'opted_in.txt'))
    assert not voice.ask_opt_in(ask=lambda q: 'y') and not voice.opted_in()      # only a full yes turns it on
    assert 'never saved' in capsys.readouterr().out
    assert voice.ask_opt_in(ask=lambda q: 'yes') and voice.opted_in()
    voice.save(np.zeros((30, 96, 96), np.uint8), 'HELLO THERE MY FRIEND')
    voice.forget_all()
    assert not voice.opted_in() and voice.voice_count() == 0


def test_clean_and_plausible():
    assert voice.clean("Don't ask me to carry an oily rag like that.") == ("DON'T ASK ME TO CARRY AN OILY RAG LIKE THAT", '')
    assert voice.clean('It costs $5.')[0] is None and voice.clean('(music)')[0] is None
    assert voice.clean('He ate 4 extra eggs by 8.')[0] == 'HE ATE FOUR EXTRA EGGS BY EIGHT'      # small numbers are said as written
    assert voice.clean('It was 8:30 in 1995.')[0] is None and voice.clean('About 2.5 or 40 of them.')[0] is None
    assert voice.plausible(8, 3.0) and not voice.plausible(2, 8.0) and not voice.plausible(30, 2.0)


# ---------------------------------------------------------------- training
def _clips(folder, prefix, n, text='THE QUICK BROWN FOX JUMPS'):
    os.makedirs(folder, exist_ok=True)
    for i in range(n):
        np.save(os.path.join(folder, f'{prefix}_{1000 + i}.npy'), np.zeros((12, 96, 96), np.uint8))
        open(os.path.join(folder, f'{prefix}_{1000 + i}.txt'), 'w').write(f'{text} {i}')


def _run_adapt(tmp_path, monkeypatch, recorded, voiced):
    import sys
    import hush.adapt as A
    _clips(tmp_path / 'calib', 'cal', recorded); _clips(tmp_path / 'voice', 'voice', voiced)
    got = {}
    monkeypatch.setattr(voice, 'fit_with_voice', lambda a, named, vn, rp: got.update(named=len(named), voice=len(vn)))
    monkeypatch.setattr(sys, 'argv', ['adapt', '--data', str(tmp_path / 'calib'), '--voice-data', str(tmp_path / 'voice'),
                                      '--auto-data', '', '--out', str(tmp_path / 'adapter.pt')])
    try:
        A.main()
    except SystemExit as e:
        got['exit'] = str(e)
    return got


def test_voice_clips_alone_train_once_there_are_enough(tmp_path, monkeypatch):
    assert _run_adapt(tmp_path, monkeypatch, 0, voice.VOICE_MIN) == dict(named=0, voice=voice.VOICE_MIN)


def test_too_few_voice_clips_alone_do_not_train(tmp_path, monkeypatch):
    assert 'Need at least 10' in _run_adapt(tmp_path, monkeypatch, 0, voice.VOICE_MIN - 1)['exit']


def test_voice_clips_come_first_when_few_sentences_are_recorded(tmp_path, monkeypatch):
    got = _run_adapt(tmp_path, monkeypatch, 12, 8)   # 12 recorded: no held-out check on them yet -> checked on voice clips
    assert got == dict(named=12, voice=8)


def test_only_the_newest_voice_clips_are_used(tmp_path, monkeypatch):
    _clips(tmp_path / 'voice', 'voice', 12)
    got = voice.training_clips(str(tmp_path / 'voice'), limit=5)
    assert [n for n, _, _ in got] == [f'voice_{1000 + i}' for i in range(7, 12)]


def test_fit_with_voice_trains_voice_first_and_installs_only_if_not_worse(tmp_path, monkeypatch):
    import json, types as T
    import torch
    import hush.adapt as A
    import hush.recognizer as R
    calls = []

    class Rec:
        def __init__(self, **k): pass
        def models(self): return [1, 2]
        def unload_adapter(self): pass

    monkeypatch.setattr(R, 'Recognizer', Rec)
    monkeypatch.setattr(A, 'adapt_models', lambda rec, device='cpu', **k: calls.append(k) or {'main': {'w': torch.zeros(1)}})
    named = [(f'cal_{i}', None, f'RECORDED {i}') for i in range(12)]
    vn = [(f'voice_{i}', None, f'VOICED {i}') for i in range(60)]
    for errs, installed in (([0.50, 0.40], True), ([0.40, 0.50], False)):
        calls.clear(); it = iter(errs)
        monkeypatch.setattr(A, 'word_error', lambda rec, pairs: next(it))
        out = str(tmp_path / f'adapter_{installed}.pt')
        a = T.SimpleNamespace(device='cpu', single_model=False, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong_aug=False, epochs=5,
                              force=False, out=out)
        voice.fit_with_voice(a, named, vn, str(tmp_path / 'report.json'))
        k = calls[0]
        held = sum(A.is_heldout(n) for n, _, _ in vn)
        assert len(k['first']) == 60 - max(6, held) and len(k['pairs']) == 12       # voice first, recorded clips alone second
        assert all(t.startswith('VOICED') for _, t in k['first']) and all(t.startswith('RECORDED') for _, t in k['pairs'])
        r = json.load(open(tmp_path / 'report.json'))
        assert r['mode'] == 'voice' and r['installed'] is installed and os.path.exists(out) is installed
        from hush.trainer import describe_report
        assert 'voice clips' in describe_report(r) and ('kept the previous model' in describe_report(r)) is (not installed)
