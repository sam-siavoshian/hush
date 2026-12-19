"""Research sessions: fixed plans, aloud/silent alternation, and test sentences kept out of training prompts."""
import os, types
import numpy as np

from hush import study, prompts


def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'STUDY_DIR', str(tmp_path / 'study'))
    monkeypatch.setattr(prompts, 'HOME', str(tmp_path))
    real = prompts.PromptBank
    monkeypatch.setattr(study, 'PromptBank', lambda seed=None: real(calib_dir=str(tmp_path / 'calib'),
                                                                     state_path=str(tmp_path / 's.json'), seed=seed))


def test_plan_is_fixed_paired_and_alternates(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    steps = study.load_plan('diagnostic')
    assert len(steps) == 60 and study.load_plan('diagnostic') == steps  # saved, so resuming gives the same plan
    assert [s['mode'] for s in steps[:4]] == ['aloud', 'silent', 'silent', 'aloud']
    assert all(steps[2 * i]['text'] == steps[2 * i + 1]['text'] for i in range(30))
    assert all(5 <= len(prompts.key(s['text']).split()) <= 14 for s in steps)


def test_session_saves_outside_training_and_hides_sentences_from_training(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    app = types.SimpleNamespace(status='', act=None, say=lambda *a, **k: None)
    s = study.StudySession(app, types.SimpleNamespace(study='test'))
    first = s.prompt
    words = len(prompts.key(first).split())
    s.on_clip(np.zeros((int(25 * max(1.0, words / 3)), 96, 96), np.uint8))
    saved = study.load_session('test')
    assert len(saved) == 1 and saved[0]['mode'] == 'silent' and s.prompt != first
    assert not os.path.exists(tmp_path / 'calib') or not os.listdir(tmp_path / 'calib')
    bank = prompts.PromptBank(calib_dir=str(tmp_path / 'calib'), state_path=str(tmp_path / 's.json'))
    assert prompts.key(first) in bank.done  # never offered as a training prompt
    s.redo()
    assert study.load_session('test') == [] and s.prompt == first


def test_stretch():
    c = np.arange(50)[:, None, None].repeat(2, 1).repeat(2, 2).astype(np.uint8)
    assert len(study.stretch(c, 0.8)) == 40 and len(study.stretch(c, 1.2)) == 60
    assert study.stretch(c, 1.0)[0, 0, 0] == 0 and study.stretch(c, 1.0)[-1, 0, 0] == 49


def test_report(tmp_path, monkeypatch, capsys):
    _isolate(tmp_path, monkeypatch)
    monkeypatch.setattr(study, 'HOME', str(tmp_path))  # no adapter.pt here: original model only
    monkeypatch.setattr(study, 'build', lambda adapter: object())
    monkeypatch.setattr(study, 'read', lambda rec, crops: 'hello world')
    d = tmp_path / 'study' / 'diagnostic'
    d.mkdir(parents=True)
    for mode, frames, text in (('aloud', 30, 'hello world'), ('silent', 45, 'hello there')):
        np.save(d / f'000_{mode}.npy', np.zeros((frames, 96, 96), np.uint8))
        (d / f'000_{mode}.txt').write_text(text)
    study.main()
    import json
    r = json.load(open(tmp_path / 'study' / 'results.json'))
    assert r['diagnostic/aloud/original model']['wer'] == 0
    assert r['diagnostic/silent/original model']['wer'] == 0.5
    assert r['silent_over_aloud_duration'] == 1.5
    assert set(r['rate_sweep/original model']) == {str(f) for f in study.SCALES}
    assert 'Paste the lines above' in capsys.readouterr().out
