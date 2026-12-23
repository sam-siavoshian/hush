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


def test_causes_plan_is_balanced_and_usable_in_parts(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    steps = study.load_plan('causes'); ways = study.PLANS['causes'][1]
    assert len(steps) == 64 and {(s['i'], s['mode']) for s in steps} == {(i, m) for i in range(16) for m in ways}
    blocks = [steps[k]['mode'] for k in range(0, 64, 4)]
    for b in range(4):  # after every 16 recordings all four ways are complete for the same sentences
        part = steps[16 * b:16 * b + 16]
        assert {(s['i'], s['mode']) for s in part} == {(i, m) for i in range(4 * b, 4 * b + 4) for m in ways}
    assert all(sorted(blocks[k::4]) == sorted(ways) for k in range(4))  # each way is first, second, third, last once
    follow = [(blocks[4 * b + k], blocks[4 * b + k + 1]) for b in range(4) for k in range(3)]
    assert len(set(follow)) == 12                                       # and follows each other way once


def test_pace_bar():
    assert study.pace_fraction('one two three', 0.0) == 0 and study.pace_fraction('one two three', 0.6 + 3 / study.PACE) == 1


def test_paired_change_interval():
    a = {i: 1.0 for i in range(16)}; rng = np.random.default_rng(1)
    c = study.paired_change(a, {i: 1.5 + 0.2 * rng.standard_normal() for i in range(16)})
    assert c['n'] == 16 and 0.3 < c['lo'] < c['change'] < c['hi'] < 0.7
    assert study.paired_change(a, {0: 1.0}) is None


def test_verdict_names_a_cause_and_an_action():
    up, down, flat = dict(lo=.2, hi=.8), dict(lo=-.8, hi=-.2), dict(lo=-.2, hi=.3)
    v = study.verdict(dict(wer=dict(aloud=.3), loss=dict(silent=up, pace=down, big=flat), dose=dict(pace=.8, big=1.3)))
    assert v[0].startswith('FACE AND CAMERA: fine') and 'record silent' in v[1] and 'normal talking speed' in v[2] and 'no clear effect' in v[3]
    v = study.verdict(dict(wer=dict(aloud=.8), loss=dict(silent=flat, pace=up, big=down), dose=dict(pace=.99, big=1.3)))
    assert 'light, distance' in v[0] and 'no clear loss' in v[1] and 'not tested' in v[2] and 'it helps' in v[3]


def test_causes_report(tmp_path, monkeypatch, capsys):
    _isolate(tmp_path, monkeypatch)
    monkeypatch.setattr(study, 'HOME', str(tmp_path)); monkeypatch.setattr(study, 'build', lambda adapter: object())
    monkeypatch.setattr(study, 'read', lambda rec, crops: 'one two three four' if len(crops) == 30 else 'one two')
    monkeypatch.setattr(study, 'text_loss', lambda rec, crops, text: len(crops) / 30 + 0.01 * crops[0, 0, 0])
    d = tmp_path / 'study' / 'causes'; d.mkdir(parents=True); rng = np.random.default_rng(0)
    for i in range(8):
        for mode, frames in (('aloud', 30), ('silent', 45), ('pace', 33), ('big', 45)):
            c = rng.integers(0, 9, (frames, 96, 96), np.uint8); np.save(d / f'{i:03d}_{mode}.npy', c)
            (d / f'{i:03d}_{mode}.txt').write_text('one two three four')
    study.main()
    import json
    r = json.load(open(tmp_path / 'study' / 'results.json'))['causes/original model']
    assert r['wer']['aloud'] == 0 and r['wer']['silent'] == 0.5 and r['loss']['silent']['lo'] > 0 > r['loss']['pace']['hi']
    assert 'SILENCE: silent mouthing is read worse' in capsys.readouterr().out


def test_coach_plan_swaps_the_first_way(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    steps = study.load_plan('coach')
    assert len(steps) == 100 and len({(s['i'], s['mode']) for s in steps}) == 100
    assert [steps[k]['mode'] for k in range(0, 20, 5)] == ['silent', 'big', 'big', 'silent']
