"""The before/after check of a new personal model (hush.adapt): which clips are kept back, and what gets installed."""
import json
import numpy as np
import pytest
import torch
import hush.adapt as A
from hush.trainer import describe_report

NAMES = [f'cal_{i}' for i in range(200)]


@pytest.fixture
def app(tmp_path, monkeypatch):
    """run(clips, [word errors in the order they are measured]) -> (report, clips trained on)"""
    errs, trained = [], []

    class Rec:
        def __init__(self, **k): pass
        def models(self): return [1]
        def unload_adapter(self): pass
        def load_adapter(self, p): return True

    monkeypatch.setattr(A, 'Recognizer', Rec)
    monkeypatch.setattr(A, 'word_error', lambda rec, pairs: errs.pop(0))
    monkeypatch.setattr(A, 'adapt_models', lambda rec, pairs, *a, **k: trained.append({t for _, t in pairs}) or {'main': {'w': torch.zeros(1)}})
    (tmp_path / 'calib').mkdir()

    def run(n, e):
        for x in NAMES[:n]:
            np.save(tmp_path / 'calib' / f'{x}.npy', np.zeros((A.MIN_FRAMES, 96, 96), np.uint8)); (tmp_path / 'calib' / f'{x}.txt').write_text(x)
        errs[:] = e
        monkeypatch.setattr('sys.argv', ['adapt', '--data', str(tmp_path / 'calib'), '--out', str(tmp_path / 'adapter.pt'),
                                         '--auto-data', '', '--voice-data', '', '--device', 'cpu'])
        A.main()
        assert not errs
        return json.load(open(tmp_path / 'training_report.json')), trained[-1]
    return run


def test_too_few_clips_says_plainly_that_nothing_was_checked(app, capsys):
    r, trained = app(15, [])
    assert r['installed'] and r['heldout'] == 0 and len(trained) == 15
    assert 'NOT CHECKED' in capsys.readouterr().out and 'NOT CHECKED' in describe_report(r)


def test_a_worse_model_is_rejected(app, tmp_path, capsys):
    r, trained = app(100, [0.20, 0.30])
    assert not r['installed'] and not (tmp_path / 'adapter.pt').exists()
    assert len(trained) == 100 - r['heldout'] and not any(A.is_heldout(n) for n in trained)
    assert 'days' in capsys.readouterr().out and 'same days' in describe_report(r)


def test_a_model_trained_on_everything_is_not_compared(app, capsys):
    app(15, [])
    r, _ = app(100, [0.20, 0.30])   # original, new: the current model has seen the held clips
    assert not r['installed'] and 'current_wer' not in r
    assert 'never checked' in capsys.readouterr().out


def test_the_current_model_is_still_compared_after_a_rejected_run(app):
    assert app(100, [0.40, 0.20])[0]['installed']
    assert not app(110, [0.40, 0.20, 0.30])[0]['installed']
    r, _ = app(120, [0.40, 0.20, 0.30])   # better than the original, worse than the model in use
    assert r['current_wer'] == 0.20 and not r['installed']


def test_reports_from_before_this_rule_still_work():
    assert A.unseen_by_model(dict(heldout_rule=1, installed=True, heldout=7)) is None
    assert A.unseen_by_model(dict(heldout_rule=1, installed=True, heldout=0)) == [] == A.unseen_by_model({})
