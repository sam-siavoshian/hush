"""Learning from use clips alone (hush.adapt.fit_from_use): the collapse check and how the result is described."""
from hush.adapt import use_check_ok, AUTO_ONLY_MIN
from hush.trainer import describe_report


def test_collapse_check_accepts_a_healthy_model():
    # measured on the MEAD proxy: better models were more confident and kept 54-77% of the earlier words
    assert use_check_ok((-0.60, 1.0), (-0.52, 0.60))
    assert use_check_ok((-0.60, 1.0), (-0.62, 0.35))


def test_collapse_check_rejects_a_broken_model():
    # a collapsed model lost 0.10-0.19 confidence and kept 4-13% of the words
    assert not use_check_ok((-0.60, 1.0), (-0.75, 0.60))
    assert not use_check_ok((-0.60, 1.0), (-0.55, 0.10))


def test_report_text_for_use_only_training():
    r = dict(mode='from_use', trained_on=AUTO_ONLY_MIN, time='2026-01-01 10:00', installed=True)
    assert 'normal use' in describe_report(r) and 'not installed' not in describe_report(r)
    assert 'not installed' in describe_report(dict(r, installed=False))


def test_use_clips_are_trained_on_first_then_recorded_clips_alone(monkeypatch):
    # measured on 6 MEAD speakers: use clips first, then the recorded ones alone, beat one mixed run (-2.2 points)
    import torch
    import hush.adapt as A

    class Rec:
        def __init__(self):
            self.model, self.model2 = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
            self._orig, self._orig2, self.adapter_loaded = {}, {}, False

        def unload_adapter(self):
            pass

        def _set_voting(self, on):
            pass
        def _weights_changed(self):
            pass

    calls = []

    def fake_adapt(rec, pairs, **fit):
        calls.append(([t for _, t in pairs], fit['epochs']))
        return {}

    monkeypatch.setattr(A, 'adapt', fake_adapt)
    monkeypatch.setattr(A, 'trainable_names', lambda model, mode: [])
    recorded, use = [(None, 'RECORDED')], [(None, 'USE A'), (None, 'USE B')]
    A.adapt_models(Rec(), recorded, first=use, epochs=None)
    # per model: the use clips alone (fixed 5 passes), then the recorded clips alone (length picked as before)
    assert calls == [(['USE A', 'USE B'], 5), (['RECORDED'], None)] * 2
    calls.clear()
    A.adapt_models(Rec(), recorded, epochs=5)  # no use clips: unchanged, one run
    assert calls == [(['RECORDED'], 5)] * 2
