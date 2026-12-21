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
