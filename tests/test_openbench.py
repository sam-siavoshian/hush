import json
from eval import openbench as ob


def test_normalize_and_edits():
    assert ob.normalize("To morrow, it's OK \u2014 50% done.") == "TOMORROW IT'S OKAY 50 PERCENT DONE"
    assert ob.edits('A B C D', 'A X C') == 2 and ob.edits('', 'A') == 1


def test_interval_resamples_speakers():
    rows = [dict(speaker=s, err=e, words=10) for s, e in (('a', 0), ('a', 0), ('b', 10), ('b', 10))]
    lo, hi = ob.boot(rows, ob.wer)
    assert ob.wer(rows) == 50 and lo == 0 and hi == 100   # two speakers: the interval must be this wide


def test_fingerprint_tolerance():
    a = [[100] * 64] * 3
    assert ob.same_video(a, [[103] * 64] * 3) and not ob.same_video(a, [[130] * 64] * 3)


def test_public_lists_do_not_share_speakers_or_recordings():
    import os
    L = {s: ob.meta(s) for s in ('dev', 'report') if os.path.exists(f'{ob.LISTS}/{s}.jsonl')}
    for f in ('speaker', 'page', 'id'):
        s = [{c[f] for c in v} for v in L.values()]
        assert len(set().union(*s)) == sum(map(len, s)) if s else True
    for v in L.values():
        for c in v: assert c['licence'] and c['credit'] and 1.4 <= c['end'] - c['start'] <= 11 and c['mouth_px'] >= 25
