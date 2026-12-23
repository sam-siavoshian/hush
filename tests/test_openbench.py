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
        for c in v: assert c['licence'] and c['credit'] and 1.3 <= c['end'] - c['start'] <= 11 and c['mouth_px'] >= 25


def test_reserved_list_and_no_names_in_addresses(tmp_path, monkeypatch):
    k = 'GSFC_x Jane Doe'; (tmp_path / 'reserved.txt').write_text('# c\nnasa:%s\nfosdem21:zig_android\nperson:%s\n' % (ob.code(k), ob.code('jane doe')))
    monkeypatch.setattr(ob, 'LISTS', str(tmp_path))
    assert ob.is_reserved(k) and ob.is_reserved('https://images.nasa.gov/details/GSFC_x%20Jane%20Doe') and ob.is_reserved('Jane  Doe')
    assert ob.is_reserved('https://video.fosdem.org/2021/D.zig/zig_android.mp4') and not ob.is_reserved('https://video.fosdem.org/2021/D.zig/other.mp4')
    monkeypatch.undo()
    for s in ('dev', 'report'):
        import os
        if os.path.exists(f'{ob.LISTS}/{s}.jsonl'): assert 'nasa.gov/' not in open(f'{ob.LISTS}/{s}.jsonl').read()
