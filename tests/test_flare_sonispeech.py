"""eval/r6_flare_sonispeech.py: its table and its honesty about what is missing, without models or downloads."""
import json, os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import r6_flare_sonispeech as S


def test_table_compares_with_the_right_baseline():
    test = [('silent_eval_013', str(i)) for i in range(6)] + [('silent_eval_007', '0')]; words = {k: 4 for k in test}
    rows = [x for x in S.ROWS if x[0] != 'both']; R = {}
    for k in test: R[('shipped', *k)] = dict(hush=3, vote=2, flare=4); R[('trained', *k)] = dict(hush=2, vote=1 if k[1] != '0' else 4, flare=4)
    out = S.table(R, test, rows, words)
    assert '75.0% of words wrong' in out[0] and 'against' not in out[0]
    assert 'against Hush as shipped -25.0 [-25.0, -25.0]' in out[1] and 'against Hush trained' not in out[1]
    assert 'against' not in out[2] and 'against Hush trained' in out[3] and 'as shipped -' not in out[3]
    assert out[4].startswith('    silent_eval_007 (1 sentences)') and out[4].endswith('Hush trained + FLARE as shipped 100.0')      # a session where the vote hurts is seen


def test_it_says_when_there_is_nothing_to_test(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['x', '--clips', str(tmp_path)])
    with pytest.raises(SystemExit, match='No silent test session'): S.main()


def test_without_trained_models_it_says_so_first(tmp_path, monkeypatch, capsys):
    np.save(tmp_path / 'c.npy', np.zeros((12, 96, 96), np.uint8))
    (tmp_path / 'silent_eval_013.json').write_text(json.dumps([dict(id='0', session='silent_eval_013', mode='silent', text='One.', file='c.npy')]))
    from hush import flare_get
    def stop(*a, **k): raise SystemExit('download would start')
    monkeypatch.setattr(flare_get, 'get', stop); monkeypatch.setattr(sys, 'argv', ['x', '--clips', str(tmp_path)])
    with pytest.raises(SystemExit, match='download would start'): S.main()
    assert capsys.readouterr().out.startswith('NOT INCLUDED: trained models')
