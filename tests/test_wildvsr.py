"""eval/r6_wildvsr.py: spelling, scoring, putting parts together. No data or models needed."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import r6_wildvsr as W


def test_numbers_are_spelled_alike_and_nothing_else_is_made_equal():
    assert W.spelled('In 1999, 50% of us; the 3rd TO MORROW.') == 'IN NINETEEN NINETY NINE FIFTY PERCENT OF US THE THIRD TOMORROW'
    assert W.spelled("I'm gonna go", True) == "I'M GONNA GO" and W.spelled('50 of us', False) == '50 OF US'


def test_parts_together_and_a_machine_that_disagrees(tmp_path, capsys):
    f = tmp_path / 'x'; f.mkdir(); (f / 'labels.json').write_text(json.dumps({'a.mp4': 'ONE TWO THREE FOUR', 'b.mp4': 'IT IS 5'}))
    said = lambda i, v, o: json.dumps(dict(id=i, vote=v, option=o, hush=o, flare='it is 5'))
    for name, rows in (('1', [said('a.mp4', 'ONE TWO THREE', 'ONE')]), ('2', [said('a.mp4', 'ONE TWO THREE', 'ONE'), said('b.mp4', 'IT IS FIVE', 'IS FIVE')])):
        (tmp_path / name).write_text('\n'.join(rows) + '\n'); W.score(str(f), str(tmp_path / name), str(tmp_path / (name + '.json')))
    text = (tmp_path / '2.json').read_text(); assert 'ONE' not in text and 'FIVE' not in text; capsys.readouterr()
    res = W.merge(str(tmp_path / '1.json'), str(tmp_path / '2.json')); out = capsys.readouterr().out
    assert res['a.mp4']['vote'] == 1 and res['b.mp4']['vote'] == 0 and res['b.mp4']['option'] == 1 and '14.3%' in out and 'NOT THE SAME' not in out
    d = json.loads(text); d['a.mp4']['vote'] = 2; (tmp_path / '3.json').write_text(json.dumps(d)); W.merge(str(tmp_path / '1.json'), str(tmp_path / '3.json'))
    assert 'NOT THE SAME' in capsys.readouterr().out
