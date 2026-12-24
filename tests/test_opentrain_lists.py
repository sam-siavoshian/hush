"""The public lists of r6/opentrain hold links, times and scores: no spoken words (names and private matters turn up in what people say)."""
import glob, json, os
import pytest
EVAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval')
SEGMENT = {'k', 'kind', 't0', 't1', 'box', 'face', 'n', 'split', 'score', 'held_out', 'agree'}; SCORE = {'margin', 'loss', 'cut', 'talk_margin'}
CLIPS = ['page', 'video', 'start', 'end', 'source', 'licence', 'split']


def spoken(row):
    """What a line of a segment list holds beyond the allowed fields."""
    bad = set(row) - {'id', 'segments', 'page', 'url', 'split'}
    for s in row['segments']:
        bad |= (set(s) - SEGMENT) | (set(s.get('score', {})) - SCORE) | {k for k, v in s.items() if isinstance(v, str) and ' ' in v}
    return bad


@pytest.mark.parametrize('path', sorted(glob.glob(f'{EVAL}/r6_opentrain_*.jsonl')), ids=os.path.basename)
def test_segment_lists_hold_no_words(path):
    assert not set().union(*(spoken(json.loads(l)) for l in open(path)))


def test_the_check_notices_a_text_field():
    assert spoken({'id': 'x', 'segments': [{'t0': 1, 'text': 'HELLO'}]}) == {'text'} and spoken({'id': 'x', 'segments': [{'kind': 'two words'}]}) == {'kind'}


def test_the_clip_table_holds_only_links_and_times():
    rows = [l.rstrip('\n').split('\t') for l in open(f'{EVAL}/r6_opentrain_clips.tsv')]
    assert rows[0] == CLIPS and all(len(r) == len(CLIPS) and r[0].startswith('https://') and r[1].startswith('https://') for r in rows[1:])
    assert all(float(r[2]) < float(r[3]) for r in rows[1:])


def test_dropped_films_are_left_out_by_id_and_not_only_by_name():
    s = open(f'{EVAL}/r6_opentrain_data.py').read()                  # clear films name nobody, so the name rule alone would keep them
    assert 'if tid in gone or not free(t)' in s
