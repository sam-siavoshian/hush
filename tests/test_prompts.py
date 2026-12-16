import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hush import prompts
from hush.prompts import PromptBank, split_sentences, import_text, key
from hush.trainer import word_errors


def bank(tmp_path, monkeypatch, mine=None):
    if mine is not None:
        p = tmp_path / 'mine.txt'; p.write_text('\n'.join(mine) + '\n')
        monkeypatch.setattr(prompts, 'MY_SENTENCES', str(p))
    else:
        monkeypatch.setattr(prompts, 'MY_SENTENCES', str(tmp_path / 'none.txt'))
    (tmp_path / 'calib').mkdir(exist_ok=True)
    return PromptBank(calib_dir=str(tmp_path / 'calib'), state_path=str(tmp_path / 'state.json'), seed=0)


def test_library_is_large_and_has_no_duplicates(tmp_path, monkeypatch):
    b = bank(tmp_path, monkeypatch)
    assert b.stats()['prompts'] > 1300 and b.stats()['words_in_library'] > 3000
    assert len({key(s) for s, _ in b.items}) == len(b.items)


def test_recorded_and_skipped_prompts_do_not_come_back(tmp_path, monkeypatch):
    b = bank(tmp_path, monkeypatch)
    first, _ = b.next()
    (tmp_path / 'calib' / 'cal_1.txt').write_text(first)
    second, _ = b.next(); b.skip(second)
    b2 = bank(tmp_path, monkeypatch)  # a new session reads recordings and skips from disk
    shown = {key(b2.next()[0]) for _ in range(300)}
    assert key(first) not in shown and key(second) not in shown


def test_own_sentences_come_first_and_coverage_grows(tmp_path, monkeypatch):
    b = bank(tmp_path, monkeypatch, mine=['My cat Biscuit hates the vacuum cleaner.', 'Ship the Hush release on Friday.'])
    got = {b.next()[1] for _ in range(2)}
    assert got == {'mine'}
    words = set()
    for _ in range(50):
        s, _ = b.next(); b.mark_done(s); words |= set(key(s).split())
    assert len(words) > 250  # 50 prompts should reach many different words


def test_import_splits_own_writing_into_prompts(tmp_path):
    src = tmp_path / 'notes.txt'
    src.write_text('Hi team,\nThanks for the update on the launch. Can we move the review to Thursday? '
                   'See https://example.com for details. Ok. {"json": 1}\nThanks for the update on the launch.')
    assert split_sentences(src.read_text()) == ['Thanks for the update on the launch.', 'Can we move the review to Thursday?']
    dest = tmp_path / 'mine.txt'
    assert import_text(str(src), str(dest)) == 2 and import_text(str(src), str(dest)) == 0


def test_word_errors():
    assert word_errors('the cat sat', 'the cat sat') == 0
    assert word_errors('the cat sat', 'a cat sat down') == 2
