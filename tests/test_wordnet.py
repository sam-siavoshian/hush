"""Word-level correction (hush/wordnet.py and its keys in hush/app.py): no model, no camera.

    python -m pytest tests/test_wordnet.py -q"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from hush import wordnet

LIST = [('WE CHANGED THE ECONOMICS FOR THE BAD GUYS', -5.0),
        ('WE CHANGE THE ECONOMICS FOR THE BAD GUYS', -6.0),
        ('WE CHANGED THE ECONOMICS OF THE BAD GUYS', -7.0),
        ('WE CHANGED THE ECONOMICS FOR THE BAD GUY', -8.0)]
TEXTS, SCORES = [t for t, _ in LIST], [s for _, s in LIST]


def test_posteriors_sum_to_one_and_follow_the_scores():
    p = wordnet.posteriors([-1.0, -2.0, -4.0])
    assert abs(sum(p) - 1) < 1e-9 and p[0] > p[1] > p[2]
    flat = wordnet.posteriors([-1.0, -2.0, -4.0], temperature=4)
    assert flat[0] < p[0]


@pytest.mark.parametrize('method', ['pivot', 'rover'])
def test_slots_keep_the_first_guess_and_collect_the_other_words(method):
    net = wordnet.build(TEXTS, SCORES, method=method)
    assert ' '.join(s['top'] for s in net if s['top']) == TEXTS[0]
    for s in net:
        assert abs(sum(p for _, p in s['words']) - 1) < 1e-9
    by = {s['top']: s for s in net}
    assert wordnet.alternatives(by['CHANGED']) == ['CHANGE'] and wordnet.alternatives(by['FOR']) == ['OF']
    assert wordnet.alternatives(by['WE']) == [] and by['WE']['p'] == pytest.approx(1.0)
    assert by['CHANGED']['p'] < by['FOR']['p'] < by['GUYS']['p'] < 1   # the likelier the other sentence, the lower
    assert wordnet.flagged(by['CHANGED'], 0.8) and not wordnet.flagged(by['GUYS'], 0.8) and not wordnet.flagged(by['WE'], 2.0)


@pytest.mark.parametrize('method', ['pivot', 'rover'])
def test_a_word_the_first_guess_lacks_gets_a_gap_slot_and_a_dropped_word_an_empty_choice(method):
    net = wordnet.build(['LET ME KNOW', 'PLEASE LET ME KNOW', 'LET ME', 'LET ME KNOW NOW'], [-1, -1.5, -3, -4], method=method)
    assert [s['top'] for s in net] == ['', 'LET', 'ME', 'KNOW', '']
    assert wordnet.alternatives(net[0]) == ['PLEASE'] and wordnet.alternatives(net[4]) == ['NOW']
    assert wordnet.alternatives(net[3]) == ['']          # one candidate has no word here
    assert net[0]['p'] == pytest.approx(1 - dict(net[0]['words'])['PLEASE'])


def test_look_alike_words_share_a_slot():
    # with plain costs both alignments of SIR are equally short; the look-alike cost pairs it with SURE
    net = wordnet.build(['ARE YOU SURE', 'ARE SIR'], [-1, -2])
    assert [(s['top'], wordnet.alternatives(s)) for s in net] == [('ARE', []), ('YOU', ['']), ('SURE', ['SIR'])]


def test_depth_limits_the_candidates_used():
    net = wordnet.build(TEXTS, SCORES, depth=2)
    assert all(wordnet.alternatives(s) == [] for s in net if s['top'] != 'CHANGED')


def test_empty_and_single_lists():
    assert wordnet.build([], []) == []
    net = wordnet.build(['HELLO THERE'], [-3.0])
    assert [s['top'] for s in net] == ['HELLO', 'THERE'] and not any(wordnet.flagged(s) for s in net)


def test_building_takes_milliseconds():
    import random
    rng = random.Random(0)
    vocab = ['W%d' % i for i in range(60)]
    base = [rng.choice(vocab) for _ in range(20)]
    cands = [base]
    for _ in range(wordnet.DEPTH - 1):   # 20-word sentences, each with a few words changed, dropped or added
        c = list(base)
        for _ in range(rng.randint(1, 4)):
            i = rng.randrange(len(c)); r = rng.random()
            if r < 0.6: c[i] = rng.choice(vocab)
            elif r < 0.8: del c[i]
            else: c.insert(i, rng.choice(vocab))
        cands.append(c)
    scores = [-float(i) for i in range(len(cands))]
    wordnet.build(cands, scores)
    for method, limit in (('pivot', 0.05), ('rover', 0.25)):
        t = time.perf_counter()
        for _ in range(5): wordnet.build(cands, scores, method=method)
        assert (time.perf_counter() - t) / 5 < limit, method   # measured: about 10 ms (pivot); the limit is for a busy machine


# ---------------------------------------------------------------------------------------------- the edit state
def edit():
    return wordnet.WordEdit([t.lower() for t in TEXTS], SCORES)


def test_tab_visits_flagged_words_and_then_nothing():
    we = edit()
    flagged = [i for i, s in enumerate(we.slots) if s['flag']]
    assert [we.slots[i]['top'] for i in flagged][:2] == ['changed', 'for']
    seen = []
    while we.tab() is not None: seen.append(we.sel)
    assert seen == flagged and we.sel is None
    assert we.tab() == flagged[0]                       # and round again


def test_moving_by_one_word():
    we = edit()
    assert we.move(1) == 0 and we.move(1) == 1 and we.move(-1) == 0 and we.move(-1) is None
    assert we.move(-1) == len(we.slots) - 1 and we.move(1) is None


def test_cycling_goes_through_the_other_words_and_back():
    we = edit()
    assert not we.cycle()                               # nothing selected
    we.tab()
    assert we.cycle() and ' '.join(we.words()) == 'we change the economics for the bad guys'
    assert we.cycle() and ' '.join(we.words()) == TEXTS[0].lower()
    we.move(-1)                                         # "we": no other guess
    assert not we.cycle()


def test_typed_text_replaces_the_word_and_a_sentence_never_becomes_empty():
    we = edit(); we.tab()
    assert we.put('  quite   changed ') and we.words()[:3] == ['we', 'quite changed', 'the']
    assert we.put('') and we.words()[:2] == ['we', 'the']
    assert not we.put('')                               # no change
    one = wordnet.WordEdit(['yes', 'no'], [-1, -1.2]); one.move(1)
    assert not one.put('') and one.words() == ['yes']
    assert one.cycle() and one.words() == ['no']


def test_a_flagged_gap_is_shown_and_can_be_filled():
    we = wordnet.WordEdit(['let me know', 'please let me know'], [-1, -1.2])
    assert [s[0] for s in we.spans()] == ['_', 'let', 'me', 'know'] and we.spans()[0][1]
    assert we.tab() == 0 and we.cycle() and we.words() == ['please', 'let', 'me', 'know']
    quiet = wordnet.WordEdit(['let me know', 'please let me know'], [-1, -9])   # too unlikely to flag: no gap shown
    assert [s[0] for s in quiet.spans()] == ['let', 'me', 'know']


# ---------------------------------------------------------------------------------------------- the app's side
class Keys:
    backspace = 'BS'


class Board:
    def __init__(self): self.text = ''; self.log = []
    def type(self, t): self.text += t; self.log.append(t)
    def press(self, k): self.text = self.text[:-1]; self.log.append(k)
    def release(self, k): pass


def typist():
    from hush.app import Typist
    t = Typist.__new__(Typist)
    t.copy_only = False; t.kb = Board(); t.Key = Keys; t.last_len = 0
    return t


def test_a_word_fix_retypes_only_from_the_changed_word_on():
    t = typist()
    t.kb.type('Before. '); t.type('We changed the plan. ')
    t.kb.log.clear()
    t.replace_tail('We changed the plan. ', 'We change the plan. ')
    assert t.kb.text == 'Before. We change the plan. '
    assert t.kb.log.count('BS') == len('d the plan. ') and t.kb.log[-1] == ' the plan. '
    t.kb.log.clear()
    t.replace_tail('We change the plan. ', 'We change the plans. ')       # the last word: three keys back
    assert t.kb.log == ['BS', 'BS', 's. '] and t.last_len == len('We change the plans. ')
    t.replace_last('Gone. ')                                              # 1-3 and t still replace all of it
    assert t.kb.text == 'Before. Gone. '


def test_a_word_fix_falls_back_to_replacing_everything_when_the_typed_length_is_unknown():
    t = typist(); t.type('Something else. ')
    t.replace_tail('We changed the plan. ', 'We change the plan. ')       # not what was typed last
    assert t.kb.text == 'We change the plan. '


def app():
    from hush.app import Hush
    h = Hush.__new__(Hush)
    h.forms = {'db': 'DB', 'iphone': 'iPhone'}
    return h


@pytest.mark.parametrize('raw', ['THE DB IS DOWN', "I'M SURE I CAN", 'I THINK SO', 'IPHONE SALES ROSE', 'SEE YOU TO MORROW', 'YES'])
def test_words_and_sentence_round_trip_to_the_typed_text(raw):
    h = app()
    assert h._sentence(h._words(raw)) == h.format(raw)


def test_word_slots_are_built_for_the_typed_sentence_or_not_at_all():
    h = app()
    r = dict(cands=[(h._words(t), s) for t, s in LIST])
    we = h._word_edit(r, h.format(TEXTS[0]))
    assert we.words()[1] == 'changed' and r['words_ms'] < 50
    alt = h._word_edit(r, h.format(TEXTS[1]))             # after 1-3: the chosen sentence is the first guess
    assert alt.words()[1] == 'change' and 'changed' in alt.slots[1]['alts']
    assert h._word_edit(r, 'Something a person typed.') is None
    assert h._word_edit(dict(cands=[]), 'Anything.') is None


def test_the_words_a_front_end_shows_and_a_fix_by_pointing():
    """The app window picks a word by pointing at it (Hush.word_view, Hush.word_fix); the keys of the preview
    window and this end in the same place (_apply_words)."""
    import threading
    h = app(); h.lock = threading.Lock(); applied = []
    h._apply_words = lambda target, typed=False: applied.append(typed)
    r = dict(cands=[(h._words(t), s) for t, s in LIST], text=h.format(TEXTS[0]))
    r['words'] = h._word_edit(r, r['text']); h.pending, h.last = None, r
    view = h.word_view(r)
    assert ' '.join(v['text'] for v in view) == r['text']               # capital letter and full stop as typed
    assert view[1] == dict(slot=1, text='changed', flag=True, changed=False, reread=False, alts=['change'])
    assert h.word_fix(r, 1, 'change') and applied == [False]            # a guess: not a typed word
    assert h.word_view(r)[1] == dict(slot=1, text='change', flag=True, changed=True, reread=False, alts=['changed'])
    assert not h.word_fix(r, 1, 'change') and applied == [False]        # no change, nothing applied
    assert h.word_fix(r, 0, 'they  all') and applied == [False, True]   # typed text, spaces tidied
    assert r['words'].words()[:2] == ['they all', 'change'] and r['words'].sel is None
    assert not h.word_fix(r, 99, 'x') and not h.word_fix(dict(r), 1, 'x') and not h.word_fix(None, 1, 'x')
    # a word taken out: gone from the preview window's line, kept as "_" where words are picked by pointing
    assert h.word_fix(r, 2, '')                                         # "the", not in doubt
    assert [v['text'] for v in h.word_view(r)][:3] == ['They all', 'change', 'economics']
    assert [(v['text'], v['alts']) for v in h.word_view(r, emptied=True)][2] == ('_', ['the'])


# ---------------------------------------------------------------------------------------------- the simulated user
def test_the_simulated_user_counts_keys_the_way_the_app_takes_them():
    from eval.wc_lib import shown_slots, nav_keys, fix_plan, net_oracle, slot_oracle
    net = wordnet.build(TEXTS, SCORES)
    ref = 'WE CHANGE THE ECONOMICS OF THE BAD GUYS'.split()
    assert slot_oracle(net, ref, 1) == 2 and slot_oracle(net, ref, 2) == 0
    assert net_oracle([['A', ''], ['B']], ['B']) == 0 and net_oracle([['A'], ['B']], ['B']) == 1
    sl = shown_slots(net, 0.9)
    errors, keys, touched = fix_plan(sl, ref)
    assert (errors, keys, touched) == (0, 2, [1, 4])                      # x once in each of two slots
    flags = [s['flag'] for s in sl]
    assert flags[1] and flags[4] and nav_keys(len(sl), flags, touched) == 2   # Tab, Tab
    assert nav_keys(5, [False] * 5, [4]) == 1 and nav_keys(5, [False] * 5, [1, 3]) == 4   # ',' from nothing; '.' '.' then two more
    # a word nobody offered is typed: e + letters + Enter
    errors, keys, touched = fix_plan(sl, 'WE CHANGED THE ECONOMY FOR THE BAD GUYS'.split())
    assert (errors, keys, touched) == (0, 2 + len('ECONOMY'), [3])
    # without typing, that error stays
    assert fix_plan(sl, 'WE CHANGED THE ECONOMY FOR THE BAD GUYS'.split(), typed='none')[0] == 1
