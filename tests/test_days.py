import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'eval'))
from r6_days_run import table, pools, donors, control_table, ALIKE


def rows(err):
    """err: {train: (errors on day A's clips, on day B's)}"""
    return [dict(who=w, day=y, train=t, clip=f'{w}{y}{i}', err=e['AB'.index(y)], words=10) for w in ('P01', 'P02') for y in 'AB' for i in range(5) for t, e in err.items()]


def test_share_compares_the_same_test_clips():
    T, who, n = table(rows(dict(none=(8, 6), A=(4, 5), B=(6, 2), AB=(5, 3))), boots=50)
    assert n == 20 and T['untrained'][0] == 70 and T['same'][0] == -40 and T['other'][0] == -15 and T['both'][0] == -30
    assert T['share'][0] == 37.5 and T['share'][3] == [37.5, 37.5]


def test_every_training_has_twenty_clips():
    p = {y: [dict(name=f'{y}{i}', split='rec20' if i < 20 else 'test') for i in range(50)] for y in 'AB'}; q = pools(p)
    assert [len(q[k]) for k in ('none', 'A', 'B', 'AB')] == [0, 20, 20, 20] and {c['name'][0] for c in q['AB'][:10]} == {'A'} and not any(c['split'] == 'test' for v in q.values() for c in v)


def test_an_introduction_by_the_host_does_not_end_the_talk():
    from r6_days_make import from_intro
    host = lambda t: t < 60 or t >= 1000
    at = [(t, not host(t), host(t)) for t in range(0, 1100, 4)]
    assert from_intro(at) == [(68, 996)]                       # after the introduction, up to the questions
    assert from_intro([(t, True, False) for t in range(0, 100, 4)]) == [(0, 96)]


def test_every_person_is_trained_on_one_unlike_person_and_gives_clips_once():
    d = donors(); assert len(d) == 15 and set(d.values()) == set(d) and not any(p == o or {p, o} <= a for p, o in d.items() for a in ALIKE)


def test_personal_part_is_own_other_day_minus_another_person():
    T, who, n = control_table(rows(dict(none=(8, 6), A=(4, 5), B=(6, 2), AB=(5, 3), O=(7, 6))), boots=50)
    assert n == 20 and T['own_other'][0] == -15 and T['other_person'][0] == -5 and T['personal'][0] == -10 and T['personal_share'][0] == 66.7
