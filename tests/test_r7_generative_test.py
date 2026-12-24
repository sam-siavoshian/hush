import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval'))
import r7_generative_test as V


def test_outcomes_are_the_ones_written_before():
    assert V.outcome((-.05, -.08, -.01), .08, -.01) == 'yes'
    assert V.outcome((-.05, -.08, -.01), .08, .01) == 'not shown'       # rises less but reads worse
    assert V.outcome((-.01, -.03, .02), .08, 0) == 'not there'          # half the opponent's rise is excluded
    assert V.outcome((-.03, -.07, .02), .08, 0) == 'not shown'
    assert V.outcome((.03, .01, .05), .08, 0) == 'not there'
    assert V.outcome((-.05, -.08, -.01), -.01, -.01) == 'not shown'     # the opponent did not rise
    assert V.immune((.02, .001, .04)) == 'refuted' and V.immune((.02, -.001, .04)) == 'not decided'


def test_values_are_paired_by_recording_rule_and_seed(tmp_path):
    ids = lambda p, t: [f'{p}_p_{k}' for k in 'abcd' if k != 'abcd'[t]]                  # every clip breaks three rules
    for t in range(4):
        for s in range(3):
            for q, bad in ((0.9, 1), ('none', 0)):
                json.dump(dict(people={p: dict(uniform=[[0, 0, bad if i.endswith('a') else 0, 0, 0, 0] for i in ids(p, t)]) for p in ('s1', 's2')}), open(tmp_path / f'b_far_t{t}_q{q}_s{s}_tune.json', 'w'))
    plain, rise = V.rule(str(tmp_path), 'far', 'tune', 0.9, ids)
    assert plain == rise and rise['s1_p_a'] == 1 and rise['s1_p_b'] == 0 and len(rise) == 8 and V.by_person(rise) == {'s1': .25, 's2': .25}
    assert V.paired(rise, {i: 0. for i in rise}) == (.25, .25, .25)


def test_sentences_leave_as_numbers():
    class G: items = staticmethod(lambda s: [dict(code='pwbx2n'), dict(code='bbaf2n'), dict(code='bbaf2n')])
    assert V.numbers(G)('s1_l_pwbx2n') == 's1_l_001'


def test_every_reading_refuses_or_names_the_group():
    c = V.commands('test'); assert len(c) == 15 and all(x.endswith('--group test') for x in c)
