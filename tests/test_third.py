"""Third-model study (eval/third_*.py): the parts that need no model files."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval import third_lib as T
from eval import third_eval as E


def test_splits_do_not_overlap():
    a, b, c = set(T.ids('A')), set(T.ids('B')), set(T.ids('C'))
    assert len(a) == len(b) == 200 and len(c) == 261
    assert not (a & b or a & c or b & c) and a | b | c == set(range(661))


def test_paired_bootstrap():
    refs = ['A B C D'] * 50
    base = ['A B C X'] * 50                       # one error each
    p = T.paired(refs, base, ['A B C D'] * 50, n_boot=500)
    assert p['wer'] == 0 and p['delta'] == -25 and p['hi'] < 0 and (p['better'], p['worse']) == (50, 0)
    p = T.paired(refs, base, base, n_boot=500)
    assert p['delta'] == 0 and p['lo'] == p['hi'] == 0 and p['better'] == p['worse'] == 0


def _row():
    c = lambda text, hush, rank, s: dict(text=text, hush=hush, rank=rank, nw=len(text.split()), m=s)
    return dict(top='A CAT', cand=[c('A CAT', -1.0, 0, [-9.0, -9.0, 2]), c('A HAT', -2.0, 1, [-1.0, -1.0, 2]),
                                   c('A BAT', -2.5, 7, [-0.1, -0.1, 2]), c('THE HAT', -1.5, None, [-0.5, -0.5, 2])])


def test_pick_keeps_the_app_answer_without_third_weight():
    assert E.pick([_row()], ['m'], ((0.0, 0.0), 0.0)) == ['A CAT']


def test_pick_third_model_reorders_within_top_k_only():
    assert E.pick([_row()], ['m'], ((1.0, 0.0), 0.0), K=5) == ['A HAT']       # rank 7 is outside the top 5
    assert E.pick([_row()], ['m'], ((1.0, 0.0), 0.0), K=100) == ['A BAT']


def test_pick_union_adds_the_third_models_own_candidates():
    assert E.pick([_row()], ['m'], ((0.2, 0.0), 0.0), K=5, union=False) == ['A HAT']
    assert E.pick([_row()], ['m'], ((0.2, 0.0), 0.0), K=5, union=True) == ['THE HAT']


def test_pick_skips_candidates_a_model_did_not_score():
    r = _row(); r['cand'][1]['m'] = None
    assert E.pick([r], ['m'], ((1.0, 0.0), 0.0), K=5) == ['A CAT']


def test_ctc_score_matches_forced_alignment():
    """_ctc_ll on a peaked posterior: the only path with probability is the target itself."""
    class Ctc:
        def log_softmax(self, x): return x
    lp = torch.full((6, 5), -1e4)
    for t, k in enumerate([1, 0, 2, 2, 0, 3]): lp[t, k] = 0.0
    ll = T._ctc_ll(Ctc(), lp, [[1, 2, 3], [1, 3, 2]])
    assert abs(float(ll[0])) < 1e-3 and float(ll[1]) < -1e3
