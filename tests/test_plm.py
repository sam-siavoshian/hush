import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from hush.plm import PersonalLM, FusedLM, attach, history_texts, writing_texts, load_personal
from hush.recognizer import ROOT

UNITS = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
TOKENS = ['<blank>'] + [w.split()[0] for w in open(UNITS).read().splitlines()] + ['<eos>']
V, EOS = len(TOKENS), len(TOKENS) - 1
TEXT = 'The salmon run up the river every spring. We count the salmon at the weir.'


def uniform(n=1):
    return torch.full((n, V), -math.log(V))


def prefix(plm, text):
    return torch.tensor([[EOS] + sum(plm.pieces(text), [])])


def test_empty_model_changes_nothing():
    plm = PersonalLM(TOKENS)
    lp = torch.randn(3, V).log_softmax(-1)
    assert plm.fuse(lp, torch.full((3, 4), 7)) is lp
    assert plm.token_delta([5, 6], 7, -3.0) == 0.0


def test_written_continuation_gains_and_nothing_else_moves():
    plm = PersonalLM(TOKENS); plm.add(TEXT)
    ys = prefix(plm, 'WE COUNT THE'); nxt = plm.pieces('SALMON')[0][0]
    lp = uniform(); out = plm.fuse(lp, ys)
    assert out[0, nxt] > lp[0, nxt] + 1.0
    never = [i for i in range(1, V - 1) if (i,) not in plm.counts.get((), {}) and i not in plm.counts[()]][:50]
    assert torch.equal(out[0, never], lp[0, never])          # boost only: unseen pieces keep their score
    assert out[0, EOS] == lp[0, EOS]
    # a history that was never written: only the single-piece counts apply, far weaker
    far = plm.fuse(lp, prefix(plm, 'XYLOPHONE QUARTZ'))
    assert lp[0, nxt] < far[0, nxt] < out[0, nxt]


def test_token_delta_matches_fuse():
    for kw in (dict(), dict(boost_only=False), dict(gain=2.0, order=3)):
        plm = PersonalLM(TOKENS, **kw); plm.add(TEXT)
        seq = sum(plm.pieces('WE COUNT THE SALMON AT NIGHT'), [])
        lp = torch.randn(1, V).log_softmax(-1)
        for j, t in enumerate(seq):
            out = plm.fuse(lp, torch.tensor([[EOS] + seq[:j]]))
            assert abs(float(out[0, t] - lp[0, t]) - plm.token_delta(seq[:j], t, float(lp[0, t]))) < 1e-4
        assert plm.token_delta(seq, EOS, -2.0) == 0.0


def test_share_of_personal_text_is_capped():
    plm = PersonalLM(TOKENS, boost_only=False, order=2, cap1=0.2, cap=0.5)
    for _ in range(3000): plm.add('yes yes yes yes')
    lp = uniform(); out = plm.fuse(lp, prefix(plm, 'YES'))
    other = plm.pieces('RIVER')[0][0]
    assert float(out[0, other] - lp[0, other]) >= math.log(0.8 * 0.5) - 1e-4   # the built-in model keeps (1-cap) per order
    assert abs(float(out.exp().sum()) - 1.0) < 0.01 + float(lp[0, EOS].exp())     # still a distribution (eos aside)


def test_remove_undoes_add():
    plm = PersonalLM(TOKENS); plm.add('Good morning team')
    before = (json.dumps(sorted((str(k), sorted(v.items())) for k, v in plm.counts.items())), dict(plm.total), len(plm))
    plm.add('The salmon run'); plm.remove('The salmon run')
    assert (json.dumps(sorted((str(k), sorted(v.items())) for k, v in plm.counts.items())), dict(plm.total), len(plm)) == before
    plm.remove('Good morning team')
    assert not plm.counts and not plm.total and len(plm) == 0


def test_sequences_do_not_cross_texts_and_unknown_pieces_split_runs():
    plm = PersonalLM(TOKENS); plm.add('alpha'); plm.add('beta')
    a, b = plm.pieces('ALPHA')[0], plm.pieces('BETA')[0]
    assert b[0] not in plm.counts.get((a[-1],), {})
    assert all(0 < i < EOS for run in plm.pieces('room 12b is free') for i in run)


class FakeLM(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.lin = torch.nn.Linear(2, 2)
    def batch_score(self, ys, states, xs):
        return uniform(len(ys)), [len(y) for y in ys]
    def score(self, y, state, x):
        return uniform()[0], len(y)
    def select_state(self, state, i, new_id=None):
        return state[i]


class FakeBeam:
    def __init__(self, lm):
        self.scorers = {'lm': lm, 'decoder': object()}; self.full_scorers = dict(self.scorers); self.nn_dict = {'lm': lm}


def test_attach_and_detach():
    lm = FakeLM(); bs = FakeBeam(lm); plm = PersonalLM(TOKENS); plm.add(TEXT)
    assert attach(bs, plm) and isinstance(bs.scorers['lm'], FusedLM) and bs.full_scorers['lm'] is bs.scorers['lm'] is bs.nn_dict['lm']
    attach(bs, plm)                                       # twice: still one wrapper around the same model
    assert bs.scorers['lm'].lm is lm
    ys = prefix(plm, 'WE COUNT THE'); nxt = plm.pieces('SALMON')[0][0]
    s, st = bs.scorers['lm'].batch_score(ys, [None], None)
    s1, _ = bs.scorers['lm'].score(ys[0], None, None)
    assert s[0, nxt] > uniform()[0, nxt] and torch.allclose(s[0], s1) and st == [ys.size(1)]
    assert not attach(bs, None) and bs.scorers['lm'] is lm and bs.full_scorers['lm'] is lm and bs.nn_dict['lm'] is lm
    assert not attach(type('B', (), dict(scorers={}, full_scorers={}, nn_dict={}))(), plm)   # no language model: nothing to do


def test_reads_history_and_writing_folder(tmp_path):
    home = tmp_path / '.hush'
    for d in ('auto', 'calib', 'history', 'writing/sub'): (home / d).mkdir(parents=True)
    (home / 'auto' / 'auto_1.txt').write_text('See you at the weir')
    (home / 'calib' / 'fix_2.txt').write_text('Count the salmon')
    (home / 'calib' / 'cal_3.txt').write_text('A training prompt that is not my text')
    (home / 'history' / '4.json').write_text(json.dumps(dict(text='See you at the weir.', alts=[], conf=0.9)))
    (home / 'history' / '5.json').write_text(json.dumps(dict(text='Back at noon.', alts=[], conf=0.9)))
    (home / 'history' / '6.json').write_text('not json')
    (home / 'writing' / 'notes.txt').write_text('The weir needs repair.\n\nOrder timber.')
    (home / 'writing' / 'sub' / 'log.md').write_text('Salmon count was high.')
    (home / 'writing' / 'photo.jpg').write_bytes(b'\xff\xd8')
    h = history_texts(str(home))
    assert sorted(h) == ['Back at noon.', 'Count the salmon', 'See you at the weir']
    w = writing_texts(str(home / 'writing'))
    assert sorted(w) == ['Order timber.', 'Salmon count was high.', 'The weir needs repair.']
    assert sum(len(x.split()) for x in writing_texts(str(home / 'writing'), max_words=4)) <= 6
    plm, nh, nw = load_personal(TOKENS, str(home))
    assert nh == 11 and nw == 10 and len(plm) > 15
    empty, a, b = load_personal(TOKENS, str(tmp_path / 'nothing'))
    assert len(empty) == 0 and a == b == 0
