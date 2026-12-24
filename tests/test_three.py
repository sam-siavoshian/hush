"""--three-models: who votes when, training in turn, keeping the best, and reading after training on a Mac's GPU. No downloads."""
import argparse, json, os, sys, types, weakref
import numpy as np
import pytest
import torch
from hush import adapt, ensemble, fast, flare_vote, three
from hush.app import parse_args
from hush.trainer import model_options
from tests.test_beam import LeftOnTheGPU
from tests.test_flare_option import Stub, clip, recognizer
from tests.test_flare_vote import rec  # noqa: F401  (a fixture)

W = {'weight': torch.ones(2, 2)}; F = {'x': torch.ones(1)}
FILES = dict(main=dict(main=W), both=dict(main=W, second=W), pair=dict(main=W, flare=F), three=dict(main=W, second=W, flare=F), untrained=dict(main=W, second=W, flare={}))


@pytest.fixture(autouse=True)
def enough_memory(monkeypatch): monkeypatch.setattr(flare_vote, 'free_memory', lambda: 32.0)


@pytest.fixture
def file(tmp_path):
    def make(kind): p = str(tmp_path / f'{kind}.pt'); torch.save(FILES[kind], p); return p
    return make


# ---------------------------------------------------------------- the option
def test_the_switch_is_off_and_brings_flare_with_it():
    a = parse_args([]); assert not a.three_models and a.flare == ''
    a = parse_args(['--flare']); assert not a.three_models
    assert parse_args(['--three-models']).flare == 'auto' and parse_args(['--three-models', '--flare', 'f.pt']).flare == 'f.pt'
    with pytest.raises(SystemExit): parse_args(['--three-models', '--single-model'])


def test_the_window_trains_what_the_app_runs():
    app = lambda **k: types.SimpleNamespace(rec=types.SimpleNamespace(**k)); one, two = app(model2=None), app(model2=1); ns = argparse.Namespace
    assert model_options(two, ns(flare='', three_models=False)) == [] and model_options(one, ns(flare='', three_models=False)) == ['--single-model']
    assert model_options(one, ns(flare='auto', three_models=True)) == ['--three-models', '--flare', 'auto']      # also while it reads with the pair
    # --flare took the second model's place: it is still compared with both Hush models. With --single-model there is only one.
    assert model_options(app(model2=None, second_path='x'), ns(flare='auto')) == ['--flare', 'auto']
    assert model_options(app(model2=None, second_path=''), ns(flare='auto')) == ['--single-model', '--flare', 'auto']


@pytest.mark.parametrize('kind, second, flare, says', [('main', False, False, 'FLARE beside it, not trained on you'), ('both', True, False, 'FLARE beside it, not trained on you'),
                                                       ('untrained', True, False, 'FLARE beside it'), ('pair', False, True, 'the second one beside them, not trained on you'), ('three', True, True, '')])
def test_at_the_start_no_untrained_model_joins_a_trained_one(file, kind, second, flare, says):
    got = three.plan(file(kind)); assert got[:2] == (second, flare) and says in got[2] and '\n' not in got[2] and bool(got[2]) == bool(says)
    assert not says or three.TRAIN in got[2]


def test_the_start_without_a_personal_model_or_without_memory(tmp_path, file, monkeypatch):
    none = str(tmp_path / 'none.pt'); assert three.plan(none) == (True, True, '')
    (tmp_path / 'broken.pt').write_text('x'); assert three.plan(str(tmp_path / 'broken.pt')) == (True, True, '')      # load_adapter ignores it too
    monkeypatch.setattr(flare_vote, 'free_memory', lambda: 5.0)
    for p in (none, file('three')):
        second, flare, why = three.plan(p); assert (second, flare) == (False, True) and '7.5 GB' in why and '5.0 GB' in why and '\n' not in why
    monkeypatch.setattr(flare_vote, 'free_memory', lambda: None); assert three.plan(none) == (True, True, '')


def test_what_the_last_training_left_out_is_explained(tmp_path, file):
    p = file('pair'); (tmp_path / 'training_report.json').write_text('{"second_out": "two read you better"}'); assert 'two read you better' in three.plan(p)[2]


# ---------------------------------------------------------------- personal models
@pytest.fixture
def running(monkeypatch):
    """A recognizer with three small stand-ins, as --three-models builds it."""
    monkeypatch.setattr(ensemble, 'load_second_model', lambda *a: torch.nn.Linear(2, 2)); monkeypatch.setattr(fast, 'speed_up', lambda m: None)
    def make(second=True):
        r = recognizer(Stub()); r.device = r.enc_device = 'cpu'; r.token_list, r.train_args, r.second_path, r.three = [], None, 'second.pth', True
        if second: r._bring_second(); r.voting = True
        return r
    return make


@pytest.mark.parametrize('kind, votes', [('main', 'the main Hush model alone'), ('both', 'both Hush models'), ('untrained', 'both Hush models'),
                                         ('pair', 'the main Hush model and FLARE'), ('three', 'both Hush models and FLARE')])
@pytest.mark.parametrize('second', (True, False))      # is the second model loaded when the personal model arrives?
def test_every_personal_model_loads_and_says_who_votes(running, file, kind, votes, second, capsys):
    r = running(second); assert three.who(r) == ('both Hush models and FLARE' if second else 'the main Hush model and FLARE') + ', as shipped'
    capsys.readouterr(); assert r.load_adapter(file(kind)); said = capsys.readouterr().out
    assert said.count('Reading with ' + votes + ', trained on you\n') == 1
    if kind in ('both', 'main', 'untrained'): assert 'FLARE does not vote' in said
    if kind == 'pair' and second: assert 'second model does not vote' in said
    r.load_adapter(file('three')); assert three.who(r) == 'both Hush models and FLARE, trained on you' and torch.equal(r.model2.weight, W['weight'])
    r.unload_adapter(); assert three.who(r) == 'both Hush models and FLARE, as shipped' and not torch.equal(r.model2.weight, W['weight'])


def test_without_memory_a_running_app_leaves_the_second_model_out(running, file, monkeypatch, capsys):
    monkeypatch.setattr(flare_vote, 'free_memory', lambda: 1.0); r = running(False); r.load_adapter(file('three'))
    assert r.model2 is None and three.who(r) == 'the main Hush model and FLARE, trained on you' and '1.0 GB' in capsys.readouterr().out


def test_flare_alone_reads_a_file_for_three_as_before(running, file, capsys):
    r = running(False); r.three = False; r.load_adapter(file('three')); assert r.model2 is None and not r.voting and r.flare.active and 'Reading with' not in capsys.readouterr().out


def test_when_flare_breaks_both_hush_models_go_on(running, file):
    r = running(); r.load_adapter(file('three')); r.flare.beside = lambda *a: 1 / 0
    assert r(None)[0]['text'] == 'FROM HUSH' and three.who(r) == 'both Hush models, trained on you'


# ---------------------------------------------------------------- training
@pytest.fixture
def fitting(tmp_path, monkeypatch, capsys):
    """run(words wrong of each version, ...) -> (what happened in turn, what was said, the personal file, the report)."""
    data = tmp_path / 'calib'; data.mkdir(); out = str(tmp_path / 'adapter.pt'); log, alive = [], weakref.WeakSet()
    for i in range(80): np.save(data / f'c{i}.npy', clip(12)); (data / f'c{i}.txt').write_text('a b c')
    class Voter(Stub):
        fails = False
        def __init__(self): alive.add(self)
        def learn(self, pairs, first, seed):
            log.append(f'FLARE trained beside {len([x for x in alive if isinstance(x, Rec)])} recognizers')
            if self.fails: raise MemoryError('there is 2.0 GB')
            return dict(F)
    class Rec:
        def __init__(self, flare=None, second_model=None, **k):
            self.flare, self.model, self.model2 = flare, torch.nn.Linear(2, 2), torch.nn.Linear(2, 2); self.voting, self.trained, self._orig, self._orig2, self.adapter_loaded = True, False, {}, {}, False
            log.append(f'loaded beside {len([x for x in alive if isinstance(x, Rec)])}: ' + ('three' if flare else 'both')); alive.add(self)
        def models(self): return [self.model, self.model2]
        def let_flare_vote(self, on): self.flare.active = on
        def _set_voting(self, on): self.voting = on
        def _weights_changed(self): pass
        def unload_adapter(self): self.trained = False
        def load_adapter(self, path): self.trained = True; return True
    def word_error(r, held):
        if not r.adapter_loaded: return 0.6
        return errs['both' if r.flare is None or not r.flare.active else 'three' if r.voting else 'pair']
    errs = {}
    def run(three_, pair, both, *more, fails=False, clips=80):
        errs.update(three=three_, pair=pair, both=both); log.clear(); Voter.fails = fails
        for i in range(clips, 80):
            if os.path.exists(data / f'c{i}.txt'): os.remove(data / f'c{i}.txt'); os.remove(data / f'c{i}.npy')
        monkeypatch.setattr(sys, 'argv', ['x', '--data', str(data), '--out', out, '--auto-data', '', '--voice-data', '', '--device', 'cpu', '--three-models', *more])
        adapt.main(flare_or_stop=True)
        return list(log), capsys.readouterr().out, out, json.load(open(tmp_path / 'training_report.json'))
    monkeypatch.setattr(adapt, 'Recognizer', Rec); monkeypatch.setattr(flare_vote, 'open_voter', lambda path, *a: Voter()); monkeypatch.setattr(adapt, 'word_error', word_error)
    monkeypatch.setattr(ensemble, 'SECOND_MODEL', __file__); monkeypatch.setattr(adapt, 'trainable_names', lambda m, mode: ['weight'])
    monkeypatch.setattr(adapt, 'adapt', lambda r, pairs, **k: log.append('Hush trained') or dict(W))
    return run


def test_each_part_is_trained_once_and_given_back_first(fitting):
    log, said, out, report = fitting(0.2, 0.3, 0.4)
    assert log == ['loaded beside 0: three', 'loaded beside 0: both', 'Hush trained', 'Hush trained', 'FLARE trained beside 0 recognizers', 'loaded beside 0: three']
    assert three.parts(out) == {'main', 'second', 'flare'} and report['new_wer'] == 0.2 and report['compared'] == dict(three=0.2, pair=0.3, both=0.4) and report['models'] == 3 and report['installed']
    assert 'all three 20.0%, main model and FLARE 30.0%, both Hush models 40.0%' in said and 'original 60.0%' in said


def test_the_pair_is_kept_if_it_reads_better(fitting):
    log, said, out, report = fitting(0.35, 0.3, 0.4)
    assert three.parts(out) == {'main', 'flare'} and report['new_wer'] == 0.3 and report['models'] == 2 and log.count('Hush trained') == 2
    assert 'second model stays out' in said and '35.0%' in report['second_out'] and '35.0%' in three.plan(out)[2]


def test_both_hush_models_are_kept_if_they_read_better(fitting):
    log, said, out, report = fitting(0.35, 0.3, 0.25)
    assert three.parts(out) == {'main', 'second'} and report['new_wer'] == 0.25 and log.count('Hush trained') == 2      # not trained again
    assert 'FLARE stays out' in said and '30.0%' in report['flare_out'] and '30.0%' in three.plan(out)[2]


@pytest.mark.parametrize('other, kept', [('pair', {'main', 'flare'}), ('both', {'main', 'second'})])
def test_all_three_are_kept_unless_another_is_clearly_better(fitting, other, kept):
    errs = lambda x: dict(dict(three_=0.33, pair=0.4, both=0.4), **{other: x})
    log, said, out, report = fitting(**errs(0.301))      # 2.9 points better: may be chance, and Hush says what it did
    assert three.parts(out) == set(three.PARTS) and report['new_wer'] == 0.33 and report['models'] == 3
    line = next(l for l in said.splitlines() if 'All three are kept' in l); assert '33.0%' in line and '30.1%' in line
    log, said, out, report = fitting(**errs(0.300))      # 3.0 points
    assert three.parts(out) == kept and report['new_wer'] == 0.3 and 'All three are kept' not in said


def test_ties_and_a_clear_win(capsys):
    assert three.best(dict(three=.3, pair=.3, both=.3)) == 'three' and three.best(dict(three=.4, pair=.3, both=.3)) == 'pair'
    three.keep({}, dict(three=.2, pair=.3, both=.3)); assert 'All three are kept' not in capsys.readouterr().out


def test_all_three_within_the_margin_must_still_beat_the_untrained_models(fitting):
    log, said, out, report = fitting(0.62, 0.61, 0.9)      # untrained: 60%
    assert not os.path.exists(out) and not report['installed'] and 'NOT INSTALLED' in said


def test_too_few_clips_to_check(fitting):
    log, said, out, report = fitting(0.2, 0.3, 0.4, clips=20)
    assert three.parts(out) == {'main', 'second', 'flare'} and log.count('Hush trained') == 2 and 'NOT CHECKED' in said and 'nobody has checked' in said


def test_when_flares_training_fails_the_trained_hush_models_are_kept(fitting):
    log, said, out, report = fitting(0.2, 0.3, 0.4, fails=True)
    assert three.parts(out) == {'main', 'second'} and log.count('Hush trained') == 2 and '2.0 GB' in report['flare_out'] and three.TRAIN in report['flare_out'] and report['installed']


def test_a_new_model_that_reads_worse_is_not_installed(fitting):
    log, said, out, report = fitting(0.7, 0.8, 0.9); assert not os.path.exists(out) and not report['installed'] and 'NOT INSTALLED' in said


def test_it_stops_before_training(fitting, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(flare_vote, 'free_memory', lambda: 4.0)
    with pytest.raises(SystemExit, match=r'4\.0 GB.*Hush itself.*Nothing was trained'): fitting(0.2, 0.3, 0.4)
    monkeypatch.setattr(flare_vote, 'free_memory', lambda: 32.0); monkeypatch.setattr(flare_vote, 'open_voter', lambda *a: None)
    with pytest.raises(SystemExit, match='Nothing was trained'): fitting(0.2, 0.3, 0.4)
    monkeypatch.setattr(ensemble, 'SECOND_MODEL', str(tmp_path / 'missing'))
    with pytest.raises(SystemExit, match='setup_hush.sh'): fitting(0.2, 0.3, 0.4)
    assert not os.path.exists(tmp_path / 'adapter.pt')


def test_the_app_window_stops_too(fitting, monkeypatch):
    """Without flare_or_stop (the app's window) --three-models stops as well: half a training would replace a better model."""
    monkeypatch.setattr(flare_vote, 'free_memory', lambda: 4.0); a = argparse.Namespace(three_models=True, flare='auto', single_model=False)
    with pytest.raises(SystemExit, match='Nothing was trained'): adapt.training_recognizer(a)


def test_learning_from_normal_use_trains_all_three(fitting, tmp_path):
    auto = tmp_path / 'auto'; auto.mkdir()
    for i in range(70): np.save(auto / f'u{i}.npy', clip(12)); (auto / f'u{i}.txt').write_text('a b c')
    p = pytest.MonkeyPatch(); p.setattr(adapt, 'use_check', lambda r, held: (-0.5, 1.0))
    try: log, said, out, report = fitting(0.2, 0.3, 0.4, '--auto-data', str(auto), clips=0)
    finally: p.undo()
    assert three.parts(out) == {'main', 'second', 'flare'} and log.count('Hush trained') == 2 and report['mode'] == 'from_use'


# ---------------------------------------------------------------- a Mac's GPU
@pytest.fixture
def both_hush(rec):  # noqa: F811
    """Two tiny Hush models that vote, with the real word pieces."""
    import copy
    from espnet.nets.batch_beam_search import BatchBeamSearch
    r = copy.copy(rec); r.model, r.model2, r.voting = copy.deepcopy(rec.model), copy.deepcopy(rec.model), True
    with torch.no_grad(): r.model2.decoder.output_layer.weight.mul_(1.1)
    from espnet.nets.scorers.ctc import CTCPrefixScorer
    n = len(r.token_list); d2, c2 = ensemble.OwnInputDecoder(r.model2.decoder), ensemble.OwnInputCTC(r.model2.ctc, n - 1); d2.x = c2.x = torch.randn(9, 16, generator=torch.Generator().manual_seed(2))
    s = dict(decoder=r.model.decoder, ctc=CTCPrefixScorer(r.model.ctc, n - 1), decoder2=d2, ctc2=c2)
    r.beam_search = BatchBeamSearch(beam_size=5, vocab_size=n, weights=dict(decoder=.45, ctc=.05, decoder2=.45, ctc2=.05), scorers=s, sos=n - 1, eos=n - 1, token_list=r.token_list, pre_beam_score_key='full').eval()
    return r, (torch.randn(9, 16, generator=torch.Generator().manual_seed(1)), d2.x)


@pytest.mark.parametrize('left', ((0,), (1,), (0, 1)))      # which decoder's position table the GPU still holds after training
@torch.no_grad()
def test_all_three_read_right_after_training_on_the_mac_gpu(both_hush, left):
    """A user's Mac crashed there after 17 minutes: model.to('cpu') leaves plain tensors on the GPU. Hush's search and the scores it gives FLARE's sentences."""
    from hush.beam import FastBeamSearch
    r, enc = both_hush; tables = [r.model.decoder.embed[1], r.model2.decoder.embed[1]]
    read = lambda: [(h.yseq.tolist(), h.score) for h in FastBeamSearch(r.beam_search, r.token_list)(enc[0], nbest=5)]
    judge = lambda: [h['score'] for h in flare_vote.HushScores(r)(enc, ['GOOD MORNING', 'HELLO'])]
    want = read(), judge(); assert want[0] and all(np.isfinite(want[1]))
    for job, w in ((read, want[0]), (judge, want[1])):
        for i in left: tables[i].pe = tables[i].pe.as_subclass(LeftOnTheGPU)
        assert job() == w and all(type(tables[i].pe) is torch.Tensor for i in left)


def test_every_part_is_saved_and_kept_on_the_cpu(monkeypatch):
    """What training returns goes into the next recognizer and into the file: nothing of it may stay on the GPU."""
    moved = []; class_ = type('OnGPU', (LeftOnTheGPU,), {})
    class Net(torch.nn.Linear):
        def to(self, d): moved.append(d); return self
    r = types.SimpleNamespace(model=Net(2, 2), model2=Net(2, 2), _orig={}, _orig2={}, flare=None, adapter_loaded=False, unload_adapter=lambda: None, _set_voting=lambda on: None, _weights_changed=lambda: None)
    monkeypatch.setattr(adapt, 'trainable_names', lambda m, mode: ['weight']); monkeypatch.setattr(adapt, 'adapt', lambda rec, pairs, **k: {'weight': torch.ones(2, 2).as_subclass(class_)})
    monkeypatch.setattr(class_, 'detach', lambda self: self)
    out = adapt.adapt_models(r, [], device='mps'); assert moved == ['mps', 'cpu'] * 2 and all(type(p['weight']) is torch.Tensor for p in out.values())
