"""--flare end to end with tiny stand-ins: training, personal models, download, and falling back to plain Hush. No downloads."""
import io, json, os, sys, types, zipfile
import numpy as np
import pytest
import torch
from hush import flare_get, flare_train, flare_vote
from hush.app import knows_flare, parse_args
from hush.flare import Flare
from hush.recognizer import Recognizer
from tests.test_flare import Pieces, clip


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """A tiny FLARE on disk, in the format hush.flare.convert writes."""
    import sentencepiece
    monkeypatch.setattr(sentencepiece.SentencePieceProcessor, 'LoadFromSerializedProto', lambda self, b: True)
    torch.manual_seed(0); m = Flare(d=128, layers=2, heads=2, kv_heads=1, n_tokens=12, d_dec=32)
    names = ['<s>', '<pad>', '</s>', '<unk>'] + ['\u2581' + w for w in 'a b c d e f g h'.split()]
    p = str(tmp_path / 'flare.pt'); torch.save(dict(model=m.state_dict(), symbols=names, spm=b'x'), p)
    return p


def voter(path):
    v = flare_vote.FlareVoter(path); v.model.sp = Pieces()
    return v


PAIRS = [(clip(12, s), t) for s, t in enumerate(('a b c', 'd e', 'f g h a'))]
SAME = lambda m, sd: all(torch.allclose(v, sd[k], atol=1e-5) for k, v in m.state_dict().items())


@pytest.mark.parametrize('mode', ['lora', 'front', 'enc'])
def test_training_learns_and_can_be_repeated_and_undone(saved, mode):
    v = voter(saved); before = {k: x.clone() for k, x in v.model.state_dict().items()}
    learned = flare_train.train(v.model, [(c, None, t) for c, t in PAIRS], mode=mode, epochs=2, lr=1e-3, log=lambda s: None)
    after = {k: x.clone() for k, x in v.model.state_dict().items()}
    assert after.keys() == before.keys() and not SAME(v.model, before) and not any(p.requires_grad for p in v.model.parameters())
    assert all(torch.equal(after[k], before[k]) for k in after if k.startswith('decoder.'))
    other = voter(saved); other.personal(learned); assert SAME(other.model, after)      # what is saved is what was trained
    other.personal({}); assert SAME(other.model, before)                                # and it can be taken out again
    if mode == 'lora': assert sum(x.numel() for x in learned.values()) < 0.6 * sum(x.numel() for x in before.values())


@pytest.fixture(autouse=True)
def enough_memory(monkeypatch):
    """The small models here need none of the memory the real FLARE asks for; tests about too little set their own number."""
    monkeypatch.setattr(flare_vote, 'free_memory', lambda: 16.0)


def test_what_the_voter_learns_is_what_is_saved(saved, monkeypatch):
    monkeypatch.setattr(flare_train, 'KEEP', 8); v = voter(saved); before = {k: x.clone() for k, x in v.model.state_dict().items()}
    part = v.learn(PAIRS[:2], first=PAIRS[2:]); assert not SAME(v.model, before) and all(x.dtype == torch.float16 for x in part.values())
    w = voter(saved); w.personal(part); assert SAME(w.model, v.model.state_dict())
    v.personal({}); assert SAME(v.model, before)


def test_without_memory_it_is_not_trained(saved, monkeypatch):
    from hush import adapt
    v = voter(saved); before = {k: x.clone() for k, x in v.model.state_dict().items()}; monkeypatch.setattr(flare_vote, 'free_memory', lambda: 3.0)
    class Rec: model, model2, _orig, _orig2, flare = torch.nn.Linear(1, 1), None, {}, {}, v; unload_adapter = _weights_changed = lambda self: None; _set_voting = lambda self, on: None
    monkeypatch.setattr(adapt, 'trainable_names', lambda m, mode: []); monkeypatch.setattr(adapt, 'adapt', lambda rec, pairs, **k: {})
    with pytest.raises(adapt.FlareUntrained, match='6 GB of free memory, there is 3.0') as e: adapt.adapt_models(Rec(), PAIRS)       # no personal model with an untrained FLARE
    assert SAME(v.model, before) and list(e.value.have) == ['main']       # what was trained before it is kept


def test_long_training_says_early_how_long_it_takes(saved):
    said = []; flare_train.train(voter(saved).model, [(c, None, t) for c, t in PAIRS] * 4, epochs=1, log=said.append)
    assert '12 clips, 1 passes: about 1 min' in said[0] and 'pass 1/1' in said[1]
    said = []; flare_train.train(voter(saved).model, [(c, None, t) for c, t in PAIRS], epochs=1, log=said.append); assert len(said) == 1


def test_compressed_training_keeps_the_strongest_changes(saved):
    v = voter(saved); before = {k: x.clone() for k, x in v.model.state_dict().items()}
    learned = flare_train.train(v.model, [(c, None, t) for c, t in PAIRS], mode='enc', epochs=1, lr=1e-3, log=lambda s: None); after = {k: x.clone() for k, x in v.model.state_dict().items()}
    full = flare_train.compress(learned, before.get, 63); small = flare_train.compress(learned, before.get, 8)       # 128 wide: 63 of 128 directions, and 8
    size = lambda sd: sum(x.numel() for x in sd.values()); assert size(small) < 0.35 * size(learned)
    off = {}
    for name, sd in (('full', full), ('small', small)):
        w = voter(saved); w.personal(sd); now = w.model.state_dict(); off[name] = sum(float((now[k] - after[k]).norm()) for k in after); w.personal({}); assert SAME(w.model, before)
    assert off['full'] < off['small'] < sum(float((before[k] - after[k]).norm()) for k in after)


def test_a_part_that_does_not_fit_is_refused(saved):
    v = voter(saved); before = {k: x.clone() for k, x in v.model.state_dict().items()}
    with pytest.raises(ValueError): v.personal({'fuse.weight': torch.zeros(3, 3)})
    with pytest.raises(ValueError): v.personal({'no.such': torch.zeros(3)})
    assert SAME(v.model, before)


# ---------------------------------------------------------------- inside the recognizer
OWN = [dict(text='FROM HUSH', score=-1., scores=dict(decoder=-1.), ntok=2)]


def recognizer(flare=None):
    r = Recognizer.__new__(Recognizer); r.model, r.model2, r.voting = torch.nn.Linear(2, 2), None, False
    r._orig, r._orig2, r.adapter_loaded, r.beam_search, r.quantize, r.accel = {}, {}, False, None, False, None
    r.encode = lambda crops, tta=False, features=None: 'enc'; r.decode = lambda enc, nbest: list(OWN); r.flare = flare
    return r


class Stub:
    active, keep, learned = True, 10, None
    def beside(self, crops, features, job): return 'heard', job()
    def __call__(self, rec, enc, own, heard, nbest): return [dict(own[0], text='FROM BOTH')]
    def personal(self, learned): self.learned = learned


def test_it_votes_and_any_failure_ends_in_hushs_own_text(capsys):
    assert recognizer()(None)[0]['text'] == 'FROM HUSH' and recognizer(Stub())(None)[0]['text'] == 'FROM BOTH'
    for broken in ('beside', '__call__'):
        S = type('S', (Stub,), {broken: lambda self, *a: 1 / 0}); r = recognizer(S())
        assert r(None)[0]['text'] == 'FROM HUSH' and r.flare is None and 'FLARE stops voting' in capsys.readouterr().out
        assert r(None)[0]['text'] == 'FROM HUSH' and r.last_enc == 'enc'      # a word fix can read the rest again (hush/refix.py)


def test_personal_models_with_and_without_a_part_for_it(tmp_path, capsys):
    main = {'weight': torch.ones(2, 2)}; old, new = str(tmp_path / 'old.pt'), str(tmp_path / 'new.pt')
    torch.save(dict(main=main), old); torch.save(dict(main=main, flare={'x': torch.ones(1)}), new); untrained = str(tmp_path / 'untrained.pt'); torch.save(dict(main=main, flare={}), untrained)
    assert knows_flare(str(tmp_path / 'none.pt')) and not knows_flare(old) and not knows_flare(untrained) and knows_flare(new)
    for p in (old, untrained):       # FLARE votes beside a personal model only if it was trained on the same person
        r = recognizer(Stub()); assert r.load_adapter(p) and not r.flare.active and r(None)[0]['text'] == 'FROM HUSH'
        said = capsys.readouterr().out; assert 'not trained on you' in said and '--fit --flare' in said
    assert r.load_adapter(new) and r.flare.active and r.flare.learned == {'x': torch.ones(1)} and r(None)[0]['text'] == 'FROM BOTH'
    r.unload_adapter(); assert r.flare.active and r.flare.learned == {} and not torch.equal(r.model.weight, main['weight'])


def test_a_new_personal_model_brings_flare_in(tmp_path, monkeypatch):
    p = str(tmp_path / 'new.pt'); torch.save(dict(main={'weight': torch.ones(2, 2)}, flare={'x': torch.ones(1)}), p)
    monkeypatch.setattr(flare_vote, 'open_voter', lambda path, q: Stub())
    r = recognizer(); r.load_adapter(p); assert r.flare is None          # the app was not started with --flare
    r.flare_path = 'auto'; r.load_adapter(p); assert r.flare.active


def test_a_personal_model_without_flare_brings_the_second_model_back(tmp_path, monkeypatch):
    from hush import ensemble, fast
    p, q = str(tmp_path / 'both.pt'), str(tmp_path / 'with.pt'); w = {'weight': torch.ones(2, 2)}
    torch.save(dict(main=w, second=w), p); torch.save(dict(main=w, flare={'x': torch.ones(1)}), q)
    monkeypatch.setattr(ensemble, 'load_second_model', lambda *a: torch.nn.Linear(2, 2)); monkeypatch.setattr(fast, 'speed_up', lambda m: None)
    r = recognizer(Stub()); r.device = r.enc_device = 'cpu'; r.token_list, r.train_args, r.second_path = [], None, 'second.pth'      # started with --flare: one Hush model
    r.load_adapter(q); assert r.model2 is None and r.flare.active
    r.load_adapter(p); assert r.voting and not r.flare.active and torch.equal(r.model2.weight, torch.ones(2, 2))
    r.load_adapter(q); assert not r.voting and r.flare.active


def test_turning_flare_on_with_an_older_personal_model_says_why_it_waits(tmp_path):
    from hush.app import why_no_flare
    p = str(tmp_path / 'adapter.pt'); torch.save(dict(main={}, second={}), p); assert not knows_flare(p)
    assert 'trained without FLARE' in why_no_flare(p) and '--fit --flare' in why_no_flare(p)
    (tmp_path / 'training_report.json').write_text('{"flare_out": "too little memory"}'); assert why_no_flare(p) == 'too little memory'


@pytest.fixture
def weighing(monkeypatch):
    """A recognizer that chooses its language model's weight itself; .built lists the weight of every search it built."""
    from hush import recognizer as R
    built = []; net = types.SimpleNamespace(to=lambda d: net, eval=lambda: net, scorers={})
    monkeypatch.setattr(R, 'get_beam_search_decoder', lambda model, tokens, lm, conf, penalty, ctc, weight, beam: built.append(weight) or net)
    def make(flare):
        r = recognizer(flare); r.auto_lm, r.device, r.token_list, r.lm_files, r.built = True, 'cpu', None, (None, None), built
        r.cfg = dict(beam=20, ctc_weight=0.1, lm_weight=None, penalty=0.0); r.set_vocabulary(['word'][:0], 1.0); return r
    return make


def test_language_model_weight_follows_flares_vote(weighing):
    r = weighing(Stub()); assert r.built == [0.15]
    r.let_flare_vote(True); assert r.built == [0.15]                          # nothing changed: no new search
    r.let_flare_vote(False); r.let_flare_vote(True); assert r.built == [0.15, 0.3, 0.15]      # what the held-out check does (hush/adapt.py)
    r.auto_lm = False; r.let_flare_vote(False); assert len(r.built) == 3      # a weight the caller chose stays


def test_language_model_weight_with_personal_models(weighing, tmp_path):
    main = {'weight': torch.ones(2, 2)}; old, new = str(tmp_path / 'old.pt'), str(tmp_path / 'new.pt')
    torch.save(dict(main=main), old); torch.save(dict(main=main, flare={'x': torch.ones(1)}), new)
    r = weighing(Stub()); r.load_adapter(old); assert r.built[-1] == 0.3      # no part for FLARE: the main model alone
    r.load_adapter(new); assert r.built[-1] == 0.15
    r.load_adapter(old); r.unload_adapter(); assert r.built[-1] == 0.15
    r.flare.personal = lambda learned: 1 / 0; r.load_adapter(new); assert not r.flare.active and r.built[-1] == 0.3      # its part does not fit


def test_language_model_weight_when_flare_cannot_load_or_breaks(weighing, tmp_path, monkeypatch, capsys):
    p = str(tmp_path / 'new.pt'); torch.save(dict(main={'weight': torch.ones(2, 2)}, flare={'x': torch.ones(1)}), p)
    r = weighing(None); r.flare_path = 'auto'; assert r.built == [0.3]
    monkeypatch.setattr(flare_vote, 'open_voter', lambda path, q: None); r.load_adapter(p); assert r.flare is None and r.built == [0.3]
    monkeypatch.setattr(flare_vote, 'open_voter', lambda path, q: Stub()); r.load_adapter(p); assert r.built == [0.3, 0.15]
    r.flare.beside = lambda *a: 1 / 0; assert r(None)[0]['text'] == 'FROM HUSH' and r.flare is None and r.built == [0.3, 0.15, 0.3]


def test_option_and_reasons_not_to_load(saved, tmp_path, monkeypatch):
    assert parse_args([]).flare == '' and parse_args(['--flare']).flare == 'auto' and parse_args(['--flare', 'f.pt']).flare == 'f.pt'
    said = []; assert flare_vote.open_voter(str(tmp_path / 'missing.pt'), say=said.append) is None and 'Hush reads as usual' in said[-1]
    monkeypatch.setattr(flare_vote, 'free_memory', lambda: 1.0)
    assert flare_vote.open_voter(saved, say=said.append) is None and 'free memory' in said[-1]
    monkeypatch.setattr(flare_vote, 'free_memory', lambda: None)        # a system that does not say: go ahead
    assert flare_vote.open_voter(saved, say=said.append) is not None
    monkeypatch.setattr(flare_get, 'HOME', str(tmp_path / 'home')); monkeypatch.setattr(flare_get, 'get', lambda size: (_ for _ in ()).throw(OSError('no network')))
    assert flare_vote.open_voter('auto', say=said.append) is None and 'research only' in said[-2] and 'no network' in said[-1]


# ---------------------------------------------------------------- download
def authors_file(monkeypatch):
    """A file like the authors': tensors, pickled helper objects, and optimizer state after them."""
    def cls(module, name):
        m = types.ModuleType(module); c = type(name, (), {'__module__': module}); setattr(m, name, c); monkeypatch.setitem(sys.modules, module, m); return c
    for i in range(1, 4): monkeypatch.setitem(sys.modules, '.'.join('fairseq.data.encoders'.split('.')[:i]), types.ModuleType('x'))
    D, B = cls('fairseq.data.dictionary', 'Dictionary')(), cls('fairseq.data.encoders.sentencepiece_bpe', 'SentencepieceBPE')()
    D.symbols = ['<s>', 'x']; B.sp = type('P', (), {})(); B.sp.raw = [1, 2]                  # stand-in for the tokenizer's bytes
    type(B.sp).__module__, type(B.sp).__qualname__, type(B.sp).__name__ = 'sentencepiece', 'SentencePieceProcessor', 'SentencePieceProcessor'
    real = sys.modules.get('sentencepiece'); fake = types.ModuleType('sentencepiece'); fake.SentencePieceProcessor = type(B.sp); sys.modules['sentencepiece'] = fake
    try:
        f = io.BytesIO(); torch.save(dict(model={'decoder.layer_norm.weight': torch.arange(40000.), 'encoder.w2v_model.mask_emb': torch.ones(3)},
                                          task_state=dict(target_dictionary=D, s2s_tokenizer=B), last_optimizer_state=dict(big=torch.ones(200000))), f)
    finally:
        if real is not None: sys.modules['sentencepiece'] = real
        else: del sys.modules['sentencepiece']
    return f.getvalue()


def test_download_takes_only_what_it_needs_and_refuses_anything_else(tmp_path, monkeypatch):
    data = authors_file(monkeypatch); asked = []
    def request(self, a, b): asked.append(b - a); return data[a:b], f'bytes {a}-{b - 1}/{len(data)}'
    monkeypatch.setattr(flare_get.Holes, 'request', request); monkeypatch.setattr(flare_get.time, 'sleep', lambda s: None)
    monkeypatch.setitem(flare_get.NEEDS, 'large', 1); quiet = lambda s: None
    with pytest.raises(ValueError, match='not the ones'): flare_get.get('large', str(tmp_path), quiet)          # another version of the weights
    assert os.listdir(tmp_path / 'large') == []
    from hush import flare; real = flare.convert
    monkeypatch.setattr(flare_get, 'fingerprint', lambda p: flare_get.FINGERPRINT['large']); asked.clear()
    out = torch.load(flare_get.get('large', str(tmp_path), quiet), weights_only=True)
    assert torch.equal(out['model']['decoder.layer_norm.weight'], torch.arange(40000.).half()) and list(out['model']) == ['decoder.layer_norm.weight']
    assert sum(asked) < 0.6 * len(data)                                                    # the optimizer's part stayed where it is
    data = bytearray(data); i = data.find(torch.arange(100., 110.).numpy().tobytes()); data[i] ^= 1                # one flipped bit
    with pytest.raises(AssertionError, match='damaged'): flare_get.get('large', str(tmp_path / 'b'), quiet)
    monkeypatch.setitem(flare_get.NEEDS, 'large', 1e18)
    with pytest.raises(OSError, match='free disk'): flare_get.get('large', str(tmp_path / 'c'), quiet)


# ---------------------------------------------------------------- the check on held-out clips
@pytest.fixture
def fitting(tmp_path, monkeypatch, capsys):
    """run(words wrong with FLARE, room for its training) -> (what was trained, what was said, the adapter, the report). Both trained Hush
    models get 0.3, the trained main model alone 0.4."""
    from hush import adapt
    data = tmp_path / 'calib'; data.mkdir()
    for i in range(80): np.save(data / f'c{i}.npy', clip(12)); (data / f'c{i}.txt').write_text('a b c')
    class Rec:
        flare_path, trained = '', False
        def __init__(self, flare): self.flare = flare
        def models(self): return [1] if self.flare else [1, 2]
        def let_flare_vote(self, on): self.flare.active = on
    def run(with_flare, room=True):
        trained = []
        def recognizer(a):
            if a.flare and room == 'never': raise adapt.FlareUntrained('there is 3.0 GB')
            return Rec(Stub() if a.flare else None)
        def models(rec, *a, have=None, **k):
            if rec.flare and not room: raise adapt.FlareUntrained('there is 3.0 GB')
            if rec.flare and room == 'late': raise adapt.FlareUntrained('there is 3.0 GB', have=dict(main={'x': torch.ones(1)}))
            rec.trained = True; trained.append(('FLARE' if rec.flare else 'both') + (' from main' if have and 'second' not in have else ' loaded' if have else ''))
            return dict(main={'x': torch.ones(1)}, **({'flare': {'y': torch.ones(1)}} if rec.flare else {'second': {'x': torch.ones(1)}}))
        monkeypatch.setattr(adapt, 'training_recognizer', recognizer); monkeypatch.setattr(adapt, 'adapt_models', models)
        monkeypatch.setattr(adapt, 'word_error', lambda rec, held: 0.5 if not rec.trained else 0.3 if rec.flare is None else with_flare if rec.flare.active else 0.4)
        out = str(tmp_path / 'adapter.pt'); monkeypatch.setattr(sys, 'argv', ['x', '--data', str(data), '--out', out, '--auto-data', '', '--voice-data', '', '--flare', 'f', '--device', 'cpu'])
        adapt.main(); return trained, capsys.readouterr().out, out, json.load(open(tmp_path / 'training_report.json'))
    return run


@pytest.mark.parametrize('with_flare, stays', [(0.2, True), (0.35, False)])      # 0.35: better than the main model alone, worse than both
def test_flare_must_beat_both_trained_hush_models(fitting, with_flare, stays):
    trained, said, out, report = fitting(with_flare)
    assert trained == ['FLARE', 'both from main'] + ['both loaded'] * (not stays)       # the main model is never trained twice
    assert knows_flare(out) == stays and ('stays out' in said) != stays and ('flare_out' in report) != stays
    if not stays: assert '30.0%' in report['flare_out'] and '35.0%' in report['flare_out'] and report['new_wer'] == 0.3 and report['installed']


@pytest.mark.parametrize('room', ('never', False))      # known before the training starts, or only when FLARE's turn comes
def test_without_room_for_flares_training_hush_trains_both_of_its_models(fitting, room):
    trained, said, out, report = fitting(0.1, room)
    assert trained == ['both'] and not knows_flare(out) and 'second' in torch.load(out, weights_only=True) and report['installed']
    line = next(l for l in said.splitlines() if 'stays out' in l); assert '3.0 GB' in line and 'close other programs' in line and '3.0 GB' in report['flare_out']


def test_in_the_terminal_it_stops_before_training_without_flare(monkeypatch):
    """python -m hush.train --fit --flare: a user waited 17 minutes for a model without FLARE. The app's window goes on instead."""
    from hush import adapt
    import argparse
    class Full(Stub):
        def check_room(self): raise MemoryError('training it needs 6 GB of free memory, there is 3.5 GB')
    monkeypatch.setattr(adapt, 'Recognizer', lambda **k: types.SimpleNamespace())
    ask = lambda stop: adapt.training_recognizer(argparse.Namespace(flare='f', single_model=False, flare_or_stop=stop))
    monkeypatch.setattr(flare_vote, 'open_voter', lambda path: Full())
    with pytest.raises(SystemExit, match='3.5 GB.*Nothing was trained.*train --fit$'): ask(True)
    with pytest.raises(adapt.FlareUntrained, match='3.5 GB'): ask(False)
    monkeypatch.setattr(flare_vote, 'open_voter', lambda path: None)
    with pytest.raises(SystemExit, match='Nothing was trained'): ask(True)
    assert ask(False).flare is None


def test_what_was_trained_before_flare_failed_is_not_trained_again(fitting, monkeypatch):
    from hush import adapt
    trained, said, out, report = fitting(0.1, 'late')
    assert trained == ['both from main'] and report['installed'] and 'second' in torch.load(out, weights_only=True)


@pytest.mark.parametrize('votes', (True, False))
def test_context_stays_out_of_the_search_while_flare_votes(votes):
    from hush.app import Hush
    app = types.SimpleNamespace(reader=types.SimpleNamespace(fusion=lambda text: 'fusion'), rec=types.SimpleNamespace(flare=types.SimpleNamespace(active=votes), fusion=None))
    assert Hush._use_context(app, 'Dear all,') is not votes
    assert (app.rec.fusion is None) is votes      # it would lift Hush's own sentences, not the ones FLARE brings
