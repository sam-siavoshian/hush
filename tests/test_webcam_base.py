"""The shared starting weights (hush/webcam_base.py): nothing without a file, first in, what training starts from, and no change
for a personal model made before they came."""
import json
import pytest
import torch
import hush.recognizer as R
from hush import webcam_base as W


class Tiny(torch.nn.Module):
    def __init__(self, n=None, args=None):
        super().__init__()
        torch.manual_seed(0); self.a = torch.nn.Linear(3, 3); self.norm = torch.nn.LayerNorm(3)


@pytest.fixture
def make(tmp_path, monkeypatch):
    """The real constructor with tiny models and no beam search."""
    torch.save(Tiny().state_dict(), tmp_path / 'm.pth'); (tmp_path / 'm.json').write_text(json.dumps({}))
    monkeypatch.setattr(R, 'E2E', Tiny); monkeypatch.setattr(R.Recognizer, 'set_vocabulary', lambda self, w, x: None)
    monkeypatch.setattr('hush.ensemble.load_second_model', lambda *a: Tiny()); monkeypatch.delenv('HUSH_BASE_ADAPTER', raising=False)
    return lambda **k: R.Recognizer(**{**dict(model_path=tmp_path / 'm.pth', model_conf=tmp_path / 'm.json', second_model=str(tmp_path / 'm.pth'), fast=False), **k})


def same(m, sd): return all(torch.equal(v, sd[k]) for k, v in m.state_dict().items())


def save(p, base=None, key='norm.weight', **parts):
    sd = {k: {key: torch.full((3,), v).half()} for k, v in parts.items()}
    torch.save(W.tagged(sd, base), p); return str(p)


def test_without_a_file_the_weights_are_the_published_ones(make):
    r = make(base_adapter=None); assert r.base == '' and same(r.model, Tiny().state_dict()) and same(r.model2, Tiny().state_dict())


def test_a_personal_model_made_from_it_goes_on_top_and_comes_off_again(make, tmp_path):
    b = save(tmp_path / 'b.pt', main=2., second=3.); r = make(base_adapter=b); assert r.base == W.name(b) and not r.adapter_loaded
    assert r.load_adapter(save(tmp_path / 'p.pt', base=r.base, key='norm.bias', main=5., second=6.))
    assert (r.model.norm.bias[0], r.model.norm.weight[0], r.model2.norm.bias[0], r.model2.norm.weight[0]) == (5, 2, 6, 3)
    r.unload_adapter(); assert r.model.norm.weight[0] == 2 and r.model2.norm.weight[0] == 3 and r.model.norm.bias[0] == 0


def test_an_older_personal_model_reads_exactly_as_before(make, tmp_path):
    p = save(tmp_path / 'p.pt', key='norm.bias', main=5., second=6.)
    before, after = make(adapter_path=p), make(adapter_path=p, base_adapter=save(tmp_path / 'b.pt', main=2., second=3.))
    assert same(after.model, before.model.state_dict()) and same(after.model2, before.model2.state_dict())
    after.unload_adapter(); assert after.model.norm.weight[0] == 2 and after.model2.norm.weight[0] == 3


def test_a_second_model_that_comes_later_starts_from_it_too(make, tmp_path, monkeypatch):
    monkeypatch.setattr('hush.fast.speed_up', lambda m: None)
    r = make(base_adapter=save(tmp_path / 'b.pt', main=2., second=3.), second_model=None); assert r.model2 is None
    r.second_path = str(tmp_path / 'm.pth'); r.quantize = False; r._bring_second(); assert r.model2.norm.weight[0] == 3
    assert r.load_adapter(save(tmp_path / 'p.pt', key='norm.bias', main=5., second=6.)) and r.model2.norm.weight[0] == 1


@pytest.mark.parametrize('bad', ['missing', 'one model', 'wrong shape'])
def test_an_unusable_file_changes_nothing(make, tmp_path, bad):
    p = tmp_path / 'b.pt'
    if bad == 'one model': save(p, main=2.)
    if bad == 'wrong shape': torch.save({'main': {'norm.weight': torch.ones(3)}, 'second': {'norm.weight': torch.ones(4)}}, p)
    r = make(base_adapter=str(p)); assert r.base == '' and same(r.model, Tiny().state_dict()) and same(r.model2, Tiny().state_dict())


def test_which_file_is_used(tmp_path, monkeypatch):
    monkeypatch.delenv('HUSH_BASE_ADAPTER', raising=False); monkeypatch.setattr(W, 'FILE', str(tmp_path / 'none.pt')); assert W.shipped() is None
    f = save(tmp_path / 'b.pt', main=2., second=3.); monkeypatch.setattr(W, 'FILE', f); assert W.shipped() == f
    monkeypatch.setenv('HUSH_BASE_ADAPTER', 'off'); assert W.shipped() is None
    assert W.name(None) == '' and W.tagged({'main': 1}, '') == {'main': 1} and W.tagged({'main': 1}, 'x') == {'main': 1, 'base': 'x'}
    p = tmp_path / 'p.pt'; W.save_personal({'main': {}}, p); assert W.read(p) == {'main': {}}
    monkeypatch.delenv('HUSH_BASE_ADAPTER'); W.save_personal({'main': {}}, p); assert W.read(p) == {'main': {}, 'base': W.name(f)}
