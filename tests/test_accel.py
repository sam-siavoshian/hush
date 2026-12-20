import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import torch
from hush import accel

torch.set_num_threads(1)


def tiny_conformer():
    from espnet.nets.pytorch_backend.transformer.encoder import Encoder
    torch.manual_seed(0)
    enc = Encoder(idim=80, attention_dim=32, attention_heads=4, linear_units=64, num_blocks=2, input_layer='conv3d',
                  dropout_rate=0.1, positional_dropout_rate=0.1, attention_dropout_rate=0.1,
                  encoder_attn_layer_type='rel_mha', macaron_style=True, use_cnn_module=True, cnn_module_kernel=31,
                  relu_type='swish').eval()
    with torch.no_grad():  # batch-norm statistics as after training, so the test would catch a wrong fold
        for m in enc.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.running_mean.normal_(0, 0.1); m.running_var.uniform_(0.5, 1.5)
    return enc


def test_padding_to_a_bucket_does_not_change_the_output():
    enc = tiny_conformer()
    for T in (9, 31, 40):
        x = accel.test_clip(T, seed=T)
        ref = accel.reference(enc, x)
        out = accel.TorchBucketed(enc, buckets=(32, 64))(x)
        assert out.shape == ref.shape
        assert accel.rel_error(out, ref) < 1e-4


def test_usr_style_encoder_is_supported():
    usr = pytest.importorskip('eval.usr2net.nets.pytorch_backend.transformer.encoder_av')
    torch.manual_seed(0)
    enc = usr.Encoder(idim=512, attention_dim=32, attention_heads=4, linear_units=64, num_blocks=2).eval()
    x = accel.test_clip(21)
    assert accel.rel_error(accel.TorchBucketed(enc, buckets=(32,))(x), accel.reference(enc, x)) < 1e-4


def test_longer_than_the_largest_bucket_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(accel, 'HOME', str(tmp_path))
    enc = tiny_conformer()
    a = accel.Accel()
    a.chosen[id(enc)] = accel.TorchBucketed(enc, buckets=(16,))
    assert a.run(enc, accel.test_clip(12)) is not None
    assert a.run(enc, accel.test_clip(20)) is None          # the caller then uses plain PyTorch
    assert a.chosen[id(enc)] is not None                    # ... for that sentence only

    class Broken:
        live, name = False, 'broken'
        def __call__(self, x): raise RuntimeError('engine died')
    a.chosen[id(enc)] = Broken()
    assert a.run(enc, accel.test_clip(12)) is None and a.chosen[id(enc)] is None


def test_exported_graphs_are_tied_to_the_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(accel, 'HOME', str(tmp_path))
    enc = tiny_conformer()
    before = accel.fingerprint(enc)
    with torch.no_grad():
        next(enc.frontend.parameters()).add_(0.01)          # what a personal adapter does
    assert accel.fingerprint(enc) != before


def test_onnx_export_matches(tmp_path, monkeypatch):
    pytest.importorskip('onnx'); pytest.importorskip('onnxruntime')
    monkeypatch.setattr(accel, 'HOME', str(tmp_path))
    enc = tiny_conformer()
    accel.build([enc], onnx=True, coreml=False, verbose=False)
    b = accel.OnnxBackend(enc, 'cpu', threads=1)
    for T in (13, 37):                                  # one file, any length
        x = accel.test_clip(T, seed=T)
        assert accel.rel_error(b(x), accel.reference(enc, x)) < 1e-4
    rows, best = accel.measure(enc, try_mps=False, lengths=(12, 14))          # never raises; missing engines are just rows
    assert rows[0][0] == 'torch-cpu (plain)' and all(len(r) == 4 for r in rows)
