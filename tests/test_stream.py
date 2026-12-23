"""Reading the video while it is mouthed (hush/stream.py) must give what reading it afterwards gives.
No model weights needed: python -m pytest tests/test_stream.py -q
(eval/stream_parity.py checks the real models on LRS3 clips and real videos.)"""
import os, sys, threading, time, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import torch

from hush import stream
from hush.roi import REF, mouth_crops, resample_to_25fps

torch.set_num_threads(1)


def tiny_conformer():
    from espnet.nets.pytorch_backend.transformer.encoder import Encoder
    torch.manual_seed(0)
    enc = Encoder(idim=80, attention_dim=32, attention_heads=4, linear_units=64, num_blocks=2, input_layer='conv3d',
                  dropout_rate=0.1, positional_dropout_rate=0.1, attention_dropout_rate=0.1,
                  encoder_attn_layer_type='rel_mha', macaron_style=True, use_cnn_module=True, cnn_module_kernel=31,
                  relu_type='swish').eval()
    with torch.no_grad():  # batch-norm statistics as after training
        for m in enc.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.running_mean.normal_(0, 0.1); m.running_var.uniform_(0.5, 1.5)
    return enc


def fake_rec(encoders=()):
    models = [types.SimpleNamespace(encoder=e) for e in encoders]
    return types.SimpleNamespace(weights_version=0, voting=len(models) > 1, accel=None,
                                 model=models[0] if models else None, models=lambda: models)


def camera_take(n=80, fps=30.0, seed=0, gaps=((0, 3), (30, 34), (77, 80)), drop=(12, 13, 50)):
    """Camera items (t, gray, landmarks) of a moving, talking face: jittery timestamps, dropped frames, and
    stretches without a face (at the start, in the middle, at the end)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:360, :480]
    items, t = [], 100.0
    for i in range(n):
        t += 1 / fps + rng.normal(0, 0.002) + (1 / fps if i in drop else 0)
        th = np.radians(4 * np.sin(i / 9)); R = 1.6 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        lm = REF @ R.T + np.array([150 + 10 * np.sin(i / 7), 40 + 4 * np.cos(i / 5)]) + rng.normal(0, 0.4, REF.shape)
        lm[48:68, 1] += (lm[48:68, 1] - lm[48:68, 1].mean()) * 0.3 * np.sin(i / 2)  # the mouth opens and closes
        img = (127 + 60 * np.sin(xx / 17 + i / 3) * np.cos(yy / 23) + rng.normal(0, 8, xx.shape)).clip(0, 255).astype(np.uint8)
        face = not any(a <= i < b for a, b in gaps)
        items.append((t, img, lm if face else None))
    return items


def offline_crops(frames):
    sel = resample_to_25fps([f[0] for f in frames])
    return mouth_crops([frames[i][1] for i in sel], [frames[i][2] for i in sel])


def streamed(frames, take_items, preroll=9, encoders=()):
    """Run a TakeStream the way the app does, but in this thread: start with the pre-roll, then one camera item
    at a time, letting the worker do all it can after each. Then crops of `frames` (the take as queued)."""
    take = stream.TakeStream(fake_rec(encoders), take_items[:preroll], threading.Condition(), encoders)
    take.work()
    for it in take_items[preroll:]:
        take.push(it); take.work()
    sel = resample_to_25fps([f[0] for f in frames])
    return take, take.mouth_crops([frames[i][1] for i in sel], [frames[i][2] for i in sel])


@pytest.mark.parametrize('seed', [0, 1])
def test_crops_made_during_the_take_are_the_offline_crops(seed):
    items = camera_take(seed=seed)
    take, crops = streamed(items, items)
    ref = offline_crops(items)
    assert crops.shape == ref.shape and np.array_equal(crops, ref)
    # all but the last ticks (smoothing looks 6 ticks ahead; no face after frame 77) were made during the take
    assert take.stats['crops_streamed'] >= take.stats['crops'] - 12


def test_a_shortened_take_is_still_exact():
    """Hands-free mode drops the still frames at the end of a take after it was streamed."""
    items = camera_take(seed=2, gaps=((40, 44),))
    frames = items[:60]
    take, crops = streamed(frames, items)
    assert np.array_equal(crops, offline_crops(frames))
    assert take.stats['crops_streamed'] > 30


@pytest.mark.parametrize('seed', [0, 1])
def test_steady_crops_made_during_the_take_are_the_offline_ones(seed):
    """With steady=True too, also for a take that was shortened after it was streamed."""
    items = camera_take(n=120, seed=seed, gaps=((0, 3), (60, 64)))
    sel = lambda f: resample_to_25fps([x[0] for x in f])
    for frames in (items, items[:90]):
        take = stream.TakeStream(fake_rec(), items[:9], threading.Condition(), (), steady=True); take.work()
        for it in items[9:]:
            take.push(it); take.work()
        fr, lm = [frames[i][1] for i in sel(frames)], [frames[i][2] for i in sel(frames)]
        crops, ref = take.mouth_crops(fr, lm), mouth_crops(fr, lm, steady=True)
        assert np.array_equal(crops, ref) and not np.array_equal(ref, mouth_crops(fr, lm))
        if frames is items:   # the last 26 ticks wait for the end
            assert take.stats['crops_streamed'] >= take.stats['crops'] - 30


def test_no_face_at_all():
    items = camera_take(n=30, gaps=((0, 30),))
    take, crops = streamed(items, items)
    assert crops is None and offline_crops(items) is None and take.features() is None


def whole(enc, crops):
    from hush.recognizer import Recognizer
    return enc(Recognizer.normalize(crops).unsqueeze(0), None)[0][0]


def test_encoder_output_from_streamed_front_end_rows():
    enc = tiny_conformer()
    items = camera_take(seed=3)
    with torch.no_grad():
        take, crops = streamed(items, items, encoders=[enc])
        rows = take.stats
        T = len(crops)
        for s, e in [(0, T), (0, 23), (23, 51), (51, T)]:   # the whole take, and pieces of a split one
            f = take.features(s, e)(enc)
            out = stream.encoder_tail(enc, f.unsqueeze(0))[0]
            ref = whole(enc, crops[s:e])
            assert out.shape == ref.shape
            assert (out - ref).abs().max() < 1e-5
    assert rows['rows_streamed'] >= T - 14    # the last few rows are made when the take ends; the rest during it
    assert len(take.fe[id(enc)]) < T + 3 * 2 * 2 + 1   # piece edges add a few rows, nothing is made twice


def test_front_end_rows_do_not_depend_on_neighbouring_frames_beyond_two():
    """The claim everything rests on: row t of the front-end depends on frames t-2 .. t+2 only, with zero frames
    beyond the clip; batch-norm (eval) and pooling are per frame."""
    enc = tiny_conformer()
    from hush.accel import test_clip
    x = test_clip(20, seed=1)
    with torch.no_grad():
        ref = enc.frontend(x[None, None])[0]
        y = x.clone(); y[:7] += 1.0; y[14:] -= 1.0        # change everything more than 2 frames from 9..11
        assert torch.equal(enc.frontend(y[None, None])[0][9:12], ref[9:12])
        assert not torch.equal(enc.frontend(y[None, None])[0][8], ref[8])
        assert torch.equal(enc.frontend(x[None, None, :5])[0][:3], ref[:3])   # clip start = zero frames


def test_weights_changed_during_the_take_means_offline():
    enc = tiny_conformer()
    items = camera_take(seed=4)
    take, crops = streamed(items, items, encoders=[enc])
    take.rec.weights_version += 1
    assert take.features() is None


def test_accel_or_gpu_encoders_are_not_streamed():
    e1, e2 = tiny_conformer(), tiny_conformer()
    rec = fake_rec([e1, e2])
    assert stream.stream_encoders(rec) == [e1, e2]
    rec.voting = False
    assert stream.stream_encoders(rec) == [e1]
    rec.voting = True
    rec.accel = types.SimpleNamespace(chosen={id(e1): object(), id(e2): None})
    assert stream.stream_encoders(rec) == [e2]


class FakeTracker:
    def __init__(self, items):
        self.lms = {round(t * 1000): lm for t, _, lm in items}

    def track(self, rgb, t_ms):
        return self.lms[round(t_ms)], None


def test_app_hooks(monkeypatch):
    """Drive the app's own step()/start()/release()/stop() with a real stream worker thread, a fake face tracker
    and a tiny encoder: the queued take's crops and encoder input are those of reading it afterwards."""
    from hush import app as happ
    import cv2
    enc = tiny_conformer()
    items = camera_take(n=90, seed=5, gaps=((50, 53),))
    a = happ.parse_args(['--no-preview'])
    h = happ.Hush.__new__(happ.Hush)
    h.a = a; h.act = None; h.train = None; h.rec = fake_rec([enc]); h.lm = FakeTracker(items)
    h.recording = False; h.key_down = False; h.stop_at = None; h.buf = []; h.preroll = []; h.dark_frames = 0
    h.status = ''; h.warn = ''; h.warn_until = 0
    import queue
    h.jobs = queue.Queue(); h.take = None
    h.streamer = stream.Streamer(h.rec)
    monkeypatch.setattr(happ.quality, 'mouth_brightness', lambda g, lm: 100.0)
    for k, (t, g, lm) in enumerate(items):
        if k == 12: h.start()
        if k == 80: h.release()
        h.step(t, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        time.sleep(0.004)
    frames = h.jobs.get_nowait()
    assert isinstance(frames, happ.Take) and frames.stream is not None
    assert frames[0][0] == items[12 - happ.PRE_ROLL][0]             # the pre-roll: the 9 frames before the key press
    crops, lms = h._crops(frames)
    plain = list(frames)
    ref, _ = happ.Hush._crops(h, plain)                              # a plain list: the offline way
    assert np.array_equal(crops, ref)
    with torch.no_grad():
        f = frames.stream.features()(enc)
        out = stream.encoder_tail(enc, f.unsqueeze(0))[0]
        assert (out - whole(enc, ref)).abs().max() < 1e-5
    assert frames.stream.stats['crops_streamed'] > 0


def test_new_weights_during_the_take_stop_the_rows_not_the_crops():
    enc = tiny_conformer()
    items = camera_take(seed=6)
    take = stream.TakeStream(fake_rec([enc]), items[:20], threading.Condition(), [enc])
    take.work()
    rows = len(take.fe[id(enc)])
    take.rec.weights_version += 1             # a personal model was loaded meanwhile
    for it in items[20:]:
        take.push(it); take.work()
        assert not take.pending()             # nothing left to do: the worker goes back to waiting
    assert len(take.fe[id(enc)]) == rows and len(take.order) > 40
    sel = resample_to_25fps([f[0] for f in items])
    crops = take.mouth_crops([items[i][1] for i in sel], [items[i][2] for i in sel])
    assert np.array_equal(crops, offline_crops(items)) and take.features() is None


def test_a_take_restarted_at_the_30_second_limit_is_followed(monkeypatch):
    """At the hard limit the app ends the take and goes on in a new one that starts with the current frame."""
    from hush import app as happ
    import cv2, queue
    h = happ.Hush.__new__(happ.Hush)
    h.a = happ.parse_args(['--no-preview']); h.act = None; h.train = None; h.rec = fake_rec([])
    h.recording = False; h.key_down = False; h.stop_at = None; h.buf = []; h.preroll = []; h.dark_frames = 0
    h.status = ''; h.warn = ''; h.warn_until = 0; h.jobs = queue.Queue()
    h.streamer = stream.Streamer(h.rec)
    monkeypatch.setattr(happ.quality, 'mouth_brightness', lambda g, lm: 100.0)
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, (240, 320), dtype=np.uint8)
    lm = REF * 1.2 + np.array([100.0, 20.0])
    h.lm = types.SimpleNamespace(track=lambda rgb, t: (lm + rng.normal(0, 0.3, lm.shape), None))
    frame = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h.key_down = True
    for k in range(int(31.5 * 25)):           # 25 fps camera
        if k == 3: h.start()
        h.step(k / 25, frame)
    assert h.jobs.qsize() == 1 and h.recording
    h.key_down = False; h.stop()
    first, second = h.jobs.get_nowait(), h.jobs.get_nowait()
    assert second.stream.items[0] is second[0]  # the new take's stream followed it
    for frames in (first, second):
        crops, _ = h._crops(frames)
        assert np.array_equal(crops, happ.Hush._crops(h, list(frames))[0])
    assert second.stream.stats['crops_streamed'] > 0
