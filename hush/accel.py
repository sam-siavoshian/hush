"""Optional faster video encoders ("seeing"): the same network, run by whichever engine is fastest here.

The encoder (ResNet front-end + conformer) is one fixed feed-forward computation per sentence, the kind of work
the Mac's GPU / Neural Engine and graph runtimes are built for. Two things kept it on the plain CPU so far:
every sentence has a new length (the Mac GPU rebuilds its kernels for each new shape), and nothing but PyTorch
could run the model. This module fixes both:

* `MaskedEncoder` re-expresses the encoder for clips padded to a few fixed lengths ("buckets"), with masking
  that makes the padded result equal the unpadded one (not approximately: the padding cannot leak, see below),
  and with the 3-D convolution written as a 2-D one so Core ML / the Neural Engine can take it.
* Backends: PyTorch (CPU or MPS, on buckets so MPS kernels are built once per bucket), ONNX Runtime
  (CPU or its CoreML provider) and Core ML (CPU / GPU / Neural Engine).
* `choose(rec)` measures the usable backends at start-up (like hush/tune.py) and keeps one only if it is clearly
  faster than what the app does now and reproduces its output; anything missing or failing is skipped silently.

Exported graphs live in ~/.hush/accel/<fingerprint of the encoder weights>/ (never in the repo). Build them with

    python -m hush.accel build            # ONNX + Core ML for the models (and personal adapter) the app uses
    python -m hush.accel check            # parity of every built backend against PyTorch on this computer

A personal adapter changes encoder weights, hence the fingerprint: exported graphs made before training are not
used afterwards (the PyTorch backends always follow the live weights), until `build` is run again.

Why padding is exact: (1) the first 3-D convolution has no bias, so zero frames after the clip act exactly like
its own zero padding; (2) the rest of the front-end works frame by frame; (3) attention never looks at padded
frames (their scores get -10000 before the softmax) and relative positions do not depend on the padded length;
(4) the conformer's depthwise convolution gets zeros at padded frames, again like its own zero padding.
"""
import hashlib, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

HOME = os.path.join(os.path.expanduser('~'), '.hush', 'accel')
BUCKETS = (32, 50, 75, 100, 125, 150, 200, 300)  # frames at 25 fps: 1.3 s ... 12 s; longer clips use plain PyTorch
MASK_NEG = 1e4  # exp(-1e4) is exactly 0 in 32-bit and 16-bit floats, and -1e4 fits in 16 bits


def bucket_for(n, buckets=BUCKETS):
    for b in buckets:
        if n <= b:
            return b
    return None


# ---------------------------------------------------------------------------------------------------------
# The encoder, re-expressed for padded input. Shares the original modules (and so the live weights).
# ---------------------------------------------------------------------------------------------------------
class MaskedEncoder(torch.nn.Module):
    """forward(x, mask): x (L, 88, 88) normalized frames with zeros after the clip, mask (1, L) of 1/0 floats
    -> (L, D); rows of real frames equal the original encoder's output on the unpadded clip.

    Works for the Auto-AVSR conformer (espnet Encoder) and the USR 2.0 transformer (eval/usr2net Encoder):
    both are Conv3dResNet -> linear -> relative-position layers -> layer norm."""

    def __init__(self, encoder, static=False):
        super().__init__()
        self.enc = encoder
        self.static = static  # True: bake the clip length into a traced graph (Core ML); False: keep it free (ONNX)
        self.frontend = getattr(encoder, 'frontend', None) or encoder.frontend_v
        emb = encoder.embed
        if isinstance(emb, torch.nn.Sequential):  # espnet: Sequential(Linear, RelPositionalEncoding)
            self.linear, self.pos = emb[0], emb[1]
        else:                                     # usr2: linear_v, then embed = RelPositionalEncoding
            self.linear, self.pos = encoder.linear_v, emb
        if not hasattr(self.pos, 'pe') or not hasattr(encoder.encoders[0].self_attn, 'linear_pos'):
            raise ValueError('not a relative-position encoder')

    def _n(self, v):
        return int(v) if self.static else v

    # -- front-end: Conv3d(1, 64, (5,7,7)) over time == Conv2d over 5 stacked neighbouring frames
    def _frontend(self, x):
        f3 = self.frontend.frontend3D
        conv, bn = f3[0], f3[1]
        xp = F.pad(x, (0, 0, 0, 0, 2, 2))                                        # two zero frames each side
        n = self._n(xp.shape[0])
        x5 = torch.stack([xp[i:n - 4 + i] for i in range(5)], dim=1)             # (L, 5, 88, 88)
        y = F.conv2d(x5, conv.weight[:, 0], None, stride=conv.stride[1:], padding=conv.padding[1:])
        y = F.batch_norm(y, bn.running_mean, bn.running_var, bn.weight, bn.bias, False, 0.0, bn.eps)
        y = y * torch.sigmoid(y)
        mp = f3[3]
        y = F.max_pool2d(y, mp.kernel_size[1:], mp.stride[1:], mp.padding[1:])
        tr = self.frontend.trunk
        return tr.layer4(tr.layer3(tr.layer2(tr.layer1(y)))).mean((2, 3))                                      # (L, 512)

    def _rel_shift(self, x):  # (1, H, L, 2L-1) -> (1, H, L, L), as espnet RelPositionMultiHeadedAttention.rel_shift
        b, h, l, w = [self._n(v) for v in x.shape]
        x = torch.cat([x.new_zeros((b, h, l, 1)), x], dim=-1).reshape(b, h, w + 1, l)
        return x[:, :, 1:].reshape(b, h, l, w)[:, :, :, :l]

    def _attn(self, att, x, pos_emb, neg):
        h, dk = att.h, att.d_k
        L = self._n(x.shape[1])
        q = att.linear_q(x).reshape(1, L, h, dk)
        k = att.linear_k(x).reshape(1, L, h, dk).transpose(1, 2)
        v = att.linear_v(x).reshape(1, L, h, dk).transpose(1, 2)
        p = att.linear_pos(pos_emb).reshape(1, -1, h, dk).transpose(1, 2)
        qu = (q + att.pos_bias_u).transpose(1, 2)
        qv = (q + att.pos_bias_v).transpose(1, 2)
        ac = torch.matmul(qu, k.transpose(-2, -1))
        bd = self._rel_shift(torch.matmul(qv, p.transpose(-2, -1)))
        scores = (ac + bd) / math.sqrt(dk) + neg
        o = torch.matmul(torch.softmax(scores, dim=-1), v)
        return att.linear_out(o.transpose(1, 2).reshape(1, L, h * dk))

    @staticmethod
    def _conv(cm, x, mask):
        x = cm.pointwise_cov1(x.transpose(1, 2))
        a, b = x.chunk(2, dim=1)
        x = a * torch.sigmoid(b) * mask                                          # zeros where the clip has ended
        x = cm.norm(cm.depthwise_conv(x))
        x = cm.pointwise_cov2(x * torch.sigmoid(x))
        return x.transpose(1, 2)

    def _layer(self, layer, x, pos_emb, mask, neg):
        g_mha = getattr(layer, 'gamma_mha', 1.0)                                 # usr2 layer scale
        g_ff = getattr(layer, 'gamma_ff', None)
        if g_ff is None:
            g_ff = getattr(layer, 'ff_scale', 1.0)
        if getattr(layer, 'macaron_style', False):
            x = x + layer.ff_scale * layer.feed_forward_macaron(layer.norm_ff_macaron(x))
        x = x + g_mha * self._attn(layer.self_attn, layer.norm_mha(x), pos_emb, neg)
        cm = getattr(layer, 'conv_module', None)
        if cm is not None:
            x = x + self._conv(cm, layer.norm_conv(x), mask)
        x = x + g_ff * layer.feed_forward(layer.norm_ff(x))
        if cm is not None:
            x = layer.norm_final(x)
        return x

    def forward(self, x, mask):
        L = self._n(x.shape[0])
        x = self.linear(self._frontend(x)).unsqueeze(0) * self.pos.xscale        # (1, L, D)
        pe = self.pos.pe
        c = int(pe.shape[1]) // 2  # the table is a fixed buffer: its size is a constant
        pos_emb = pe[:, c - L + 1:c + L].to(device=x.device, dtype=x.dtype)  # pe is a plain attribute: it does not follow .to()
        m3 = mask.unsqueeze(1)                                                   # (1, 1, L)
        neg = (m3.unsqueeze(1) - 1.0) * MASK_NEG                                 # (1, 1, 1, L): 0 or -1e4
        for layer in self.enc.encoders:
            x = self._layer(layer, x, pos_emb, m3, neg)
        return self.enc.after_norm(x)[0]


def pad_clip(x, L):
    """x (T, 88, 88) -> (x padded with zero frames to L, mask (1, L))."""
    T = x.shape[0]
    mask = torch.zeros(1, L, dtype=x.dtype, device=x.device); mask[:, :T] = 1
    if L > T:
        x = torch.cat([x, x.new_zeros((L - T,) + tuple(x.shape[1:]))], 0)
    return x, mask


def fingerprint(encoder):
    """Short id of the encoder's weights (changes when a personal adapter replaces any of them). Hashes the exact
    bytes of every 61st number of every tensor, so it does not depend on threads or device. ~0.05 s."""
    h = hashlib.sha1()
    with torch.no_grad():
        for k, v in encoder.state_dict().items():
            if v.is_floating_point():
                h.update(k.encode()); h.update(str(tuple(v.shape)).encode())
                h.update(v.detach().reshape(-1)[::61].float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def model_dir(encoder):
    return os.path.join(HOME, fingerprint(encoder))


# ---------------------------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------------------------
def export_onnx(encoder, path, example_len=50, opset=17):
    """One ONNX file with a free clip length: inputs x (L,88,88), mask (1,L); output enc (L,D)."""
    import warnings
    m = MaskedEncoder(encoder).eval()
    x, mask = pad_clip(torch.randn(example_len - 7, 88, 88), example_len)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter('ignore')
        try:  # the TorchScript exporter (the one checked at full size); newer PyTorch may drop it
            torch.onnx.export(m, (x, mask), tmp, input_names=['x', 'mask'], output_names=['enc'], opset_version=opset,
                              dynamic_axes={'x': {0: 'L'}, 'mask': {1: 'L'}, 'enc': {0: 'L'}}, do_constant_folding=True,
                              dynamo=False)
        except Exception:
            import contextlib, io
            L = torch.export.Dim('L', min=8, max=max(BUCKETS))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                torch.onnx.export(m, (x, mask), tmp, input_names=['x', 'mask'], output_names=['enc'], dynamo=True,
                                  dynamic_shapes={'x': {0: L}, 'mask': {1: L}})
    os.replace(tmp, path)
    return path


def export_coreml(encoder, path, buckets=BUCKETS, precision='fp16', verbose=True):
    """One Core ML package with one fixed-shape function per bucket (named L<frames>), sharing one copy of the
    weights. Fixed shapes are what the Neural Engine and the GPU compile best. Needs coremltools >= 8 and, to
    run, macOS 15+. Conversion also works on Linux; prediction only on macOS."""
    import shutil, tempfile, warnings
    import coremltools as ct
    m = MaskedEncoder(encoder, static=True).eval()
    prec = ct.precision.FLOAT16 if precision == 'fp16' else ct.precision.FLOAT32
    work = tempfile.mkdtemp(prefix='hush_coreml_', dir=os.path.dirname(path) or None)
    try:
        desc = ct.utils.MultiFunctionDescriptor()
        for L in buckets:
            t = time.time()
            x, mask = pad_clip(torch.randn(max(L - 3, 1), 88, 88), L)
            with warnings.catch_warnings(), torch.no_grad():
                warnings.simplefilter('ignore')
                traced = torch.jit.trace(m, (x, mask), check_trace=False)
                ml = ct.convert(traced, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS15,
                                inputs=[ct.TensorType('x', shape=x.shape, dtype=np.float32),
                                        ct.TensorType('mask', shape=mask.shape, dtype=np.float32)],
                                outputs=[ct.TensorType('enc', dtype=np.float32)], compute_precision=prec,
                                skip_model_load=True)
            p = os.path.join(work, f'L{L}.mlpackage'); ml.save(p); del ml, traced
            desc.add_function(p, src_function_name='main', target_function_name=f'L{L}')
            if verbose:
                print(f'    {L} frames converted in {time.time() - t:.0f}s', flush=True)
        desc.default_function_name = f'L{buckets[min(2, len(buckets) - 1)]}'
        tmp = path + '.tmp.mlpackage'
        shutil.rmtree(tmp, ignore_errors=True)
        ct.utils.save_multifunction(desc, tmp)
        shutil.rmtree(path, ignore_errors=True)
        os.replace(tmp, path)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return path


def build(encoders, onnx=True, coreml=True, precision='fp16', buckets=BUCKETS, verbose=True):
    """Export every encoder into ~/.hush/accel/<fingerprint>/ (skips what is already there)."""
    made = []
    for enc in encoders:
        d = model_dir(enc); os.makedirs(d, exist_ok=True)
        jobs = []
        if onnx:
            jobs.append((os.path.join(d, 'encoder.onnx'), lambda p: export_onnx(enc, p)))
        if coreml:
            jobs.append((os.path.join(d, f'encoder_{precision}.mlpackage'),
                         lambda p: export_coreml(enc, p, buckets, precision, verbose)))
        for p, fn in jobs:
            if os.path.exists(p):
                if verbose: print(f'  already built: {p}')
                continue
            t = time.time()
            try:
                fn(p); made.append(p)
                if verbose: print(f'  built {p} in {time.time() - t:.0f}s', flush=True)
            except Exception as e:
                if verbose: print(f'  could not build {os.path.basename(p)}: {type(e).__name__}: {str(e)[:300]}', flush=True)
    return made


# ---------------------------------------------------------------------------------------------------------
# Backends: callables  x (T, 88, 88) float tensor on CPU -> (T, D) float tensor on CPU, or raise.
# ---------------------------------------------------------------------------------------------------------
class TorchBucketed:
    """PyTorch on fixed lengths, on the device the encoder is on. On MPS this is the point: kernels are built
    once per bucket, not once per sentence. Uses the live weights, so it stays right when a personal adapter
    is loaded or removed."""
    live = True

    def __init__(self, encoder, buckets=BUCKETS):
        self.buckets = buckets
        self.m = MaskedEncoder(encoder).eval()
        self.enc = encoder
        self.name = f'torch-{self.device.type}-buckets'

    @property
    def device(self):
        return next(self.enc.parameters()).device

    @torch.no_grad()
    def __call__(self, x):
        T = x.shape[0]
        L = bucket_for(T, self.buckets)
        if L is None:
            raise ValueError('clip longer than the largest bucket')
        xp, mask = pad_clip(x.to(self.device), L)
        return self.m(xp, mask)[:T].float().cpu()


class OnnxBackend:
    live = False

    def __init__(self, encoder, provider='cpu', threads=None, buckets=BUCKETS):
        import onnxruntime as ort
        path = os.path.join(model_dir(encoder), 'encoder.onnx')
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        so = ort.SessionOptions(); so.log_severity_level = 3
        so.intra_op_num_threads = threads or torch.get_num_threads()  # the count hush/tune.py measured
        self.fixed_shapes = provider != 'cpu'
        if provider == 'cpu':
            providers = ['CPUExecutionProvider']
        else:  # the CoreML provider compiles per shape: feed bucket lengths only
            if 'CoreMLExecutionProvider' not in ort.get_available_providers():
                raise RuntimeError('this onnxruntime has no CoreML provider')
            providers = [('CoreMLExecutionProvider', {'ModelFormat': 'MLProgram', 'MLComputeUnits': 'ALL',
                                                      'ModelCacheDirectory': model_dir(encoder)}),
                         'CPUExecutionProvider']
        self.sess = ort.InferenceSession(path, so, providers=providers)
        self.buckets = buckets
        self.name = f'onnx-{provider}'

    def __call__(self, x):
        T = x.shape[0]
        L = bucket_for(T, self.buckets) if self.fixed_shapes else T
        if L is None or T > max(self.buckets) or T < 8:  # outside what every export accepts: this sentence only
            raise ValueError('clip outside the exported lengths')
        xp, mask = pad_clip(x, L)
        out = self.sess.run(['enc'], {'x': xp.numpy().astype(np.float32), 'mask': mask.numpy().astype(np.float32)})[0]
        return torch.from_numpy(out[:T].astype(np.float32))


class CoreMLBackend:
    """units: 'cpu' (CPU_ONLY), 'gpu' (CPU_AND_GPU), 'ne' (CPU_AND_NE), 'all' (ALL). Functions (one per bucket)
    load on first use; the system caches its compiled form, so later starts are fast."""

    UNITS = dict(cpu='CPU_ONLY', gpu='CPU_AND_GPU', ne='CPU_AND_NE', all='ALL')
    live = False

    def __init__(self, encoder, units='all', precision='fp16'):
        if sys.platform != 'darwin':
            raise RuntimeError('Core ML runs on macOS only')
        import coremltools as ct
        self.ct = ct
        self.path = os.path.join(model_dir(encoder), f'encoder_{precision}.mlpackage')
        if not os.path.exists(self.path):
            raise FileNotFoundError(self.path)
        self.units = getattr(ct.ComputeUnit, self.UNITS[units])
        self.buckets = tuple(sorted(int(n[1:]) for n in self._functions()))
        if not self.buckets:
            raise RuntimeError('no bucket functions in the package')
        self.models = {}
        self.name = f'coreml-{units}-{precision}'
        self.fixed_shapes = True

    def _functions(self):
        spec = self.ct.utils.load_spec(self.path)
        return [f.name for f in spec.description.functions if f.name.startswith('L') and f.name[1:].isdigit()]

    def _model(self, L):
        if L not in self.models:
            self.models[L] = self.ct.models.MLModel(self.path, compute_units=self.units, function_name=f'L{L}')
        return self.models[L]

    def __call__(self, x):
        T = x.shape[0]
        L = bucket_for(T, self.buckets)
        if L is None:
            raise ValueError('clip longer than the largest bucket')
        xp, mask = pad_clip(x, L)
        out = self._model(L).predict({'x': xp.numpy().astype(np.float32), 'mask': mask.numpy().astype(np.float32)})['enc']
        return torch.from_numpy(np.asarray(out)[:T].astype(np.float32))


def candidates(encoder, cheap=False):
    """(name, constructor) of every backend that could work here. cheap: only those that cost little to try
    (what the app tries by itself when nothing was measured with `python -m hush.accel check`)."""
    c = [('torch-buckets', lambda: TorchBucketed(encoder)),
         ('onnx-cpu', lambda: OnnxBackend(encoder, 'cpu'))]
    if sys.platform == 'darwin' and not cheap:
        for prec in ('fp16', 'fp32'):
            for u in ('gpu', 'all', 'ne', 'cpu'):
                c.append((f'coreml-{u}-{prec}', lambda u=u, prec=prec: CoreMLBackend(encoder, u, prec)))
        c.append(('onnx-coreml', lambda: OnnxBackend(encoder, 'coreml')))
    return c


def make_backend(encoder, name):
    for n, make in candidates(encoder):
        if n == name or (name.startswith('torch-') and n == 'torch-buckets'):
            return make()
    raise KeyError(name)


# ---------------------------------------------------------------------------------------------------------
# Measuring and choosing
# ---------------------------------------------------------------------------------------------------------
def rel_error(a, b):
    """Largest row-wise relative difference between two encoder outputs (T, D)."""
    a, b = a.float(), b.float()
    return float(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)).max())


@torch.no_grad()
def reference(encoder, x):
    """The plain PyTorch encoder on x (T, 88, 88), on whatever device the encoder is on."""
    dev = next(encoder.parameters()).device
    if hasattr(encoder, 'frontend_v'):
        out = encoder(xs_v=x.to(dev).unsqueeze(0))  # USR 2.0: its front-end adds the channel axis itself
    else:
        out = encoder(x.to(dev).unsqueeze(0).unsqueeze(0), None)[0]
    return out[0].float().cpu()


def test_clip(T=60, seed=0):
    """A deterministic stand-in clip with image-like statistics (smooth, moving), normalized like real crops."""
    g = torch.Generator().manual_seed(seed)
    base = F.interpolate(torch.rand(1, 1, 8, 8, generator=g), size=(88, 88), mode='bilinear', align_corners=False)[0, 0]
    drift = F.interpolate(torch.rand(1, 1, T, 6, 6, generator=g), size=(T, 88, 88), mode='trilinear', align_corners=False)[0, 0]
    return ((0.6 * base + 0.4 * drift) - 0.421) / 0.165


# Sentences never repeat a length, so time on a new length each call (this is what makes plain PyTorch on the
# Mac GPU slow: it rebuilds its kernels per shape). All of these fall in one bucket (75 frames).
TIMING_LENGTHS = (58, 63, 67, 71)


def time_backend(fn, clips=None, first=None):
    """(mean seconds per clip after one warm-up call, outputs). The warm-up uses a length of its own; its
    duration (loading / compiling) is appended to the list `first` if given."""
    clips = clips if clips is not None else [test_clip(T, seed=T) for T in TIMING_LENGTHS]
    t = time.perf_counter()
    fn(test_clip(max(len(clips[0]) - 6, 1), seed=52))
    if first is not None:
        first.append(time.perf_counter() - t)
    outs, t = [], time.perf_counter()
    for c in clips:
        outs.append(fn(c))
    return (time.perf_counter() - t) / len(clips), outs


# 32-bit engines reproduce PyTorch to ~1e-5; 16-bit ones (GPU / Neural Engine) to ~1e-2. Above this a backend is
# treated as broken, not as "slightly different" (effect of 16-bit on the words: eval/accel_results.log).
TOLERANCE = 0.05
MIN_GAIN = 0.85   # a backend must take at most 85% of plain PyTorch's time to be worth switching to


def measure(encoder, cheap=False, tolerance=TOLERANCE, only=None, try_mps=True, lengths=TIMING_LENGTHS):
    """Time and check every candidate against plain PyTorch on the CPU. Returns (rows, best backend or None);
    rows are (name, seconds per clip or None, largest relative error or None, note)."""
    clips = [test_clip(T, seed=T) for T in lengths]
    start = next(encoder.parameters()).device.type
    if start != 'cpu':
        encoder.to('cpu')
    t_ref, refs = time_backend(lambda v: reference(encoder, v), clips)
    rows = [('torch-cpu (plain)', t_ref, 0.0, '')]
    if start != 'cpu':  # the app runs this encoder on the GPU: that, not the CPU, is what a backend has to beat
        try:
            encoder.to(start)
            t_ref = time_backend(lambda v: reference(encoder, v), clips)[0]
            rows.append((f'torch-{start} (plain, what the app uses)', t_ref, None, ''))
        except Exception:
            pass
        encoder.to('cpu')
    best, best_t = None, t_ref * MIN_GAIN

    def consider(name, make):
        nonlocal best, best_t
        try:
            first, t0 = [], time.perf_counter()
            b = make()
            t, outs = time_backend(b, clips, first)
            err = max(rel_error(o, r) for o, r in zip(outs, refs))
            ok = all(o.shape == r.shape and bool(torch.isfinite(o).all()) for o, r in zip(outs, refs)) and err < tolerance
            note = f'first use {first[0] + (time.perf_counter() - t0 - first[0] - t * len(clips)):.1f} s' + ('' if ok else '; output differs: not used')
        except Exception as e:
            b, t, err, ok, note = None, None, None, False, f'{type(e).__name__}: {str(e)[:110]}'
        rows.append((getattr(b, 'name', name), t, err, note))
        if ok and t < best_t:
            best, best_t = b, t
            return True
        return False

    for name, make in candidates(encoder, cheap):
        if name != 'torch-buckets' and (only is None or name == only):
            consider(name, make)
    if only is None or only.startswith('torch-'):
        consider('torch-buckets', lambda: TorchBucketed(encoder))
        mps = getattr(torch.backends, 'mps', None)
        if try_mps and mps is not None and mps.is_available():
            won = False
            try:
                encoder.to('mps')
                if not cheap:
                    rows.append(('torch-mps (plain)',) + _plain_row(encoder, clips, refs))
                won = consider('torch-buckets', lambda: TorchBucketed(encoder))
            except Exception as e:
                rows.append(('torch-mps', None, None, f'{type(e).__name__}: {str(e)[:110]}'))
            if not won:
                encoder.to('cpu')
    if best is None or not getattr(best, 'live', False):
        encoder.to(start)  # nothing runs these weights elsewhere: back where the app had them
    return rows, best


def _plain_row(encoder, clips, refs):
    t, outs = time_backend(lambda v: reference(encoder, v), clips)
    return t, max(rel_error(o, r) for o, r in zip(outs, refs)), 'for comparison only'


def _choice_file(encoder):
    return os.path.join(model_dir(encoder), 'choice.json')


def _versions():
    v = [sys.platform, torch.__version__]
    for mod in ('onnxruntime', 'coremltools'):
        try:
            v.append(__import__(mod).__version__)
        except Exception:
            v.append('-')
    return v


def save_choice(encoder, backend):
    import json
    try:
        os.makedirs(model_dir(encoder), exist_ok=True)
        with open(_choice_file(encoder), 'w') as f:
            json.dump(dict(backend=backend.name if backend else None, versions=_versions()), f)
    except Exception:
        pass


def choose_backend(encoder, verbose=False, explore=True):
    """The backend the app uses for this encoder, or None for plain PyTorch.

    If `python -m hush.accel check` or the benchmark recorded which backend won for these weights on this
    software, only that one is loaded and re-checked (correct, and still faster than PyTorch right now).
    Otherwise, with explore, the cheap candidates are measured and the result recorded; without it (the app's
    default, so an untried engine never slows a start) plain PyTorch is used."""
    import json
    rows = best = None
    try:
        c = json.load(open(_choice_file(encoder)))
        if c.get('versions') == _versions():
            if c.get('backend') is None:
                return None
            rows, best = measure(encoder, only=c['backend'])
    except Exception:
        pass
    if rows is None:
        if not explore:
            return None
        rows, best = measure(encoder, cheap=True)
        save_choice(encoder, best)
    if verbose:
        t_ref = rows[0][1]
        t = next((r[1] for r in rows if best is not None and r[0] == best.name and r[1]), t_ref)
        print(f'Seeing with {best.name if best else "PyTorch"}: {t * 1000:.0f} ms for a 2.6 s clip'
              + (f' (PyTorch: {t_ref * 1000:.0f} ms)' if best else ''), flush=True)
    return best


class Accel:
    """What the Recognizer holds: one chosen backend per model, re-chosen when the weights change."""

    def __init__(self, verbose=False, explore=True):
        self.verbose = verbose
        self.explore = explore
        self.chosen = {}  # id(encoder) -> backend or None

    def backend(self, encoder):
        key = id(encoder)
        if key not in self.chosen:
            dev = next(encoder.parameters()).device
            try:
                self.chosen[key] = choose_backend(encoder, self.verbose, self.explore)
            except Exception:
                self.chosen[key] = None
                try:
                    encoder.to(dev)  # a failed check must not leave the encoder somewhere the app did not put it
                except Exception:
                    pass
        return self.chosen[key]

    def weights_changed(self, encoders=()):
        """Call after loading / unloading an adapter: an exported graph no longer matches the weights. Backends
        that run the live weights are kept; the others are chosen again (by the new weights) on the next clip."""
        for e in encoders:
            b = self.chosen.get(id(e), False)
            if b is None or (b is not False and not b.live):
                del self.chosen[id(e)]

    def warm(self, encoder, max_frames=150):
        """Run every bucket up to max_frames once, so no sentence pays for a first-time compile."""
        b = self.backend(encoder)
        if b is None:
            return
        for L in getattr(b, 'buckets', ()):
            if L <= max_frames and getattr(b, 'fixed_shapes', True):
                if self.run(encoder, test_clip(L, seed=L)) is None:
                    return

    def run(self, encoder, x):
        """x (T, 88, 88) -> (T, D) on CPU, or None to make the caller use plain PyTorch."""
        b = self.backend(encoder)
        if b is None:
            return None
        try:
            out = b(x)
            if out.shape[0] != x.shape[0] or not bool(torch.isfinite(out).all()):
                raise RuntimeError('bad output')
            return out
        except ValueError:      # clip longer than the largest bucket: this sentence only
            return None
        except Exception as e:  # anything else: stop using it for this model
            if self.verbose:
                print(f'Encoder engine {b.name} failed ({type(e).__name__}); back to PyTorch', flush=True)
            self.chosen[id(encoder)] = None
            return None


# ---------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------
def app_recognizer(single=False, **kw):
    """The recognizer as the app builds it (both models if present, personal adapter if present), accel off."""
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    from hush.webcam_base import shipped
    adapter = os.path.join(os.path.expanduser('~'), '.hush', 'adapter.pt')
    two = SECOND_MODEL if (os.path.exists(SECOND_MODEL) and not single) else None
    return Recognizer(beam=20, second_model=two, adapter_path=adapter if os.path.exists(adapter) else None,
                      base_adapter=shipped(), **kw)


def print_rows(rows):
    for name, t, err, note in rows:
        print(f'  {name:<22} ' + (f'{t * 1000:7.0f} ms   max rel. error {err:.1e}   ' if t is not None else ' ' * 12) + note, flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=['build', 'check'])
    ap.add_argument('--no-onnx', action='store_true'); ap.add_argument('--no-coreml', action='store_true')
    ap.add_argument('--precision', default='fp16', choices=['fp16', 'fp32'])
    ap.add_argument('--single-model', action='store_true')
    a = ap.parse_args()
    try:
        from hush import tune; tune.choose(verbose=False)
    except Exception:
        pass
    rec = app_recognizer(a.single_model)
    encs = [m.encoder for m in rec.models()]
    if a.cmd == 'build':
        print(f'Building into {HOME} (per model: about 0.75 GB for ONNX, 0.4 GB for 16-bit Core ML; a few minutes) ...', flush=True)
        build(encs, onnx=not a.no_onnx, coreml=not a.no_coreml, precision=a.precision)
    for i, enc in enumerate(encs):
        rows, best = measure(enc)
        save_choice(enc, best)
        print(f'model {i + 1} (weights {fingerprint(enc)}), per 2.6 s clip:')
        print_rows(rows)
        print(f'  -> the app will use: {best.name if best else "plain PyTorch"}')


if __name__ == '__main__':
    main()
