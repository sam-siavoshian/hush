"""Which engine runs the video encoders fastest on this computer, and what would a bigger model cost?

    python -m hush.accel_bench             # builds the ONNX / Core ML encoders if missing (a few minutes, ~1.2 GB per model)
    python -m hush.accel_bench --no-build  # only time what is already built
    python -m hush.accel_bench --no-usr    # skip the timing of USR 2.0-sized models (random weights, up to 4 GB of memory)

Prints, for each of the app's models: seconds per 2.6 s clip and the difference from PyTorch for PyTorch on the
CPU, PyTorch on the Mac GPU (plain, and on fixed clip lengths), ONNX Runtime (CPU, CoreML provider) and Core ML
(CPU only, GPU, Neural Engine, all). Then one whole sentence as the app does it, with and without the fastest
engine, and how long encoders of the size of USR 2.0 Base+/Large/Huge take. Records the winner per model
(~/.hush/accel/<weights>/choice.json); the app loads and re-checks just that one at start-up.
Paste the output into the chat.
"""
import argparse, os, platform, sys, time

import numpy as np
import torch

from hush import accel


def _versions():
    out = [f'torch {torch.__version__}']
    for mod in ('onnxruntime', 'coremltools'):
        try:
            out.append(f'{mod} {__import__(mod).__version__}')
        except Exception as e:
            out.append(f'{mod} missing ({type(e).__name__})')
    return ', '.join(out)


def encoders(rec, build, fp32):
    encs = [m.encoder for m in rec.models()]
    if build:
        print(f'Building encoder graphs in {accel.HOME} (skips what exists) ...', flush=True)
        accel.build(encs, onnx=True, coreml=True, precision='fp16')
        if fp32:
            accel.build(encs, onnx=False, coreml=True, precision='fp32')
    for i, enc in enumerate(encs):
        print(f'\nModel {i + 1} encoder (weights {accel.fingerprint(enc)}), seconds per 2.6 s clip, each clip a new length:', flush=True)
        rows, best = accel.measure(enc)
        accel.save_choice(enc, best)
        accel.print_rows(rows)
        print(f'  -> fastest correct engine: {best.name if best else "plain PyTorch"}', flush=True)
        enc.to('cpu')  # the sentence test below starts from the app's default again


def sentences(rec, data, label):
    enc = dec = 0.0; texts = []
    rec(data[0], nbest=1)
    for c in data:
        t = time.time(); e = rec.encode(c); enc += time.time() - t
        t = time.time(); out = rec.decode(e); dec += time.time() - t
        texts.append(out[0]['text'] if out else '')
    n = len(data)
    print(f'  {label:<34} {(enc + dec) / n:5.2f}s per sentence  (seeing {enc / n:.2f}s, reading {dec / n:.2f}s)', flush=True)
    return texts


def usr_sizes(sizes):
    """Encoders of USR 2.0's sizes with random weights: time only (what a stronger model would cost here)."""
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from eval.usr2_model import build as build_usr
    except Exception as e:
        print(f'\nUSR 2.0 sizes skipped: {type(e).__name__}: {e}'); return
    print('\nBigger models (USR 2.0 sizes, random weights; "reading" = scoring 10 candidate sentences of 12 tokens):', flush=True)
    for size in sizes:
        try:
            torch.manual_seed(0)
            m = build_usr(size).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            enc = m.encoder
            n = sum(p.numel() for p in m.parameters() if p.requires_grad is False) / 1e6
            rows, best = accel.measure(enc, cheap=True)
            ys = torch.randint(1, 1000, (10, 13))
            mask = torch.tril(torch.ones(13, 13, dtype=torch.bool)).unsqueeze(0)
            mem = torch.randn(1, 65, enc.after_norm.normalized_shape[0]).expand(10, -1, -1)
            with torch.no_grad():
                m.decoder(ys, mask, mem, None)
                t = time.perf_counter(); m.decoder(ys, mask, mem, None); t_dec = time.perf_counter() - t
            print(f' {size} ({n:.0f}M parameters): reading {t_dec:.2f}s on the CPU; seeing:', flush=True)
            accel.print_rows(rows)
            del m, enc
        except Exception as e:
            print(f' {size}: skipped ({type(e).__name__}: {str(e)[:150]})', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--no-build', action='store_true'); ap.add_argument('--fp32', action='store_true', help='also build and time 32-bit Core ML')
    ap.add_argument('--no-usr', action='store_true'); ap.add_argument('--single-model', action='store_true')
    ap.add_argument('--usr-sizes', default='baseplus,large,huge')
    a = ap.parse_args()
    print(f'{platform.platform()}, {platform.machine()}, Python {sys.version.split()[0]}, {_versions()}')
    if 'missing' in _versions():
        print('For every engine: uv pip install onnx onnxruntime coremltools   (then run this again)')
    q8 = True
    try:
        from hush.tune import choose
        q8 = choose()
    except Exception as e:
        print('Speed check skipped:', e)
    print(f'{torch.get_num_threads()} threads; Mac GPU (MPS) {"available" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "not available"}')
    from hush.speed import clips
    data, what = clips(3)
    rec = accel.app_recognizer(a.single_model, quantize=q8)
    encoders(rec, not a.no_build, a.fp32)

    print(f'\nWhole sentences as the app runs them ({what}, {np.mean([len(c) for c in data]) / 25:.1f}s of video each, '
          f'{"two models" if rec.voting else "one model"}, beam 20, 8-bit {"on" if q8 else "off"}):', flush=True)
    plain = sentences(rec, data, 'plain PyTorch encoders')
    used = rec.enable_accel(verbose=False, warm=True)
    if used:
        names = [getattr(rec.accel.chosen.get(id(m.encoder)), 'name', 'PyTorch') for m in rec.models()]
        fast = sentences(rec, data, ' + '.join(names))
        same = sum(x == y for x, y in zip(plain, fast))
        print(f'  same first choice of words on {same} of {len(plain)} clips')
    else:
        print('  no engine beat plain PyTorch by 15% with matching output: the app keeps PyTorch')
    del rec
    if not a.no_usr:
        usr_sizes([s for s in a.usr_sizes.split(',') if s])
    print('\nPaste everything above into the chat.')


if __name__ == '__main__':
    main()
