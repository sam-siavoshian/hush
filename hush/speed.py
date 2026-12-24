"""How long does one sentence take on this computer? Times the recognizer the way the app builds it, and a
few other ways, on your own recorded clips (~/.hush/calib), and says which part is slow.

    python -m hush.speed
"""
import glob, os, platform, sys, time

import numpy as np
import torch

from hush.app import CALIB_DIR, HOME
from hush.bias import VOCAB_FILE, load_words
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer
from hush.webcam_base import shipped


def clips(n=2):
    found = []
    for f in sorted(glob.glob(os.path.join(CALIB_DIR, '*.npy')), key=os.path.getmtime, reverse=True):
        try:
            c = np.load(f)
        except Exception:
            continue
        if c.ndim == 3 and c.dtype == np.uint8 and len(c) >= 10:
            found.append(c)
        if len(found) == n:
            break
    if found:
        return found, f'your last {len(found)} recorded clips'
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (60, 96, 96), dtype=np.uint8) for _ in range(n)], 'made-up clips (none recorded yet)'


def run(name, data, **kw):
    t = time.time()
    accel = kw.pop('accel', False)
    try:
        rec = Recognizer(base_adapter=shipped(), **kw)
        if accel:  # the fastest encoder engine that reproduces PyTorch here (hush/accel.py), as the app picks it
            if not rec.enable_accel(warm=True):
                print(f'  {name:<34} no faster engine here (python -m hush.accel_bench shows why)'); return
            name = 'seeing with ' + ' + '.join(sorted({rec.accel.chosen[id(m.encoder)].name for m in rec.models()
                                                       if rec.accel.chosen.get(id(m.encoder)) is not None}))
    except Exception as e:
        print(f'  {name:<34} skipped: {e}'); return
    load = time.time() - t
    rec(data[0], nbest=1)  # warm-up, as the app does at start
    enc = dec = 0.0
    for c in data:
        t = time.time(); e = rec.encode(c); enc += time.time() - t
        t = time.time(); rec.decode(e); dec += time.time() - t
    n = len(data)
    print(f'  {name:<34} {(enc + dec) / n:5.2f}s per sentence  (seeing {enc / n:.2f}s, reading {dec / n:.2f}s)'
          f'   [loaded in {load:.0f}s]', flush=True)


def three_models(clip, q8, adapter, words):
    """--three-models as the app runs it, on takes of 3, 5 and 10 seconds made of your clip. Only if FLARE is on this computer already."""
    from hush import flare_get, three
    from hush.flare_vote import free_memory, open_voter
    path = f'{flare_get.HOME}/large/flare.pt'; free = free_memory()
    if not os.path.exists(path) or not os.path.exists(SECOND_MODEL):
        print('  all three models (--three-models)  not timed: FLARE or the second model is not on this computer'); return
    if free is not None and free < three.READING:
        print(f'  all three models (--three-models)  not timed: it needs {three.READING} GB of free memory, there is {free:.1f} GB'); return
    voter = open_voter(path, q8)
    if voter is None: return
    rec = Recognizer(beam=20, device='cpu', second_model=SECOND_MODEL, quantize=q8, flare=voter, vocabulary=words, base_adapter=shipped()); rec.depth, rec.small_conformers = 8.0, True
    if three.parts(adapter) == set(three.PARTS): rec.load_adapter(adapter)
    rec(clip[:50], nbest=1); took = []
    for s in (3, 5, 10):
        c = np.tile(clip, (-(-s * 25 // len(clip)), 1, 1))[:s * 25]; t = []
        for _ in range(2): a = time.time(); rec(c, nbest=10); t.append(time.time() - a)
        took.append(f'{s} s of video {min(t):.2f}s')
    print('  all three models (--three-models)  ' + ', '.join(took) + '  (in the app part of this runs while you speak)'
          + ('' if rec.flare is not None and rec.flare.active and rec.voting else '  [but not all three voted]'), flush=True)


def main():
    data, what = clips()
    print(f'{platform.platform()}, Python {sys.version.split()[0]}, torch {torch.__version__}, '
          f'{torch.get_num_threads()} threads, 8-bit engine {torch.backends.quantized.engine}')
    from hush.tune import choose
    q8 = choose()
    print(f'Timing on {what}, {np.mean([len(c) for c in data]) / 25:.1f}s of video each:', flush=True)
    adapter = os.path.join(HOME, 'adapter.pt')
    base = dict(beam=20, adapter_path=adapter if os.path.exists(adapter) else None, vocabulary=load_words(VOCAB_FILE))
    two = SECOND_MODEL if os.path.exists(SECOND_MODEL) else None
    run(f'the app (CPU, both models, 8-bit {"on" if q8 else "off"})', data, device='cpu', second_model=two,
        quantize=q8, **base)
    run('faster encoder engine', data, device='cpu', second_model=two, quantize=q8, accel=True, **base)
    if torch.backends.mps.is_available():
        run('seeing on the Mac GPU (old way)', data, device='mps', second_model=two, quantize=True, **base)
    run(f'8-bit {"off" if q8 else "on"}', data, device='cpu', second_model=two, quantize=not q8, **base)
    if two:
        run('one model (--single-model)', data, device='cpu', second_model=None, quantize=q8, **base)
    three_models(data[0], q8, adapter, base['vocabulary'])
    print('Paste these lines into the chat if a sentence still takes more than a few seconds in the app.')


if __name__ == '__main__':
    main()
