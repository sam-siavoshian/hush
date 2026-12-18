"""Pick the fastest CPU settings for this computer, measured in under a second at start-up.

Beam search is thousands of small matrix products (a few hypotheses x 768 numbers each). What is fastest for
that differs by machine: on this project's 4-core x86 test machine 8-bit weights are ~1.7x faster, but on
Apple Silicon plain 32-bit math goes through Apple's matrix units and 8-bit may be slower; and spreading tiny
products over efficiency cores can cost more than it saves. So measure instead of guessing.
"""
import os, subprocess, sys, time

import torch

_CHOICE = None
THREADS = None  # the measured best, for threads that decode (OpenMP keeps the count per thread)


def _perf_cores():
    if sys.platform == 'darwin':
        try:
            n = int(subprocess.run(['sysctl', '-n', 'hw.perflevel0.physicalcpu'], capture_output=True,
                                   text=True, timeout=2).stdout.strip())
            if n > 0:
                return n
        except Exception:
            pass
    return torch.get_num_threads()


def _layers():
    torch.manual_seed(0)
    # the shapes one decoder step multiplies: 20 hypotheses, model width 768, feed-forward 3072, 5049 tokens
    return torch.nn.Sequential(torch.nn.Linear(768, 3072), torch.nn.ReLU(), torch.nn.Linear(3072, 768),
                               torch.nn.Linear(768, 5049)).eval()


@torch.no_grad()
def _time(m, x, reps=25):
    for _ in range(3): m(x)
    t = time.perf_counter()
    for _ in range(reps): m(x)
    return (time.perf_counter() - t) / reps


def choose(verbose=True):
    """Set the thread count; return whether 8-bit layers are worth it. Measured once per process."""
    global _CHOICE, THREADS
    if _CHOICE is not None:
        return _CHOICE
    x = torch.randn(20, 768)
    m = _layers()
    default = torch.get_num_threads()
    options = sorted({default, _perf_cores()})
    times = {}
    for n in options:
        torch.set_num_threads(n); times[n] = _time(m, x)
    threads = min(times, key=times.get)
    torch.set_num_threads(threads); THREADS = threads
    fp32 = times[threads]
    q8 = None
    from hush.recognizer import _q8_works
    if _q8_works():
        import copy, warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mq = torch.ao.quantization.quantize_dynamic(copy.deepcopy(m), {torch.nn.Linear}, dtype=torch.qint8)
        q8 = _time(mq, x)
    use_q8 = q8 is not None and q8 < fp32 * 0.9
    if verbose:
        print(f'Speed check: {threads} threads, 8-bit {"on" if use_q8 else "off"} '
              f'(one step: {fp32 * 1000:.1f} ms full precision' + (f', {q8 * 1000:.1f} ms 8-bit)' if q8 else ')'),
              flush=True)
    _CHOICE = use_q8
    return use_q8


def apply_threads():
    """Call at the start of a thread that runs the model."""
    if THREADS:
        torch.set_num_threads(THREADS)
