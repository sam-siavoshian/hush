"""Fair timing of the search alone: old and new take turns on the same clips, all cores, nothing else running.

    python eval/r6_speed_time.py [--q8] [--rounds 2] [--no-old]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_speed_data import encoded, load
from hush import beam
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--q8', action='store_true'); ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--no-old', action='store_true'); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--beam', type=int, default=20)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    names = [n for n, k, *_ in load('crema')[5::40]] + [n for n, k, *_ in load('lombard')[3::25]] + [n for n, k, *_ in load('long')[1:4:2]]
    enc = {n: encoded(n) for n in names}
    rec = Recognizer(beam=a.beam, second_model=SECOND_MODEL, quantize=a.q8)
    ways = {} if a.no_old else {'espnet search': (False, False)}
    ways.update({'new, one network at a time': (True, False), 'new, networks side by side': (True, True), 'new, measured as it goes': (True, None)})
    T = {w: {n: [] for n in names} for w in ways}
    for w, (rec.fast_search, beam.PARALLEL) in ways.items(): rec.decode(enc[names[0]])
    for _ in range(a.rounds):
        for n in names:
            for w, (rec.fast_search, beam.PARALLEL) in ways.items():
                t = time.perf_counter(); rec.decode(enc[n]); T[w][n].append(time.perf_counter() - t)
    base = None
    for w in ways:
        best = np.array([min(T[w][n]) for n in names]); base = best if base is None else base
        print(f"{'8-bit' if a.q8 else '32-bit'}  {w:28s} {best.mean():.3f} s a sentence (short {best[:-2].mean():.3f}, long {best[-2:].mean():.3f})  {np.mean(base) / best.mean():.1f}x", flush=True)
    print('measured as it goes: seconds per (hypothesis + 10), side by side / one at a time', {k: round(v * 1000, 3) for k, v in rec._fast[2].pace.cost.items()}, rec._fast[2].pace.count)
