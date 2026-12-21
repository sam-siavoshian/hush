"""What an extra frame costs in reading time: the app's recognizer (two models, beam 20, 8-bit) on the same takes
cut with 8, 16 and 24 frames of rest on each side of the sentence (the sentence itself never changes, so the
beam search has the same words to find and the difference is the video encoders' work on the extra frames).
Rounds are interleaved so that load from other jobs on the shared machine hits every length alike.

  python eval/bound_time.py [clips=12] [rounds=3]
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import bound_lib as L

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12; rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    rec = L.make_rec(threads=1)
    clips = []
    for k, ref in L.balanced(L.cremad_clips()):
        s = L.unit(k, ref); se = s.sents[0]
        if min(s.rest_before, s.rest_after) >= 24 * L.FRAME + 0.02:
            clips.append({m: s.cut(se['on'] - m * L.FRAME, se['off'] + m * L.FRAME) for m in (8, 16, 24)})
        if len(clips) == n:
            break
    rec(clips[0][8], nbest=1)
    enc = {m: [] for m in (8, 16, 24)}; dec = {m: [] for m in (8, 16, 24)}; T = {m: [] for m in (8, 16, 24)}
    for r in range(rounds):
        for c in clips:
            for m in (8, 16, 24):
                t0 = time.perf_counter(); e = rec.encode(c[m]); t1 = time.perf_counter(); rec.decode(e, nbest=10); t2 = time.perf_counter()
                enc[m].append(t1 - t0); dec[m].append(t2 - t1); T[m].append(len(c[m]))
    L.log(f'\n== reading time against clip length ({len(clips)} CREMA-D takes x {rounds} rounds, 1 thread on the shared test machine; medians)')
    for m in (8, 16, 24):
        L.log(f'   {m:2d} frames of rest each side: {np.mean(T[m]):5.1f} frames  encoders {np.median(enc[m]):.2f} s  beam search {np.median(dec[m]):.2f} s  total {np.median(np.array(enc[m]) + np.array(dec[m])):.2f} s')
    tot = {m: np.array(enc[m]) + np.array(dec[m]) for m in enc}
    per = float(np.median((tot[24] - tot[8]) / (np.array(T[24]) - np.array(T[8]))))
    base = float(np.median(tot[8]))
    L.log(f'   one extra frame: {1000 * per:.0f} ms = {100 * per / base:.2f}% of the reading time of the shortest cut')
