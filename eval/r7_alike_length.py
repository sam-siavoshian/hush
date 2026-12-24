"""Does the lip reader tell look-alike letters apart by their length? Two checks proposed by the sceptic (r6/scout) before they were run; no new reading. Needs flare.jsonl of r7_alike.py.
(a) WITHIN one letter and person: of two recordings of the same letter, does the longer one look more like P (T)?   (b) only pairs of B and P (D and T) of nearly equal length."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r7_alike import donors, line, load
T, _ = donors(); D = {i: d for i, d in load('flare').items() if i in T}
S = {}
for i, d in D.items():
    a, b = 'bp' if d[2] in 'bp' else 'dt'; g = lambda q: q['flare'][b] - q['flare'][a]; S[i] = g(d[3]) - np.mean([g(q) for q in d[4]])
L = {'letter': lambda i: T[i][3] - T[i][1], 'first sound': lambda i: T[i][2] - T[i][1], 'vowel': lambda i: T[i][3] - T[i][2]}
P = {}      # person -> [(voice, letter, score, lengths)]
for i, d in D.items(): P.setdefault(d[0], []).append((d[1], d[2], S[i], {k: f(i) for k, f in L.items()}))


def share(pick, value):
    out, n = {}, 0
    for s, q in P.items():
        r = [value(a, b) for a in q for b in q if a is not b and pick(a, b)]; n += len(r)
        if r: out[s] = float(np.mean(r))
    return f'{line(out, .95)}  {n} pairs, {len(out)} people'


for k in L:
    for voice, note in ((True, 'same voice'), (False, 'any voice')):
        print(f'(a) same letter, {note:10s}: the one with the longer {k:12s} looks more like P/T:', share(lambda a, b: a[1] == b[1] and (a[0] == b[0] or not voice) and a[3][k] > b[3][k] + 1e-6, lambda a, b: (a[2] > b[2]) + .5 * (a[2] == b[2])))
right = lambda a, b: (a[2] > b[2]) + .5 * (a[2] == b[2])
for k in ('letter', 'first sound'):
    for lo, hi in ((0, .021), (0, .041), (.041, .081), (.081, 9)):
        for longer in (False, True):
            print(f'(b) {k:12s} difference {1000*lo:3.0f} to {1000*min(hi,1):4.0f} ms, {"only pairs where B/D is longer" if longer else "either way":30s}:', share(lambda a, b: a[1] + b[1] in ('pb', 'td') and lo <= abs(a[3][k] - b[3][k]) < hi and (not longer or a[3][k] < b[3][k] - 1e-6), right))
