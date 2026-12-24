"""How many reading errors are pure voicing confusions (P/B, T/D, K/G, F/V, S/Z, TH/DH, CH/JH, SH/ZH)? Counts only; texts stay on this machine.
A wrong stretch counts if true and read words have the same sounds once voicing is ignored, and not the same sounds with it.
  python eval/r7_signal_worth.py FILE.json ...        # {id: {ref, hyp}} or the clock study's folder"""
import collections, glob, itertools, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r7_signal_clock import DICT
import re
LIPS = {s: g[0] for g in (('P', 'B', 'M'), ('F', 'V'), ('T', 'D', 'N'), ('K', 'G', 'NG'), ('S', 'Z'), ('CH', 'JH', 'SH', 'ZH'), ('TH', 'DH')) for s in g}      # sounds that share the visible place
V = dict(B='P', D='T', G='K', V='F', Z='S', DH='TH', JH='CH', ZH='SH'); L = {}
for l in open(DICT):
    w = l.split('#')[0].split()
    if w: L.setdefault(re.sub(r'\(\d+\)$', '', w[0]).upper(), []).append(tuple(re.sub(r'\d', '', p) for p in w[1:]))


def stretches(a, b):
    """Wrong stretches of the cheapest alignment: [(true words, read words)]"""
    n, m = len(a), len(b); D = [[i + j if not i * j else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1): D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i, j, out, x, y = n, m, [], [], []
    while i or j:
        if i and j and a[i - 1] == b[j - 1] and D[i][j] == D[i - 1][j - 1]:
            if x or y: out.append((x[::-1], y[::-1])); x, y = [], []
            i, j = i - 1, j - 1
        elif i and j and D[i][j] == D[i - 1][j - 1] + 1: x.append(a[i - 1]); y.append(b[j - 1]); i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1: x.append(a[i - 1]); i -= 1
        else: y.append(b[j - 1]); j -= 1
    if x or y: out.append((x[::-1], y[::-1]))
    return out, D[n][m]


def sounds(ws):
    if not ws or any(w not in L for w in ws) or len(ws) > 4: return set()
    return {sum(c, ()) for c in itertools.islice(itertools.product(*(L[w] for w in ws)), 200)}


def kind(x, y):
    best = None
    for p in sounds(x):
        for q in sounds(y):
            if p == q: return 'same sounds'
            if len(p) == len(q) and all(V.get(s, s) == V.get(t, t) for s, t in zip(p, q)):
                d = {V.get(s, s) for s, t in zip(p, q) if s != t}; best = 'P/B or T/D' if d <= {'P', 'T'} else best or 'other voicing'
    return best or 'else'


def same_lips(x, y): return any(p != q and len(p) == len(q) and all(LIPS.get(s, s) == LIPS.get(t, t) for s, t in zip(p, q)) for p in sounds(x) for q in sounds(y))


def main(paths):
    for name, pairs in paths:
        W = collections.Counter(); E = dict.fromkeys(('P/B or T/D', 'other voicing', 'same sounds', 'else'), 0); words = total = 0; single = lips = 0
        for r, h in pairs:
            r, h = r.upper().split(), h.upper().split(); s, d = stretches(r, h); words += len(r); total += d
            for x, y in s:
                k = kind(x, y); lips += same_lips(x, y) * max(len(x), len(y)); E[k] += max(len(x), len(y)); single += len(x) == len(y) == 1
                if k == 'else':                                  # inside a longer wrong stretch: any true word that has a read word next to it (one place off at most) differing only in voicing
                    for i, w in enumerate(x): W[min((kind([w], [v]) for j, v in enumerate(y) if abs(i - j) <= 1), key=('P/B or T/D', 'other voicing', 'same sounds', 'else').index, default='else')] += 1
        n = sum(E.values()); print(f'{name}: {len(pairs)} clips, {words} words, {100 * total / words:.1f}% wrong ({total}); ' + '; '.join(f'{k} {v} ({100 * v / n:.1f}% of errors, {100 * v / words:.2f} points)' for k, v in E.items() if k != 'else') + f'; any look-alike, voicing or nose (P/B/M, T/D/N, K/G/NG, S/Z ...) {lips}; inside longer wrong stretches, counted generously: P/B or T/D {W["P/B or T/D"]}, other voicing {W["other voicing"]}')


if __name__ == '__main__':
    out = []
    for p in sys.argv[1:]:
        if os.path.isdir(p):
            R = [json.load(open(f)) for f in glob.glob(p + '/*.json')]; out.append((os.path.basename(p), [(r['text'], r['hyps'][0]['text']) for r in R if r['hyps']]))
        else:
            d = json.load(open(p)); d = list(d.values()) if isinstance(d, dict) else d; print(p, type(d[0]), list(d[0])[:8] if isinstance(d[0], dict) else len(d[0])) if '-v' in sys.argv else 0
            out.append((os.path.basename(p), [(r['ref'], r['hyp']) if isinstance(r, dict) else (r[1], r[2]) for r in d]))
    main(out)
