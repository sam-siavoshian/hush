"""Lost or misled? Both Hush models read on after true words (docs/research/r7_long.md, part 3).
  python eval/r7_long_force.py run [--procs 4]     # -> LONG/force_*.json (texts inside)
  python eval/r7_long_force.py table"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r7_long_measure import FILES, LONG, fork
from eval.r7_signal_worth import stretches


def places(a, b):
    """Like stretches(), with positions: [(start, end) in a, (start, end) in b] of every wrong stretch"""
    n, m = len(a), len(b); D = np.zeros((n + 1, m + 1), int); D[:, 0] = np.arange(n + 1); D[0] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1): D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, out, e = n, m, [], None
    while i or j:
        if i and j and a[i - 1] == b[j - 1] and D[i, j] == D[i - 1, j - 1]:
            if e: out.append(((i, e[0]), (j, e[1]))); e = None
            i, j = i - 1, j - 1; continue
        e = e or (i, j)
        if i and j and D[i, j] == D[i - 1, j - 1] + 1: i, j = i - 1, j - 1
        elif i and D[i, j] == D[i - 1, j] + 1: i -= 1
        else: j -= 1
    if e: out.append(((0, e[0]), (0, e[1])))
    return out[::-1]


def right(ref, hyp):
    """which true words come out right"""
    ok = np.ones(len(ref), bool)
    for (s, e), _ in places(ref, hyp): ok[s:e] = False
    return ok


def run(procs):
    import torch
    from eval.openbench import DATA
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    d = json.load(open(FILES + '/hush.json')); torch.set_num_threads(1); rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True)
    todo = [i for i in sorted(d) if right(d[i]['ref'].split(), d[i]['hyp'].split()).mean() < 1 and not os.path.exists(f'{LONG}/force_{i}.json')]; print(len(todo), 'clips with errors to do', flush=True)
    def work(j):
        t0 = time.time()
        for n, i in enumerate(todo[j::procs], 1):
            with torch.no_grad():
                enc = rec.encode(np.load(f'{DATA}/clips/{i}.npy')); r = d[i]['ref'].split()
                def on(w):
                    h = rec.read_on(enc, w, nbest=10)[0] if w else rec.decode(enc, 10); return h[0]['text'].split() if h else None
                free = on([]) or []; out = dict(free=free, after={}, wrong={}); P = places(r, free)
                need = set(range(1, len(r)))                                    # every prefix of true words: gives (b), (c) and (d)
                for k in sorted(need): out['after'][k] = on(r[:k])
                for (s, e), (x, y) in P:                                        # the reader's own first wrong word in the place of the true one
                    if e > s and y > x and s + 1 < len(r): out['wrong'][s] = on(r[:s] + [free[x]])
            json.dump(out, open(f'{LONG}/force_{i}.json', 'w'))
            if j == 0 and n % 5 == 0: print(n, 'of', len(todo[j::procs]), f'{(time.time() - t0) / n:.0f} s each', flush=True)
    print('failed:', fork(procs, work))


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(int(sys.argv[sys.argv.index('--procs') + 1]) if '--procs' in sys.argv else 4)


def foreign(procs):
    """(d) again with another person's video of about the same length: what language alone supplies. -> LONG/foreign_*.json {k: next word right?}"""
    import torch
    from eval.openbench import DATA, meta
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    who = {c['id']: c['speaker'] for c in meta('dev')}; d = json.load(open(FILES + '/hush.json')); N = {i: len(np.load(f'{DATA}/clips/{i}.npy', mmap_mode='r')) for i in d}; torch.set_num_threads(1); rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True); J = []
    for i in sorted(d):
        f = f'{LONG}/force_{i}.json'
        if not os.path.exists(f): continue
        r = d[i]['ref'].split(); free = json.load(open(f))['free']; K = [k for (s, e), (x, y) in places(r, free) if max(e - s, y - x) >= 5 for k in range(max(1, s), e)]; ok = [k for k in np.flatnonzero(right(r, free)) if k][::8]
        if K or ok: J.append((i, K, [int(k) for k in ok]))
    def work(j):
        for i, K, ok in J[j::procs]:
            o = min((x for x in d if who[x] != who[i]), key=lambda x: (abs(N[x] - N[i]), x)); r = d[i]['ref'].split()
            with torch.no_grad(): enc = rec.encode(np.load(f'{DATA}/clips/{o}.npy')); g = lambda k: (lambda h: float(bool(h) and len(w := h[0]['text'].split()) > k and w[k] == r[k]))(rec.read_on(enc, r[:k], nbest=10)[0]); out = dict(long={k: g(k) for k in K}, ok={k: g(k) for k in ok})
            json.dump(out, open(f'{LONG}/foreign_{i}.json', 'w'))
    print('failed:', fork(procs, work))


def nxt_(f, r, k): h = f['after'].get(str(k)) or []; return float(len(h) > k and h[k] == r[k])


def table():
    from eval.openbench import meta
    who = {c['id']: c['speaker'] for c in meta('dev')}; d = json.load(open(FILES + '/hush.json')); rows = []; single = []; good = []; early = []; g = np.random.default_rng(0); same = n_ = 0
    F = {i: json.load(open(f'{LONG}/force_{i}.json')) for i in d if os.path.exists(f'{LONG}/force_{i}.json')}
    def later(ref, hyp, k, a, b):                         # after k settled words: which of ref[a:b] come out right
        ok = right(ref[k:], (hyp or [])[k:]); return ok[a - k:b - k]
    for i, f in F.items():
        r = d[i]['ref'].split(); free = f['free']; A = {int(k): v for k, v in f['after'].items()}; same += free == d[i]['hyp'].split(); n_ += 1; A[0] = free; ok = right(r, free); w = who[i]
        nxt = lambda k: float(len(A.get(k) or []) > k and A[k][k] == r[k])          # the word after k true words, first word of the best reading on
        for (s, e), (x, y) in places(r, free):
            L = max(e - s, y - x)
            if e == s: continue
            if L >= 5:
                q = dict(who=w, n=e - s, a=0, b=later(r, A[s], s, s, e).sum(), d=sum(nxt(k) for k in range(s, e)), d1=nxt(s), n2=e - s - 1)
                if e - s > 1 and s + 1 in A: q['b2'], q['c'] = later(r, A[s], s, s + 1, e).sum(), later(r, A[s + 1], s + 1, s + 1, e).sum()
                rows.append(q)
            elif L == 1: single.append((w, nxt(s)))
            v = f['wrong'].get(str(s))
            if v is not None and s + 1 in A and s + 1 < len(r):        # own wrong word against the true one: later words that go wrong because of it, in the stretch and after it
                t = np.sum(~later(r, A[s + 1], s + 1, s + 1, len(r))); u = np.sum(~right(r[s + 1:], v[s + 1:])); early.append((w, L >= 5, L == 1, u - t, len(r) - s - 1))
        good += [(w, nxt(k)) for k in np.flatnonzero(ok) if k]
    P = sorted(set(who.values())); ix = {p: k for k, p in enumerate(P)}; C = np.stack([np.bincount(q, minlength=len(P)) for q in g.integers(0, len(P), (4000, len(P)))])
    def ratio(w, x, n): m = C[:, [ix[p] for p in w]]; x, n = np.array(x, float), np.array(n, float); b = (m * x).sum(1) / np.maximum(1e-9, (m * n).sum(1)); return x.sum() / n.sum(), *np.quantile(b, [.025, .975])
    W = [q['who'] for q in rows]; N = [q['n'] for q in rows]; print(f'{n_} clips with errors; free reading equal to the stored one in {same}. {len(rows)} long stretches with true words, {sum(N)} words, {len(set(W))} people. Share of the true words that come out right:')
    f = lambda t: '%5.1f%% (%.1f to %.1f)' % tuple(100 * v for v in t)
    print('  (a) free                                               0.0% by definition'); print('  (b) true words up to the stretch                     ', f(ratio(W, [q['b'] for q in rows], N)))
    R2 = [q for q in rows if 'c' in q]; W2 = [q['who'] for q in R2]; N2 = [q['n2'] for q in R2]
    print('      the same, without the first word                 ', f(ratio(W2, [q['b2'] for q in R2], N2))); print('  (c) and the first wrong word put right, the others   ', f(ratio(W2, [q['c'] for q in R2], N2))); print('      (c) minus (b), the same words                    ', f(ratio(W2, [q['c'] - q['b2'] for q in R2], N2)))
    print('  (d) every word with all true words before it         ', f(ratio(W, [q['d'] for q in rows], N))); print('      the same at single wrong words                   ', f(ratio([w for w, _ in single], [v for _, v in single], np.ones(len(single)))), len(single), 'words'); print('      at words read right                              ', f(ratio([w for w, _ in good], [v for _, v in good], np.ones(len(good)))), len(good), 'words')
    Z = {i: json.load(open(f'{LONG}/foreign_{i}.json')) for i in F if os.path.exists(f'{LONG}/foreign_{i}.json')}
    if Z:
        for t, k in (('in long stretches', 'long'), ('at words read right (every eighth)', 'ok')):
            q = [(who[i], v, nxt_(F[i], d[i]['ref'].split(), int(p))) for i, z in Z.items() for p, v in z[k].items()]; print('      (d) with a foreign video, %-28s%s; own video, the same words %s; %d words' % (t, f(ratio([a for a, _, _ in q], [b for _, b, _ in q], np.ones(len(q)))), f(ratio([a for a, _, _ in q], [c for _, _, c in q], np.ones(len(q)))), len(q)))
    print('(e) further wrong words made by the first wrong word, against the true one in its place:')
    for t, k in (('single wrong words', 2), ('start of a long stretch', 1)):
        q = [v for v in early if v[k]]; r = ratio([v[0] for v in q], [v[3] for v in q], np.ones(len(q))); print('  %-26s%+.2f (%+.2f to %+.2f) words, %d places, %.1f words after them on average' % (t, *r, len(q), np.mean([v[4] for v in q])))
    h = [min(1, (q['d']) / q['n']) for q in rows]; print('  long stretches by (d): none right', sum(v == 0 for v in h), ', up to half', sum(0 < v <= .5 for v in h), ', more', sum(v > .5 for v in h))


if __name__ == '__main__' and sys.argv[1] in ('table', 'foreign'): table() if sys.argv[1] == 'table' else foreign(4)
