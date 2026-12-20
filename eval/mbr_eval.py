"""Minimum-Bayes-risk decoding and system combination over n-best lists (LRS3 test, lists from eval/mbr_nbest.py).

Everything is tuned on split A (clips 0-199) and reported on split B (clips 300-499): for each method family the
setting with the lowest word error on A is applied to B once. Changes are against the app's answer (top of the
fused beam-20 list), with a 95% paired bootstrap interval over sentences and better/worse sentence counts.

    python eval/mbr_eval.py            # prints and appends to eval/mbr_results.log
"""
import sys, os, json, itertools, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.mbr_lib import load_split, W, word_distances, posteriors, mbr_pick

M1 = dict(decoder=0.9, ctc=0.1, lm=0.3); M2 = dict(decoder2=0.9, ctc2=0.1, lm=0.3)


def dot(sc, w): return sum(w[k] * sc[k] for k in w)


class Clip:
    def __init__(self, r):
        self.ref = r['ref'].split(); self.h = r['hyps']
        for h in self.h: h['w'] = h['text'].split()
        self._d = {}

    def lst(self, name, n=None):
        """Indices of one search's list, best first."""
        ix = sorted((i for i, h in enumerate(self.h) if name in h['rank']), key=lambda i: self.h[i]['rank'][name])
        return ix[:n] if n else ix

    def union(self, names, k):
        seen, out = set(), []
        for nm in names:
            for i in self.lst(nm, k):
                if i not in seen and 'sc' in self.h[i]: seen.add(i); out.append(i)
        return out

    def dist(self, ix, chars=False):
        key = (tuple(ix), chars)
        if key not in self._d: self._d[key] = word_distances([list(self.h[i]['text']) if chars else self.h[i]['w'] for i in ix])
        return self._d[key]

    def err(self, i):
        return int(word_distances([self.h[i]['w'] if i is not None else [], self.ref])[0, 1])


def errs_of_words(c, words): return int(word_distances([words, c.ref])[0, 1])


# ---------- methods: each returns the chosen word list for a clip ----------
def top(c, name='fused'):
    ix = c.lst(name, 1); return c.h[ix[0]]['w'] if ix else []


def mbr_list(c, name, n, T, post='beam', bonus=0.0, chars=False):
    """MBR over the top n of one search's own list, posteriors from that search's scores."""
    ix = c.lst(name, n)
    if not ix: return []
    s = np.array([c.h[i]['beam'][name] for i in ix])
    if bonus: s = s + bonus * np.array([len(c.h[i]['w']) for i in ix])
    if post == 'mix':  # average of the two models' posteriors (score parts recorded by the fused search)
        pr = 0.5 * posteriors([dot(c.h[i]['beam_parts'], M1) for i in ix], T) + 0.5 * posteriors([dot(c.h[i]['beam_parts'], M2) for i in ix], T)
    else:
        pr = posteriors(s, T)
    return c.h[ix[mbr_pick(c.dist(ix, chars), pr, s)]]['w']


def rerank_union(c, names, k, bonus=0.0):
    ix = c.union(names, k)
    if not ix: return top(c)
    return c.h[max(ix, key=lambda i: dot(c.h[i]['sc'], W) + bonus * len(c.h[i]['w']))]['w']


def mbr_union(c, names, k, T, post='fused'):
    ix = c.union(names, k)
    if not ix: return top(c)
    s = np.array([dot(c.h[i]['sc'], W) for i in ix])
    if post == 'fused': pr = posteriors(s, T)
    else: pr = 0.5 * posteriors([dot(c.h[i]['sc'], M1) for i in ix], T) + 0.5 * posteriors([dot(c.h[i]['sc'], M2) for i in ix], T)
    return c.h[ix[mbr_pick(c.dist(ix), pr, s)]]['w']


def align_to_network(slots, words):
    """ROVER-style alignment of a word list to a confusion network (list of dicts word -> mass, '' = no word).
    Returns for each alignment step (slot index or None for a new slot, word or '')."""
    n, m = len(slots), len(words)
    D = np.zeros((n + 1, m + 1)); bt = {}
    for i in range(1, n + 1): D[i, 0] = D[i - 1, 0] + (0 if '' in slots[i - 1] else 1); bt[i, 0] = 'd'
    for j in range(1, m + 1): D[0, j] = j; bt[0, j] = 'i'
    for i in range(1, n + 1):
        sl = slots[i - 1]; skip = 0 if '' in sl else 1
        for j in range(1, m + 1):
            a = D[i - 1, j - 1] + (0 if words[j - 1] in sl else 1); b = D[i - 1, j] + skip; e = D[i, j - 1] + 1
            if a <= b and a <= e: D[i, j] = a; bt[i, j] = 'm'
            elif b <= e: D[i, j] = b; bt[i, j] = 'd'
            else: D[i, j] = e; bt[i, j] = 'i'
    i, j, steps = n, m, []
    while i or j:
        o = bt[i, j]
        if o == 'm': steps.append((i - 1, words[j - 1])); i -= 1; j -= 1
        elif o == 'd': steps.append((i - 1, '')); i -= 1
        else: steps.append((None, words[j - 1], i)); j -= 1
    return steps[::-1]


def confusion_network(hyps, weights, null_scale=1.0):
    """Word voting: hypotheses (word lists), most probable first, are aligned one by one into a confusion network;
    each slot's word with the most posterior mass wins ('' = no word; its mass is scaled by null_scale)."""
    order = sorted(range(len(hyps)), key=lambda i: -weights[i])
    slots = [{w: weights[order[0]]} for w in hyps[order[0]]]; total = weights[order[0]]
    for i in order[1:]:
        wt = weights[i]
        steps = align_to_network(slots, hyps[i])
        out = []
        for st in steps:
            if st[0] is None:
                out.append({'': total, st[1]: wt})          # new slot: everything so far had no word here
            else:
                sl = slots[st[0]]; sl[st[1]] = sl.get(st[1], 0.0) + wt; out.append(sl)
        slots = out; total += wt
    res = []
    for sl in slots:
        w = max(sl, key=lambda k: sl[k] * (null_scale if k == '' else 1.0))
        if w: res.append(w)
    return res


def rover(c, names, k, T, null_scale=1.0, post='own'):
    """Word voting over lists. post='own': each list's hypotheses weighted by that search's own posterior, lists
    averaged (no extra scoring needed). post='fused': union weighted by the fused score (needs sc)."""
    if post == 'own':
        wt = {}
        for nm in names:
            ix = c.lst(nm, k)
            if not ix: continue
            for i, p in zip(ix, posteriors([c.h[i]['beam'][nm] for i in ix], T)): wt[i] = wt.get(i, 0.0) + p / len(names)
        ix = list(wt); w = [wt[i] for i in ix]
    else:
        ix = c.union(names, k)
        w = list(posteriors([dot(c.h[i]['sc'], W) for i in ix], T)) if ix else []
    if not ix: return top(c)
    return confusion_network([c.h[i]['w'] for i in ix], w, null_scale)


# ---------- evaluation ----------
def run(clips, fn):
    return [fn(c) for c in clips]


def wer(clips, outs):
    e = np.array([errs_of_words(c, o) for c, o in zip(clips, outs)]); return e


def boot(e, e0, nw, n=10000, seed=0):
    rng = np.random.default_rng(seed); ix = rng.integers(0, len(e), (n, len(e)))
    d = (e[ix].sum(1) - e0[ix].sum(1)) / nw[ix].sum(1) * 100
    return np.percentile(d, [2.5, 97.5])


def edit_ops(clips, outs):
    import jiwer
    m = jiwer.process_words([' '.join(c.ref) for c in clips], [' '.join(o) or '<e>' for o in outs])
    return m.substitutions, m.deletions, m.insertions


class Report:
    def __init__(self, A, B, log):
        self.A, self.B, self.log = A, B, log
        self.nwA = np.array([len(c.ref) for c in A]); self.nwB = np.array([len(c.ref) for c in B])
        self.eA0 = wer(A, run(A, top)); self.eB0 = wer(B, run(B, top))

    def p(self, s=''):
        print(s, flush=True); self.log.write(s + '\n'); self.log.flush()

    def line(self, name, fn, sel=''):
        eA = wer(self.A, run(self.A, fn)); oB = run(self.B, fn); eB = wer(self.B, oB)
        lo, hi = boot(eB, self.eB0, self.nwB); loA, hiA = boot(eA, self.eA0, self.nwA)
        wB = eB.sum() / self.nwB.sum() * 100; wA = eA.sum() / self.nwA.sum() * 100
        s, d, i = edit_ops(self.B, oB)
        self.p(f'{name:<58} A {wA:5.2f} ({(eA.sum() - self.eA0.sum()) / self.nwA.sum() * 100:+.2f}, {int((eA < self.eA0).sum())}/{int((eA > self.eA0).sum())})'
               f'   B {wB:5.2f} ({wB - self.eB0.sum() / self.nwB.sum() * 100:+.2f})  CI95 [{lo:+.2f},{hi:+.2f}]'
               f'  better/worse {int((eB < self.eB0).sum())}/{int((eB > self.eB0).sum())}  sub/del/ins {s}/{d}/{i}  {sel}')
        return eA, eB

    def family(self, name, make, grid):
        """Pick the grid point with the lowest error on A (first one on ties: grids list the plainest first)."""
        keys = list(grid); best = None; table = []
        for vals in itertools.product(*[grid[k] for k in keys]):
            kw = dict(zip(keys, vals)); e = wer(self.A, run(self.A, make(**kw))).sum()
            table.append((kw, e))
            if best is None or e < best[1]: best = (kw, e)
        self.line(name, make(**best[0]), sel=f'<- tuned on A: {best[0]} ({len(table)} settings)')
        return best[0], table


def oracle(clips, ixf):
    return sum(min(c.err(i) for i in ixf(c)) if ixf(c) else len(c.ref) for c in clips)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--log', default='eval/mbr_results.log'); a = ap.parse_args()
    A = [Clip(r) for r in load_split('A')]; B = [Clip(r) for r in load_split('B')]
    R = Report(A, B, open(a.log, 'a')); p = R.p
    p('################ MBR / system combination over n-best lists (eval/mbr_eval.py) ################')
    p(f'split A = clips 0-199 ({len(A)} sentences, {R.nwA.sum()} words): tuning only.  split B = clips 300-499 ({len(B)} sentences, {R.nwB.sum()} words): reported.')
    p('lists: every ended hypothesis of a beam-20 search (8-bit decoders, as the app), one per text. fused = both models voting (the app);')
    p('m1 / m2 = each model alone. Columns: word error % (change vs the app; on A also better/worse sentences), 95% paired bootstrap')
    p('interval of the change on B (10,000 resamples of sentences), sentences better/worse on B, error types on B.')
    n = lambda cl, nm: np.mean([len(c.lst(nm)) for c in cl])
    p(f'mean list length: fused {n(B, "fused"):.0f}, m1 {n(B, "m1"):.0f}, m2 {n(B, "m2"):.0f}')
    p()
    p('-- references --')
    R.line('fused top-1 (the app today)', top)
    R.line('model 1 alone, top-1', lambda c: top(c, 'm1'))
    R.line('model 2 alone, top-1', lambda c: top(c, 'm2'))
    for nm, f in (('fused top 10', lambda c: c.lst('fused', 10)), ('fused top 20', lambda c: c.lst('fused', 20)), ('fused all', lambda c: c.lst('fused')),
                  ('m1+m2 top 20 each', lambda c: c.union(['m1', 'm2'], 20)), ('fused+m1+m2 top 20 each', lambda c: c.union(['fused', 'm1', 'm2'], 20))):
        p(f'oracle (best entry) of {nm:<28} A {oracle(A, f) / R.nwA.sum() * 100:5.2f}   B {oracle(B, f) / R.nwB.sum() * 100:5.2f}')
    p()
    Ts = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 10]
    p('-- 1. word-level MBR over the fused list (free: uses only what the search already returns) --')
    best1, tab = R.family('MBR, fused list, fused-score posterior', lambda n, T: (lambda c: mbr_list(c, 'fused', n, T)), dict(n=[10, 20, 40, None], T=Ts))
    p('   A grid (errors on A; rows n, columns T=' + ','.join(map(str, Ts)) + f'); baseline {R.eA0.sum()}')
    for nn in [10, 20, 40, None]:
        p(f'     n={str(nn):<5}' + ' '.join(f'{e:4d}' for kw, e in tab if kw['n'] == nn))
    p('   the same grid on B (NOT used for selection; shows how flat the surface is); baseline ' + str(R.eB0.sum()))
    for nn in [10, 20, 40, None]:
        p(f'     n={str(nn):<5}' + ' '.join(f'{wer(B, run(B, lambda c: mbr_list(c, "fused", nn, T))).sum():4d}' for T in Ts))
    R.family('MBR, fused list, average of the two models\' posteriors', lambda n, T: (lambda c: mbr_list(c, 'fused', n, T, 'mix')), dict(n=[10, 20, 40, None], T=Ts))
    R.family('MBR on letters instead of words, fused list', lambda n, T: (lambda c: mbr_list(c, 'fused', n, T, chars=True)), dict(n=[10, 20, 40, None], T=Ts))
    for T in (1, 2, 4):
        R.line(f'  fixed setting: words, n=all, T={T}', lambda c: mbr_list(c, 'fused', None, T))
    for nm, cl in (('A', A), ('B', B)):
        pt = [posteriors([c.h[i]['beam']['fused'] for i in c.lst('fused')], 1.0) for c in cl]
        p(f'   why so little changes, split {nm}: at T=1 the top guess holds {np.median([x[0] for x in pt]) * 100:.0f}% of the probability (median; '
          f'{np.mean([x[0] > 0.5 for x in pt]) * 100:.0f}% of sentences above one half, where MBR cannot change the answer); '
          f'the MBR answer differs from the top guess in {sum(mbr_list(c, "fused", None, 1) != top(c) for c in cl)} of {len(cl)} sentences')
    p()
    p('-- 2. combining each model\'s own list (needs two more searches) --')
    R.family('re-rank m1+m2 lists with the fused score', lambda k: (lambda c: rerank_union(c, ['m1', 'm2'], k)), dict(k=[10, 20, 30]))
    R.family('MBR over m1+m2 lists, fused-score posterior', lambda k, T: (lambda c: mbr_union(c, ['m1', 'm2'], k, T)), dict(k=[10, 20, 30], T=Ts))
    R.family('MBR over m1+m2 lists, average of model posteriors', lambda k, T: (lambda c: mbr_union(c, ['m1', 'm2'], k, T, 'mix')), dict(k=[10, 20, 30], T=Ts))
    R.family('ROVER word voting, m1+m2 lists, own posteriors', lambda k, T, null_scale: (lambda c: rover(c, ['m1', 'm2'], k, T, null_scale)),
             dict(k=[10, 20, 30], T=[0.5, 1, 2, 4], null_scale=[1.0, 0.7, 0.5]))
    R.family('ROVER word voting, m1+m2 lists, fused-score posterior', lambda k, T, null_scale: (lambda c: rover(c, ['m1', 'm2'], k, T, null_scale, 'fused')),
             dict(k=[10, 20, 30], T=[0.5, 1, 2, 4], null_scale=[1.0, 0.7, 0.5]))
    R.family('ROVER word voting, fused list only (free)', lambda k, T, null_scale: (lambda c: rover(c, ['fused'], k, T, null_scale)),
             dict(k=[10, 20, 40], T=[0.5, 1, 2, 4], null_scale=[1.0, 0.7, 0.5]))
    p()
    p('-- 3. union of the fused list and both single-model lists (fused search + two more searches + re-scoring) --')
    R.family('re-rank the union with the fused score', lambda k: (lambda c: rerank_union(c, ['fused', 'm1', 'm2'], k)), dict(k=[10, 20, 30]))
    R.family('MBR over the union, fused-score posterior', lambda k, T: (lambda c: mbr_union(c, ['fused', 'm1', 'm2'], k, T)), dict(k=[10, 20, 30], T=Ts))
    R.family('MBR over the union, average of model posteriors', lambda k, T: (lambda c: mbr_union(c, ['fused', 'm1', 'm2'], k, T, 'mix')), dict(k=[10, 20, 30], T=Ts))
    R.family('ROVER word voting over the union, fused-score posterior', lambda k, T, null_scale: (lambda c: rover(c, ['fused', 'm1', 'm2'], k, T, null_scale, 'fused')),
             dict(k=[10, 20, 30], T=[0.5, 1, 2, 4], null_scale=[1.0, 0.7, 0.5]))
    p()
    p('-- 4. length calibration: bonus per word added to the fused score, on the fused list --')
    bs = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, -0.2]
    R.family('re-rank fused list with a word bonus', lambda bonus: (lambda c: mbr_list(c, 'fused', None, 1e-3, bonus=bonus)), dict(bonus=bs))
    R.family('MBR with a word bonus', lambda bonus, T: (lambda c: mbr_list(c, 'fused', None, T, bonus=bonus)), dict(bonus=bs, T=[1, 2, 3, 4]))
    for nm, cl in (('A', A), ('B', B)):
        o = run(cl, top); s, d, i = edit_ops(cl, o)
        lh = sum(len(x) for x in o); lr = sum(len(c.ref) for c in cl)
        o2 = run(cl, lambda c: mbr_list(c, 'fused', best1['n'], best1['T'])); lm = sum(len(x) for x in o2)
        p(f'   split {nm}: top-1 has {lh} words for {lr} reference words ({lh / lr * 100:.1f}%), sub/del/ins {s}/{d}/{i}; the tuned MBR answer has {lm} words ({lm / lr * 100:.1f}%)')
    p()
    p('-- timing of the searches (1 thread, 8-bit, shared CPU; seconds per sentence, from eval/mbr_nbest.py) --')
    for nm, sp in (('A', 'A'), ('B', 'B')):
        rows = load_split(sp); s = {k: np.mean([r['sec'][k] for r in rows]) for k in ('fused', 'm1', 'm2', 'rescore_union')}
        p(f'   split {nm}: fused search {s["fused"]:.2f}  m1 alone {s["m1"]:.2f}  m2 alone {s["m2"]:.2f}  re-scoring ~{np.mean([r["sec"]["n_rescored"] for r in rows]):.0f} union entries {s["rescore_union"]:.2f}'
          f'  => m1+m2 instead of fused x{(s["m1"] + s["m2"]) / s["fused"]:.2f}, all three + re-scoring x{(s["fused"] + s["m1"] + s["m2"] + s["rescore_union"]) / s["fused"]:.2f} of today\'s reading time')
    import time
    lists = [[c.h[i]['w'] for i in c.lst('fused')] for c in B]; sc = [[c.h[i]['beam']['fused'] for i in c.lst('fused')] for c in B]
    t = time.time()
    for l, x in zip(lists, sc): mbr_pick(word_distances(l), posteriors(x, 1.0), x)
    p(f'   the MBR choice itself: {(time.time() - t) / len(B) * 1000:.1f} ms per sentence over the whole fused list (mean {np.mean([len(l) for l in lists]):.0f} entries)')
    d = {k: [] for k in W}
    for c in A + B:
        for h in c.h:
            if 'sc' in h and 'beam_parts' in h:
                for k in W: d[k].append(abs(h['sc'][k] - h['beam_parts'][k]))
    p('   note, score noise: the same hypothesis scored again in one batch differs from the score the search recorded by (mean abs.) '
      + ', '.join(f'{k} {np.mean(v):.2f}' for k, v in d.items()) + '; 8-bit layers pick their value range per batch. CTC (not 8-bit) is exact.')
    p()


if __name__ == '__main__':
    main()
