"""Shared code for the word-level correction experiments (eval/wc_*.py). No model is loaded: everything runs on
the cached n-best lists of eval/mbr_nbest.py (two models voting, beam 20, as the app decodes).

The list used is the app's: the fused search's ended hypotheses, best first, with the search's own score.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from hush import wordnet

DATA = '/home/user/data/mbr'
SPLITS = {'A': 0, 'B': 300}   # tune on A (clips 0-199), report on B (clips 300-499)


class Clip:
    def __init__(self, r):
        self.i = r['i']; self.ref = r['ref'].split()
        hs = sorted((h for h in r['hyps'] if 'fused' in h['rank']), key=lambda h: h['rank']['fused'])
        self.texts = [h['text'].split() for h in hs]
        self.scores = [h['beam']['fused'] for h in hs]
        bp = hs[0]['beam_parts']   # the app's sentence confidence (hush/quality.py): mean decoder log-probability per token
        self.conf = 0.5 * (bp['decoder'] + bp['decoder2']) / (len(hs[0]['toks']) + 1)
        self._net = {}

    def net(self, method='pivot', depth=10, T=1.0, similar=True):
        k = (method, depth, T, similar)
        if k not in self._net:
            self._net[k] = wordnet.build(self.texts, self.scores, method=method, depth=depth or 10**6, temperature=T, similar=similar)
        return self._net[k]


def load(split):
    """'A', 'B', or 'C': the fresh clips of eval/wc_nbest_c.py (200-299 and 500-660), read only by eval/wc_flag.py."""
    path = f'{DATA}/nbest_C.jsonl' if split == 'C' else f'{DATA}/nbest_{SPLITS[split]}_200.jsonl'
    return sorted((Clip(json.loads(l)) for l in open(path)), key=lambda c: c.i)


def edits(hyp, ref):
    """Word edit distance."""
    prev = list(range(len(ref) + 1))
    for i, x in enumerate(hyp, 1):
        cur = [i]
        for j, y in enumerate(ref, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def options(slot, k):
    """The words a slot offers when it shows k words: the first guess's word and its k-1 best other words."""
    return [slot['top']] + wordnet.alternatives(slot, k - 1, 0.0)


def net_oracle(option_sets, ref):
    """Fewest word errors of any path through the slots (one option per slot; '' = no word)."""
    n = len(ref)
    dp = list(range(n + 1))
    for opts in option_sets:
        empty = '' in opts; words = set(opts) - {''}
        new = [0] * (n + 1)
        for j in range(n + 1):
            best = dp[j] if empty else 10**9
            if words:
                best = min(best, dp[j] + 1)                                    # an extra word
                if j: best = min(best, dp[j - 1] + (ref[j - 1] not in words))  # the right word, or a wrong one
            if j: best = min(best, new[j - 1] + 1)                             # a word of the reference is missing
            new[j] = best
        dp = new
    return dp[n]


def slot_oracle(net, ref, k):
    return net_oracle([options(s, k) for s in net], ref)


def label_slots(net, ref):
    """Which slots hold an error of the first guess. Returns (wrong, missed): wrong[s] is True for a word slot whose
    word is a substitution or an insertion, None for a gap slot; missed = [(gap position in the first guess,
    reference word)] for the reference words the first guess left out."""
    hyp = [s['top'] for s in net if s['top']]
    al = wordnet.align(hyp, ref)
    bad = [False] * len(hyp); missed = []; pos = 0
    for i, j in al:
        if i is None: missed.append((pos, ref[j]))
        else:
            pos = i + 1
            if j is None or hyp[i] != ref[j]: bad[i] = True
    it = iter(bad)
    return [next(it) if s['top'] else None for s in net], missed


def boot_ratio(num, den, n=10000, seed=0, scale=100.0):
    """95% bootstrap interval over sentences of sum(num) / sum(den)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    ix = np.random.default_rng(seed).integers(0, len(num), (n, len(num)))
    return np.percentile(num[ix].sum(1) / np.maximum(den[ix].sum(1), 1e-9) * scale, [2.5, 97.5])


def boot_diff(num1, num0, den, n=10000, seed=0, scale=100.0):
    """95% paired bootstrap interval over sentences of (sum(num1) - sum(num0)) / sum(den)."""
    num1, num0, den = np.asarray(num1, float), np.asarray(num0, float), np.asarray(den, float)
    ix = np.random.default_rng(seed).integers(0, len(den), (n, len(den)))
    return np.percentile((num1[ix].sum(1) - num0[ix].sum(1)) / den[ix].sum(1) * scale, [2.5, 97.5])


# ---------- simulated user (eval/wc_sim.py) ----------
TOUCH = 1   # stand-in for the keys to reach a slot while the cheapest set of fixes is searched; the real count comes after
BIG = 10**6


def shown_slots(net, threshold, k=3, min_alt=0.0, alts=True):
    """What the user sees: every word of the first guess, and a gap only where a word is likely missing (flagged).
    Each: top, alts (other words offered, best first), flag."""
    out = []
    for s in net:
        f = wordnet.flagged(s, threshold) and alts
        if not s['top'] and not f:
            continue
        out.append(dict(top=s['top'], alts=wordnet.alternatives(s, k, min_alt) if alts else [], flag=f))
    return out


def nav_keys(n, flags, targets):
    """Fewest key presses to visit the target slots, left to right, from nothing selected. Tab: next flagged slot.
    '.': next slot (from nothing: the first). ',': previous slot (from nothing: the last)."""
    nxt = [None] * (n + 1)   # index p + 1 for position p in -1..n-1
    f = None
    for p in range(n - 1, -2, -1):
        nxt[p + 1] = f
        if p >= 0 and flags[p]: f = p
    total, pos = 0, -1
    for t in targets:
        if t == pos: continue
        dist = {pos: 0}; q = [pos]
        while q and t not in dist:
            p = q.pop(0)
            for r in (nxt[p + 1], p + 1 if p + 1 < n else None, (p - 1 if p > 0 else None) if p >= 0 else n - 1):
                if r is not None and r not in dist: dist[r] = dist[p] + 1; q.append(r)
        total += dist[t]; pos = t
    return total


def fix_plan(slots, ref, cycle='all', typed='all'):
    """The cheapest way to the fewest word errors. Per slot the user may keep the word (free), press x r times for
    the r-th other word, or press e, type what belongs there (no, one or several words) and Enter: 2 + letters and
    spaces. cycle / typed say in which slots that is done: 'all', 'flag' (only flagged ones) or 'none'.
    Returns (errors left, keys without moving, [slot indices touched])."""
    n = len(ref)
    dp = [((j, 0), None) for j in range(n + 1)]   # (errors, keys), back-pointer
    layers = []
    for si, s in enumerate(slots):
        new = [((BIG, 0), None)] * (n + 1)
        def put(j, val, frm, touched):
            if val < new[j][0]: new[j] = (val, (frm, touched))
        can_type = typed == 'all' or (typed == 'flag' and s['flag'])
        can_cycle = cycle == 'all' or (cycle == 'flag' and s['flag'])
        for j in range(n + 1):
            (e, c), _ = dp[j]
            if e >= BIG: continue
            opts = [(s['top'], 0, False)] + ([(w, r + TOUCH, True) for r, w in enumerate(s['alts'], 1)] if can_cycle else [])
            for w, k, tch in opts:
                if not w: put(j, (e, c + k), j, tch)
                else:
                    put(j, (e + 1, c + k), j, tch)
                    if j < n: put(j + 1, (e + (w != ref[j]), c + k), j, tch)
            if can_type:
                for j2 in range(j, min(n, j + 3) + 1):
                    span = ref[j:j2]
                    if span == [s['top']] or (not span and not s['top']): continue
                    put(j2, (e, c + 2 + len(' '.join(span)) + TOUCH), j, True)
        for j in range(1, n + 1):   # a reference word nothing produced
            v = (new[j - 1][0][0] + 1, new[j - 1][0][1])
            if v < new[j][0]: new[j] = (v, ('skip', None))
        layers.append(new); dp = new
    (e, c), _ = dp[n]
    touched, j = [], n
    for si in range(len(slots) - 1, -1, -1):
        while layers[si][j][1][0] == 'skip': j -= 1
        frm, t = layers[si][j][1]
        if t: touched.append(si)
        j = frm
    touched.reverse()
    return e, c - TOUCH * len(touched), touched


def chars(words):
    return len(' '.join(words))
