"""Word-level confusion network from the recogniser's n-best list (docs/research/word_correction.md).

The n-best list is whole sentences. The right words are often in it, but spread over several sentences. This turns
the list into one slot per word position. A slot holds the first guess's word (top; '' where the first guess has no
word there) and the other candidates' words at that position, each with a posterior: the share of the list's
probability (softmax of the sentence scores) held by the sentences with that word in that slot.

No model is needed and nothing is re-decoded: plain Python on 40 short word lists, 2-4 ms (eval/wc_time.py).
Two ways to line the candidates up (measured in eval/wc_eval.py):
  pivot   every candidate is aligned to the first guess (Levenshtein); words a candidate adds between two words
          of the first guess go into a gap slot there.
  rover   candidates are merged one at a time into the growing network (as in ROVER, Fiscus 1997).
"""
import math

# Chosen on LRS3 clips 0-199 for the fewest simulated key presses (eval/wc_sim.py); reported on clips 300-499.
DEPTH = 40        # candidates used (the search ends with about 70; sentence alternatives still come from the first 6)
TEMPERATURE = 1.5  # softmax temperature of the sentence scores
FLAG = 0.9        # a slot whose first-guess word holds less than this is flagged
#                   (with the sentence confidence added it finds wrong words better but saved no simulated keys on
#                   261 fresh clips, eval/wc_flag.py, so the posterior alone stays)
METHOD = 'pivot'
MARGIN = 0.0      # a sentence read again after a fix (rest_after) must score this much better to replace what stands
ONLY_DOUBTFUL = False   # ... and may differ from it only in words that were in doubt (only_doubtful)
MAX_ALTS = 3      # other words offered per slot
MIN_ALT = 0.0     # an alternative must hold at least this much to be offered


def posteriors(scores, temperature=1.0):
    m = max(scores)
    p = [math.exp((s - m) / max(temperature, 1e-6)) for s in scores]
    z = sum(p)
    return [x / z for x in p]


_sim = {}


def _char_dist(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def sub_cost(a, b, similar=True):
    """0 for the same word, else 1 to 1.5: words that are spelled alike are cheaper to put in one slot, so an
    alignment with several equally short solutions pairs SIR with SURE and not with YOU."""
    if a == b:
        return 0.0
    if not similar:
        return 1.0
    k = (a, b)
    c = _sim.get(k)
    if c is None:
        if len(_sim) > 50000:
            _sim.clear()
        c = _sim[k] = 1.0 + 0.5 * _char_dist(a, b) / max(len(a), len(b), 1)
    return c


def align(a, b, cost=None, similar=True):
    """Levenshtein alignment of two sequences: [(i, j)] with None for a gap on that side.
    cost(x, y): substitution cost (default sub_cost on words); insertions and deletions cost 1."""
    if cost is None:
        cost = lambda x, y: sub_cost(x, y, similar)
    n, m = len(a), len(b)
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1): d[i][0] = float(i)
    for j in range(1, m + 1): d[0][j] = float(j)
    for i in range(1, n + 1):
        ai, di, dp = a[i - 1], d[i], d[i - 1]
        for j in range(1, m + 1):
            di[j] = min(dp[j - 1] + cost(ai, b[j - 1]), dp[j] + 1.0, di[j - 1] + 1.0)
    out, i, j = [], n, m
    while i or j:
        if i and j and abs(d[i][j] - (d[i - 1][j - 1] + cost(a[i - 1], b[j - 1]))) < 1e-9:
            i -= 1; j -= 1; out.append((i, j))
        elif i and abs(d[i][j] - (d[i - 1][j] + 1.0)) < 1e-9:
            i -= 1; out.append((i, None))
        else:
            j -= 1; out.append((None, j))
    return out[::-1]


def _slot(top, weights):
    words = sorted(weights.items(), key=lambda kv: -kv[1])   # stable: ties keep the order the words first came in
    return dict(top=top, words=words, p=weights.get(top, 0.0))


def _pivot(cands, post, similar):
    top = cands[0]
    words = [dict() for _ in top]
    gaps = [[] for _ in range(len(top) + 1)]   # gap g sits before word g of the first guess; a gap can hold several slots
    for c, p in zip(cands, post):
        g = k = 0
        for i, j in align(top, c, similar=similar):
            if i is None:
                if k == len(gaps[g]): gaps[g].append({})
                gaps[g][k][c[j]] = gaps[g][k].get(c[j], 0.0) + p; k += 1
            else:
                w = c[j] if j is not None else ''
                words[i][w] = words[i].get(w, 0.0) + p; g, k = i + 1, 0
    out = []
    for g in range(len(top) + 1):
        for s in gaps[g]:
            s = dict(s); s[''] = max(0.0, 1.0 - sum(s.values()))
            out.append(_slot('', s))
        if g < len(top):
            out.append(_slot(top[g], words[g]))
    return out


def _rover(cands, post, similar):
    net = [dict(top=w, w={w: post[0]}) for w in cands[0]]
    mass = post[0]
    for c, p in zip(cands[1:], post[1:]):
        def cost(slot, word):
            return min(sub_cost(x, word, similar) if x else 1.0 for x in slot['w'])
        new = []
        for i, j in align(net, c, cost=cost):
            if i is None:
                new.append(dict(top='', w={'': mass, c[j]: p}))
            else:
                s = net[i]; w = c[j] if j is not None else ''
                s['w'][w] = s['w'].get(w, 0.0) + p; new.append(s)
        net = new; mass += p
    return [_slot(s['top'], s['w']) for s in net]


def build(texts, scores, method=METHOD, depth=DEPTH, temperature=TEMPERATURE, similar=True):
    """Slots for an n-best list, best first: texts (strings or word lists) and their scores (log domain).
    Each slot: top (the first guess's word, '' in a gap), words [(word, posterior)] best first ('' = no word
    here), p (the posterior of top). ' '.join(s['top'] for s in slots if s['top']) is the first guess."""
    cands = [t.split() if isinstance(t, str) else list(t) for t in texts[:depth]]
    if not cands:
        return []
    post = posteriors(list(scores[:depth]), temperature)
    return (_rover if method == 'rover' else _pivot)(cands, post, similar)


def alternatives(slot, k=MAX_ALTS, min_p=MIN_ALT):
    """The other words offered in a slot, best first ('' means: drop the word)."""
    return [w for w, p in slot['words'] if w != slot['top'] and p >= min_p][:k]


def flagged(slot, threshold=FLAG):
    """Is the first guess's word here in doubt? In a gap: is a word likely missing here?"""
    return slot['p'] < threshold and bool(alternatives(slot))


def only_doubtful(slots, similar=True):
    """A test for sentences: does it differ from what the slots show only where a word is in doubt? A new word may come
    in at a flagged gap or next to a word in doubt that changes too."""
    shown = [s for s in slots if s['cur']]; old = [s['cur'] for s in shown]
    gaps, g = set(), 0
    for s in slots:
        if s['cur']: g += 1
        elif s['flag']: gaps.add(g)

    def ok(words):
        al = align(old, words, similar=similar); moved = {i for i, j in al if i is not None and (j is None or old[i] != words[j])}
        if any(not shown[i]['flag'] for i in moved): return False
        g = 0
        for i, j in al:
            if i is not None: g = i + 1
            elif g not in gaps and g not in moved and g - 1 not in moved: return False
        return True
    return ok


def rest_after(hyps, settled, old, banned=(), old_score=None, margin=0.0, allowed=None):
    """What may follow words the user has settled (hush/refix.py): hyps [(words, score)] best first, whole sentences.
    Keeps those that begin with the settled words and do not go on with a word the user just took out (banned).
    The first choice is the best one that is allowed (a test, see only_doubtful) and scores more than margin better than
    old, the rest as it stands; else old stays first. The others follow, best first: they are what the slots offer.
    Returns (word lists, scores); just old when nothing fits."""
    n = len(settled); old = list(old)
    fit = [(list(w[n:]), s) for w, s in hyps if list(w[:n]) == list(settled) and not (len(w) > n and w[n] in banned)]
    if not fit:
        return [old], [0.0]
    k = next((k for k, (w, _) in enumerate(fit) if w == old), None)
    if k is None:
        fit.append((old, old_score if old_score is not None else fit[-1][1])); k = len(fit) - 1
    top = next((i for i, (w, s) in enumerate(fit) if s > fit[k][1] + margin and (allowed is None or allowed(w))), k)
    fit = [fit[top]] + fit[:top] + fit[top + 1:]
    return [w for w, _ in fit], [s for _, s in fit]


def _shown(texts, scores, **kw):
    """The slots of an n-best list that a front end shows, ready to be edited."""
    out = []
    for s in build(texts, scores, **kw):
        f = flagged(s)
        if s['top'] or f:
            out.append(dict(top=s['top'], alts=alternatives(s), flag=f, cur=s['top']))
    return out


class WordEdit:
    """One result's words as the preview window shows and edits them (hush/app.py).

    Shown slots: every word of the first guess, and a gap only where a word is likely missing (a flagged gap).
    Each: top (the first guess's word), alts (other words offered, best first; '' = no word), flag,
    cur (what stands there now: a word, '' or typed text). sel: the selected slot's index, or None."""

    def __init__(self, texts, scores, **kw):
        self.slots = _shown(texts, scores, **kw)
        self.sel = None
        self.fixed = None   # the slot changed last

    def settled(self):
        """After a fix: (the words up to it, the rest, words taken out right there), or None when the rest must stay as
        it is: the user has already chosen a later word (even if it is the first guess again)."""
        i = self.fixed
        if i is None or any(s.get('yours') or s['cur'] != s['top'] for s in self.slots[i + 1:]):
            return None
        words = ' '.join(s['cur'] for s in self.slots[:i + 1] if s['cur']).split()
        banned, k = set(), i
        while k >= 0 and not self.slots[k]['cur']:
            banned |= {self.slots[k]['top']} - {''}; k -= 1
        return (words, [s['cur'] for s in self.slots[i + 1:] if s['cur']], banned)

    def set_rest(self, texts, scores):
        """New slots for everything after the last fix (rest_after). Returns whether the words changed."""
        old = self.words(); k = self.fixed + 1; before = [s['cur'] for s in self.slots[k:] if s['cur']]
        at = self.slots[self.sel]['cur'] if self.sel is not None else None
        new = _shown(texts, scores) if any(texts) else []; filled = [s for s in new if s['cur']]; now = [s['cur'] for s in filled]
        kept = {j for i, j in align(before, now) if i is not None and j is not None and before[i] == now[j]}
        for j, s in enumerate(filled): s['reread'] = j not in kept      # for the screen: this word is new here
        self.slots = self.slots[:k] + new        # a new list: another thread may be going through the old one
        if self.sel is not None and (self.sel >= len(self.slots) or self.slots[self.sel]['cur'] != at):
            self.sel = None   # the word under the cursor is another one now
        return self.words() != old

    def words(self):
        return [s['cur'] for s in self.slots if s['cur']]

    def tab(self):
        """Select the next flagged slot; after the last one, none."""
        start = -1 if self.sel is None else self.sel
        self.sel = next((i for i in range(start + 1, len(self.slots)) if self.slots[i]['flag']), None)
        return self.sel

    def move(self, step):
        """One slot right (+1) or left (-1). From none: the first or the last. Past either end: none."""
        if self.sel is None:
            i = 0 if step > 0 else len(self.slots) - 1
        else:
            i = self.sel + step
        self.sel = i if 0 <= i < len(self.slots) else None
        return self.sel

    def _put(self, s, new):
        old, s['cur'] = s['cur'], new
        if not self.words():   # a sentence keeps at least one word
            s['cur'] = old
        if s['cur'] != old: self.fixed = self.sel; s['yours'] = True; s.pop('reread', None)
        return s['cur'] != old

    def cycle(self):
        """The selected slot's next word: the first guess, then each other word, then round again."""
        if self.sel is None:
            return False
        s = self.slots[self.sel]
        ring = [s['top']] + [w for w in s['alts'] if w != s['top']]
        k = ring.index(s['cur']) if s['cur'] in ring else 0
        for step in range(1, len(ring)):
            if self._put(s, ring[(k + step) % len(ring)]):
                return True
        return False

    def put(self, text):
        """Typed text for the selected slot: one word, several, or '' for no word."""
        if self.sel is None:
            return False
        return self._put(self.slots[self.sel], ' '.join(text.split()))

    def shown(self, emptied=False, slots=None):
        """Indices of the slots a front end shows: every slot that holds a word, an empty one while it is flagged or
        selected, and (emptied=True, for a front end that selects by pointing) one whose word was taken out."""
        return [i for i, s in enumerate(self.slots if slots is None else slots)
                if s['cur'] or s['flag'] or i == self.sel or (emptied and s['top'])]

    def others(self, i, slots=None):
        """What slot i can be swapped for, best first: its other guesses and, after a change, the first guess again
        ('' = no word). Never what stands there now."""
        s = (self.slots if slots is None else slots)[i]
        return [w for w in dict.fromkeys([s['top']] + s['alts']) if w != s['cur']]

    def spans(self):
        """For drawing: [(text, flagged, selected)]; an empty slot is shown as '_' while flagged or selected."""
        return [(self.slots[i]['cur'] or '_', self.slots[i]['flag'], i == self.sel) for i in self.shown()]
