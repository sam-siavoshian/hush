"""After the user fixes one word, does reading the rest again (hush/refix.py) remove further errors by itself?

A simulated user as in eval/wc_sim.py (same cost model, same slots, same keys): it finds the cheapest set of fixes for
what is on the screen, makes the leftmost one, and then
  static   goes on with the next fix of that plan (the app today)
  list     (free) the listed sentences that begin with the settled words are ranked again
  beam     the search runs again from the settled words (every word up to the fix), and the user plans anew
Search results are cached by (clip, settled words), so the report costs nothing once it has run.

    lane.sh long .venv/bin/python eval/r6_lattice_fix.py --split A          # decode what is missing, then print
    .venv/bin/python eval/r6_lattice_fix.py --split A --report              # no model
"""
import sys, os, copy, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from hush import wordnet
from hush.wordnet import align
from eval.wc_lib import shown_slots, boot_diff, boot_ratio, chars
from eval.r6_lattice_lib import OUT, Data, errs

BIG = 10**6; TOUCH = 1


def plan(slots, ref):
    """The cheapest fixes that make the shown slots say ref (eval/wc_lib.fix_plan, but it also says what is done):
    [(slot, keys, words left there, reference words settled up to and including this slot)]."""
    n = len(ref); dp = [((j, 0), None) for j in range(n + 1)]; layers = []
    for s in slots:
        new = [((BIG, 0), None)] * (n + 1)
        def put(j, val, back):
            if val < new[j][0]: new[j] = (val, back)
        for j in range(n + 1):
            (e, c), _ = dp[j]
            if e >= BIG: continue
            for w, k, act in [(s['top'], 0, None)] + [(w, r + TOUCH, (r, w)) for r, w in enumerate(s['alts'], 1)]:
                if not w: put(j, (e, c + k), (j, act))
                else:
                    put(j, (e + 1, c + k), (j, act))
                    if j < n: put(j + 1, (e + (w != ref[j]), c + k), (j, act))
            for j2 in range(j, min(n, j + 3) + 1):
                span = ref[j:j2]
                if span == [s['top']] or (not span and not s['top']): continue
                k = 2 + len(' '.join(span)); put(j2, (e, c + k + TOUCH), (j, (k, ' '.join(span))))
        for j in range(1, n + 1):
            v = (new[j - 1][0][0] + 1, new[j - 1][0][1])
            if v < new[j][0]: new[j] = (v, ('skip', None))
        layers.append(new); dp = new
    acts, j = [], n; left = dp[n][0][0]
    for si in range(len(slots) - 1, -1, -1):
        while layers[si][j][1][0] == 'skip': j -= 1
        frm, act = layers[si][j][1]
        if act: acts.append((si, act[0], act[1], j))
        j = frm
    return left, acts[::-1]


def nav(flags, start, target):
    """Fewest presses from slot start (-1: none selected) to target. Tab: next flagged; '.' / ',' one right / left."""
    n = len(flags); dist = {start: 0}; q = [start]
    while q and target not in dist:
        p = q.pop(0); f = next((i for i in range(p + 1, n) if flags[i]), None)
        for r in (f, p + 1 if p + 1 < n else None, (p - 1 if p > 0 else None) if p >= 0 else (n - 1 if start == -1 else None)):
            if r is not None and r not in dist: dist[r] = dist[p] + 1; q.append(r)
    return dist[target]


def slots_of(texts, scores):
    return shown_slots(wordnet.build(texts, scores), wordnet.FLAG)


def right(hyp, ref):
    """Positions of the true words that hyp has."""
    return {j for i, j in wordnet.align(hyp, ref) if i is not None and j is not None and hyp[i] == ref[j]}


def simulate(c, reread, sentence_keys=True):
    """reread(settled words) -> ([word lists that follow them], scores) best first, or None: static.
    Returns keys, fixes and per fix (errors in the rest before reading again, after)."""
    ref = c['ref'].split(); texts = [h['text'].split() for h in c['hyps']]; scores = [h['score'] for h in c['hyps']]
    keys = fixes = 0; log = []; rest = ref; settled = []; first = True; banned = set()
    while True:
        sl = slots_of(texts, scores)
        if texts[0] == rest: break
        if sentence_keys and rest in texts[1:4]: keys += 1; fixes += 1; break
        if not [s for s in sl if s['top']] or not sl:      # nothing left on the screen to select: type on after the last settled word
            keys += 2 + chars(settled[-1:] + rest); fixes += 1; break
        left, acts = plan(sl, rest); assert left == 0 and acts, (settled, rest, texts[0])
        flags = [s['flag'] for s in sl]; pos = -1 if first else -2; cost = 0
        for si, k, _, _ in acts: cost += nav(flags, pos, si) + k if pos != -2 else nav([False] + flags, 0, si + 1) + k; pos = si
        if first and sentence_keys and chars(ref) + 2 <= cost: keys += chars(ref) + 2; fixes += 1; break   # retype it all, as today
        if reread is None: keys += cost; fixes += len(acts); break
        si, k, _, j = acts[0]
        keys += (nav(flags, -1, si) if first else nav([False] + flags, 0, si + 1)) + k; fixes += 1; first = False
        banned = (banned if j == 0 else set()) | ({sl[si]['top']} if acts[0][2] == '' else set())   # words the user took out right here
        settled = settled + rest[:j]; rest = rest[j:]
        old = [s['top'] for s in sl[si + 1:] if s['top']]
        texts, scores = reread(c, settled, old, banned, sl[si + 1:])
        log.append((errs(old, rest), errs(texts[0], rest), len(rest), len(right(old, rest) - right(texts[0], rest)), texts[0] != old))
        if not rest and not texts[0]: break
    return keys, fixes, log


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


def choose_rest(hyps, settled, old, banned=(), old_score=None, margin=0.0, allowed=None):
    """What may follow words the user has settled (hush/wordnet.rest_after, but the screen may change): hyps [(words, score)] best first, whole sentences.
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


INF = float('inf')
RULES = {'always': (0.0, False), 'margin 1': (1.0, False), 'margin 2': (2.0, False), 'margin 4': (4.0, False), 'doubtful words only': (0.0, True),
         'doubtful words only, margin 1': (1.0, True), 'doubtful words only, margin 2': (2.0, True), 'offer only, change nothing': (INF, False)}


class Reader:
    """Reads the rest again with the models (hush/refix.py on hush/beam.py); cached on disk. rule: when the screen changes."""
    def __init__(self, split, load=True, budget=1e9, beam=10):
        self.beam = beam; self.path = f'{OUT}/fix_fast{beam}_{split}.jsonl'; self.D = Data(split, enc=load); self.cache = {}; self.olds = {}; self.t0 = time.time(); self.budget = budget
        self.r = None; self.load = load; self.rule = 'always'
        if os.path.exists(self.path):
            for l in open(self.path):
                x = json.loads(l); (self.olds if 'old' in x else self.cache)[x['i'], x['p']] = x

    def _ready(self, k):
        if not self.load: raise KeyError(k)
        if time.time() - self.t0 > self.budget: raise TimeoutError
        if self.r is None:
            from eval.mbr_lib import load_decoders
            from hush.refix import PrefixReader
            self.rec, _ = load_decoders(20); self.r = PrefixReader(self.rec, self.beam); assert self.r.fast is not None

    def _keep(self, d, k, x):
        d[k] = x
        with open(self.path, 'a') as f: f.write(json.dumps(x) + '\n')

    def __call__(self, c, settled, old, banned, slots):
        k = (c['i'], ' '.join(settled))
        if k not in self.cache:
            self._ready(k); t = time.time(); h = self.r.read(self.D.enc(c['i']), self.D.encode(k[1]) if k[1] else [])
            self._keep(self.cache, k, dict(i=c['i'], p=k[1], sec=round(time.time() - t, 3), hyps=[(q['text'], round(q['score'], 3)) for q in h]))
        H = [(t.split(), s) for t, s in self.cache[k]['hyps']]; whole = ' '.join(settled + old); so = None
        if whole and whole not in {t for t, _ in self.cache[k]['hyps']}:
            q = (c['i'], whole)
            if q not in self.olds:
                self._ready(q); t = time.time(); v = self.r.score(self.D.enc(c['i']), self.D.encode(whole))
                self._keep(self.olds, q, dict(i=c['i'], p=whole, old=round(v, 3), sec=round(time.time() - t, 3)))
            so = self.olds[q]['old']
        margin, doubt = RULES[self.rule]
        return choose_rest(H, settled, old, banned, so, margin, only_doubtful([dict(s, cur=s['top']) for s in slots]) if doubt else None)


def from_list(c, settled, old, banned, slots):
    return choose_rest(((h['text'].split(), h['score']) for h in c['hyps']), settled, old, banned)


def out_of_order(c, reread):
    """The user makes the SECOND fix of the plan first, so an error still stands before it and the words taken as settled
    are not all right. Returns (errors in the rest before, after) or None."""
    ref = c['ref'].split(); texts = [h['text'].split() for h in c['hyps']]; sl = slots_of(texts, [h['score'] for h in c['hyps']])
    if texts[0] == ref: return None
    left, acts = plan(sl, ref)
    if left or len(acts) < 2: return None
    si, _, act, j = acts[1]
    settled = [s['top'] for s in sl[:si] if s['top']] + act.split(); old = [s['top'] for s in sl[si + 1:] if s['top']]; rest = ref[j:]
    if not settled or not rest: return None
    new = reread(c, settled, old, {sl[si]['top']} if not act else set(), sl[si + 1:])[0][0]
    return errs(old, rest), errs(new, rest)


def report(D, readers):
    C = D.clips; nw = np.array([len(c['ref'].split()) for c in C], float)
    base = np.array([simulate(c, None)[:2] for c in C], float); wrong = sum(c['hyps'][0]['text'] != c['ref'] for c in C)
    print(f'split {D.split}: {len(C)} sentences, {int(nw.sum())} words, first guess wrong in {wrong}; the app today: {int(base[:, 0].sum())} keys, {base[:, 0].sum() / nw.sum():.3f} per word, {int(base[:, 1].sum())} fixes')
    print(f'  {"after a fix":32s} {"keys":>5} {"per word: change, 95% interval":>32} {"%":>6} {"sentences: fewer/more keys":>27} | {"fixes with words after":>23} {"screen changed":>15} {"errors before->after":>21} {"removed some":>13} {"ADDED some":>11} {"broke a right word":>19}')
    for name, r in readers:
        R = [simulate(c, r) for c in C]; k = np.array([x[0] for x in R], float); L = [y for x in R for y in x[2] if y[2]]; m = max(len(L), 1)
        d = boot_diff(k, base[:, 0], nw, scale=1.0); pc = lambda v: f'{v} ({100 * v / m:.0f}%)'
        print(f'  {name:32s} {int(k.sum()):5d} {(k.sum() - base[:, 0].sum()) / nw.sum():+14.3f} [{d[0]:+.3f}, {d[1]:+.3f}] {100 * (k.sum() / base[:, 0].sum() - 1):+5.1f}% {int((k < base[:, 0]).sum()):>15}/{int((k > base[:, 0]).sum())}            | {len(L):>23} '
              f'{pc(sum(y[4] for y in L)):>15} {sum(y[0] for y in L):>12} -> {sum(y[1] for y in L):<5} {pc(sum(y[1] < y[0] for y in L)):>13} {pc(sum(y[1] > y[0] for y in L)):>11} {pc(sum(y[3] > 0 for y in L)):>19}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--splits', default='AC'); ap.add_argument('--report', action='store_true', help='no models: only what is cached')
    ap.add_argument('--threads', type=int, default=1); ap.add_argument('--budget', type=float, default=660); ap.add_argument('--beams', default='10'); ap.add_argument('--rules', default='', help='RULES to run, with ; between them (default: all)')
    ap.add_argument('--order', action='store_true', help='also: the second fix made first')
    a = ap.parse_args(); rules = [r for r in RULES if not a.rules or r in a.rules.split(';')]; t0 = time.time()
    if not a.report:
        import torch; torch.set_num_threads(a.threads)
    for s in a.splits:
        for beam in map(int, a.beams.split(',')):
            R = Reader(s, load=not a.report, beam=beam); R.budget = a.budget - (time.time() - t0); mine = rules if beam == 10 else ['always']
            try:
                rs = []
                for rule in mine:
                    q = copy.copy(R); q.rule = rule
                    if not a.report:
                        for c in R.D.clips: simulate(c, q); R.r = q.r = q.r or R.r; R.rec = getattr(q, 'rec', None)
                    rs.append((rule, q))
                print(f'beam {beam}'); report(R.D, ([('list, ranked again (no model)', from_list)] if beam == 10 else []) + rs)
                if a.order and beam == 10:
                    for rule, q in rs:
                        x = [y for y in (out_of_order(c, q) for c in R.D.clips) if y]; b, e = np.array(x, float).T; g = boot_ratio(b - e, np.ones(len(b)), scale=1.0)
                        print(f'  second fix made first (an error still stands before it), {rule}: {len(x)} fixes, errors in the rest {int(b.sum())} -> {int(e.sum())}, {np.mean(b - e):+.2f} gone per fix [{g[0]:+.2f}, {g[1]:+.2f}]; added some {int((e > b).sum())}')
            except TimeoutError: print('time is up; run again to go on'); sys.exit(3)
            t = [x['sec'] for x in R.cache.values()]; o = [x['sec'] for x in R.olds.values()]
            print(f'  seconds per re-read ({a.threads if not a.report else "as decoded:"} thread): median {np.median(t):.2f}, mean {np.mean(t):.2f}, 90th percentile {np.percentile(t, 90):.2f}, worst {max(t):.2f}; scoring what stands: mean {np.mean(o) if o else 0:.2f}', flush=True)
    print('ALLDONE', flush=True)
