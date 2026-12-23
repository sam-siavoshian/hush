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
from hush.wordnet import rest_after
from eval.wc_lib import shown_slots, boot_diff, boot_ratio, chars
from eval.r6_lattice_lib import OUT, Data, errs

BIG = 10**6; TOUCH = 1; MARGINS = (0.0, 0.5, 1.0, 2.0, 4.0)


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
        texts, scores = reread(c, settled, old, banned)
        log.append((errs(old, rest), errs(texts[0], rest), len(rest)))
        if not rest and not texts[0]: break
    return keys, fixes, log


class Reader:
    """Reads the rest again with the models; cached on disk."""
    def __init__(self, split, load=True, budget=1e9, beam=20):
        self.beam = beam; self.path = f'{OUT}/fix_beam{beam if beam != 20 else ""}_{split}.jsonl'; self.D = Data(split, enc=load); self.cache = {}; self.t0 = time.time(); self.budget = budget; self.r = None; self.load = load; self.margin = 0.0
        if os.path.exists(self.path):
            for l in open(self.path):
                x = json.loads(l); self.cache[x['i'], x['p']] = x

    def __call__(self, c, settled, old, banned):
        k = (c['i'], ' '.join(settled))
        if k not in self.cache:
            if not self.load: raise KeyError(k)
            if time.time() - self.t0 > self.budget: raise TimeoutError
            if self.r is None:
                from eval.mbr_lib import load_decoders
                from hush.refix import PrefixReader
                self.rec, _ = load_decoders(self.beam); self.r = PrefixReader(self.rec, self.beam)
            t = time.time(); h = self.r.read(self.D.enc(c['i']), self.D.encode(k[1]))
            x = dict(i=c['i'], p=k[1], sec=round(time.time() - t, 3), hyps=[(q['text'], round(q['score'], 3)) for q in h]); self.cache[k] = x
            with open(self.path, 'a') as f: f.write(json.dumps(x) + '\n')
        x = self.cache[k]
        return rest_after(((t.split(), s) for t, s in x['hyps']), settled, old, banned, self.margin)


def from_list(c, settled, old, banned):
    return rest_after(((h['text'].split(), h['score']) for h in c['hyps']), settled, old, banned)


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
    new = reread(c, settled, old, {sl[si]['top']} if not act else set())[0][0]
    return errs(old, rest), errs(new, rest)


def report(D, readers):
    C = D.clips; nw = np.array([len(c['ref'].split()) for c in C], float)
    base = np.array([simulate(c, None)[:2] for c in C], float); wrong = sum(c['hyps'][0]['text'] != c['ref'] for c in C)
    print(f'split {D.split}: {len(C)} sentences, {int(nw.sum())} words, first guess wrong in {wrong}')
    print(f'  {"":28s} {"keys":>6} {"per word":>9} {"change, 95% interval":>30} {"fixes":>6}   per fix: errors left in the rest before -> after reading again')
    print(f'  {"static (the app today)":28s} {int(base[:, 0].sum()):6d} {base[:, 0].sum() / nw.sum():9.3f} {"":>30} {int(base[:, 1].sum()):6d}')
    for name, r in readers:
        R = [simulate(c, r) for c in C]; k = np.array([x[0] for x in R], float); L = [y for x in R for y in x[2] if y[2]]
        d = boot_diff(k, base[:, 0], nw, scale=1.0); b, a = sum(y[0] for y in L), sum(y[1] for y in L)
        pb = np.array([sum(y[0] for y in x[2]) for x in R], float); pa = np.array([sum(y[1] for y in x[2]) for x in R], float); nf = np.array([sum(1 for y in x[2] if y[2]) for x in R], float)
        g = boot_ratio(pb - pa, nf, scale=1.0)
        print(f'  {name:28s} {int(k.sum()):6d} {k.sum() / nw.sum():9.3f} {(k.sum() - base[:, 0].sum()) / nw.sum():+10.3f} [{d[0]:+.3f}, {d[1]:+.3f}] {sum(x[1] for x in R):6d}   {b} -> {a} over {len(L)} fixes with words after them: '
              f'{(b - a) / max(len(L), 1):.2f} errors gone per fix [{g[0]:.2f}, {g[1]:.2f}]; fixes that removed some {sum(y[1] < y[0] for y in L)}, added some {sum(y[1] > y[0] for y in L)}; keys down in {int((k < base[:, 0]).sum())} sentences, up in {int((k > base[:, 0]).sum())}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--split', default='A'); ap.add_argument('--report', action='store_true'); ap.add_argument('--margins', action='store_true'); ap.add_argument('--order', action='store_true', help='only the fixes made out of order'); ap.add_argument('--beam', type=int, default=20)
    ap.add_argument('--threads', type=int, default=3); ap.add_argument('--budget', type=float, default=2400); ap.add_argument('--limit', type=int, default=999)
    a = ap.parse_args(); R = Reader(a.split, load=not a.report, budget=a.budget, beam=a.beam)
    if a.order:
        import torch; torch.set_num_threads(a.threads)
        x = [y for y in (out_of_order(c, R) for c in R.D.clips) if y]; b, e = np.array(x, float).T; g = boot_ratio(b - e, np.ones(len(b)), scale=1.0)
        print(f'split {a.split}, second fix made first (an error still stands before it): {len(x)} fixes, errors in the rest {int(b.sum())} -> {int(e.sum())}, {np.mean(b - e):+.2f} gone per fix [{g[0]:+.2f}, {g[1]:+.2f}]; removed some {int((e < b).sum())}, added some {int((e > b).sum())}\nALLDONE-ORDER')
        sys.exit(0)
    if not a.report:
        import torch; torch.set_num_threads(a.threads)
        try:
            for m in MARGINS if a.margins else (0.0,):
              R.margin = m
              for c in R.D.clips[:a.limit]:
                x = simulate(c, R)
                if x[2]: print(c['i'], x, flush=True)
        except TimeoutError: print('time is up; run again to go on'); sys.exit(3)
        R.margin = 0.0; print('ALLDONE' + ('-MARGINS' if a.margins else ''), flush=True)
    R.D.clips = R.D.clips[:a.limit]
    if a.margins:
        rs = []
        for m in MARGINS: q = copy.copy(R); q.margin = m; rs.append((f'read again, margin {m}', q))
        report(R.D, rs); sys.exit(0)
    report(R.D, [('list, ranked again (free)', from_list), ('read again', R)])
    s = [x['sec'] for x in R.cache.values()]; print(f'  seconds per re-read: mean {np.mean(s):.2f}, 90th percentile {np.percentile(s, 90):.2f}; {len(s)} re-reads')
