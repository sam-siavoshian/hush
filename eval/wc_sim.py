"""A simulated user corrects each first guess: today's sentence keys against word slots, counted in key presses.
(docs/research/word_correction.md, plan.md H4, part 2.) No model, no person: a cost model, stated below.

Cost model (every assumption is a simplification, in favour of no flow in particular unless noted):
  * The user knows the sentence they mouthed, sees every wrong word at once, and never mistypes. Reading and
    deciding cost nothing here. Real users pay for both, so key counts are a lower bound on effort for every flow,
    and flows that make the user read more choices (word slots) are flattered by that.
  * One key press = 1, whatever the key. Typing text costs one key per letter, space or apostrophe.
  * keyboard only: type the sentence. Cost = its letters and spaces.
  * today (complete): right first guess = 0. Else if one of the alternatives on keys 1-3 is exactly right = 1.
    Else t, the whole sentence, Enter = letters + 2.
  * today (pick only): press 1-3 if that sentence has fewer wrong words; never retype. Errors are left.
  * word slots: Tab = next flagged slot. "." / "," = one slot right / left (from nothing selected: first / last).
    x = the slot's next other word (r presses for the r-th of up to 3). e, text, Enter = type what belongs in the
    slot (no word, one word or several) = letters + 2. The fewest keys that make the sentence right are found by
    dynamic programming over the slots; moving is then counted exactly (shortest path).
  * word edit, no network (control): the same, but no flags and no offered words: "." / ",", e, text, Enter.
    It shows how much of a gain is the network and how much is just being able to retype one word.
  * "+ today's keys": per sentence the cheaper of the flow and today's flow (the old keys stay in the app).
  * tab-only flows: the user looks only at flagged slots; errors elsewhere stay. These leave errors.
  * Accepting a "Not sure" sentence (Enter) costs the same in every flow and is left out.
Keys per correct word = key presses / (reference words - word errors left).

The network settings (method, list depth, temperature, flag threshold, smallest posterior offered) are chosen on
split A for the fewest keys of the complete word-slot flow, then split B is reported once.

    python eval/wc_sim.py            # prints and appends to eval/wc_results.log
"""
import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.wc_lib import load, edits, shown_slots, nav_keys, fix_plan, chars, boot_ratio, boot_diff

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wc_results.log')


def out(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')


def today(c):
    if c.texts[0] == c.ref: return 0, 0
    if c.ref in c.texts[1:4]: return 1, 0
    return chars(c.ref) + 2, 0


def today_pick(c):
    e = [edits(t, c.ref) for t in c.texts[:4]]
    return (1 if min(e) < e[0] else 0), min(e)


def slots_flow(c, cfg, cycle='all', typed='all', detail=False):
    method, depth, T, thr, min_alt = cfg
    sl = shown_slots(c.net(method, depth, T, True), thr, 3, min_alt)
    e, k, touched = fix_plan(sl, c.ref, cycle, typed)
    nav = nav_keys(len(sl), [s['flag'] for s in sl], touched)
    return (k + nav, e, nav, len(touched), sum(s['flag'] for s in sl), len(sl)) if detail else (k + nav, e)


def control_flow(c):
    sl = shown_slots(c.net('pivot', 10, 1.0, True), 0.0, alts=False)
    e, k, touched = fix_plan(sl, c.ref, 'none', 'all')
    return k + nav_keys(len(sl), [False] * len(sl), touched), e


def main():
    A, B = load('A'), load('B')
    out('\n################ simulated correction: keys per correct word (eval/wc_sim.py) ################')
    out('cost model: see the top of eval/wc_sim.py. split A (clips 0-199): tuning only. split B (clips 300-499): reported once.')

    out('\n-- 1. tuning on A: total keys of the complete word-slot flow (today complete: %d; keyboard only: %d) --'
        % (sum(today(c)[0] for c in A), sum(chars(c.ref) for c in A)))
    THR = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01)
    grid = []
    for method, depth, T in itertools.product(('pivot', 'rover'), (10, 20, 40, 0), (0.5, 1.0, 1.5, 2.0, 3.0)):
        row = []
        for thr in THR:
            best = None
            for min_alt in (0.0, 0.01, 0.03):
                cfg = (method, depth, T, thr, min_alt)
                k = sum(slots_flow(c, cfg)[0] for c in A)
                grid.append((k, cfg))
                if best is None or k < best: best = k
            row.append(best)
        out(f'  {method:5s} depth {depth or "all":>3} T={T:<3}  flag below ' + '  '.join(f'{t}: {k}' for t, k in zip(THR, row)) + '   (best of 3 smallest-posterior settings)')
    kbest, cfg = min(grid, key=lambda g: (g[0], g[1][1] or 10**6))
    out(f'chosen on A: method={cfg[0]}, depth={cfg[1] or "all"}, T={cfg[2]}, flag below {cfg[3]}, offer words with posterior >= {cfg[4]}  ({kbest} keys)')
    out('  (flag below 1.01 = every slot that has another word is flagged)')

    out('\n-- 2. split B: %d sentences, %d words, %d letters and spaces; first guess right in %d sentences --'
        % (len(B), sum(len(c.ref) for c in B), sum(chars(c.ref) for c in B), sum(c.texts[0] == c.ref for c in B)))
    nw = np.array([len(c.ref) for c in B], float)
    flows = [
        ('do nothing', lambda c: (0, edits(c.texts[0], c.ref))),
        ('keyboard only (type the sentence)', lambda c: (chars(c.ref), 0)),
        ('today, complete: 1-3, else retype the sentence', today),
        ('word edit, no network (control)', control_flow),
        ('word slots, complete: Tab / x / type the word', lambda c: slots_flow(c, cfg)),
        ('word slots + today\'s keys, complete', lambda c: (min(slots_flow(c, cfg)[0], today(c)[0]), 0)),
        ('word edit, no network + today\'s keys (control)', lambda c: (min(control_flow(c)[0], today(c)[0]), 0)),
        ('today, pick only: 1-3, never retype', today_pick),
        ('word slots, x only, never type (any slot)', lambda c: slots_flow(c, cfg, 'all', 'none')),
        ('word slots, tab-only: x in flagged slots, never type', lambda c: slots_flow(c, cfg, 'flag', 'none')),
        ('word slots, tab-only: x or type in flagged slots', lambda c: slots_flow(c, cfg, 'flag', 'flag')),
    ]
    res = {}
    for name, f in flows:
        r = np.array([f(c) for c in B], float); res[name] = r
    base = res['today, complete: 1-3, else retype the sentence']
    out(f'{"flow":52s} {"keys":>6} {"keys per correct word":>26} {"word errors left %":>24}   keys per reference word against today complete (paired)')
    for name, _ in flows:
        r = res[name]; k, e = r[:, 0], r[:, 1]
        ok = np.maximum(nw - e, 0)
        lo, hi = boot_ratio(k, ok, scale=1.0); el, eh = boot_ratio(e, nw)
        d = boot_diff(k, base[:, 0], nw, scale=1.0)
        out(f'{name:52s} {int(k.sum()):6d} {k.sum() / ok.sum():8.3f} [{lo:.3f}, {hi:.3f}] {e.sum() / nw.sum() * 100:9.2f} [{el:.2f}, {eh:.2f}]   {(k.sum() - base[:, 0].sum()) / nw.sum():+.3f} [{d[0]:+.3f}, {d[1]:+.3f}]')
    a = res['word slots, complete: Tab / x / type the word'][:, 0]; b = res['word edit, no network (control)'][:, 0]
    d = boot_diff(a, b, nw, scale=1.0)
    out(f'word slots against the control (keys per reference word, paired): {(a.sum() - b.sum()) / nw.sum():+.3f} [{d[0]:+.3f}, {d[1]:+.3f}]')
    a = res['word slots + today\'s keys, complete'][:, 0]; b = res['word edit, no network + today\'s keys (control)'][:, 0]
    d = boot_diff(a, b, nw, scale=1.0)
    out(f'the same with today\'s keys in both: {(a.sum() - b.sum()) / nw.sum():+.3f} [{d[0]:+.3f}, {d[1]:+.3f}]')
    a = res['word slots, tab-only: x in flagged slots, never type'][:, 1]; b = res['today, pick only: 1-3, never retype'][:, 1]
    d = boot_diff(a, b, nw)
    out(f'errors left, tab-only x-only against today pick only (points, paired): {(a.sum() - b.sum()) / nw.sum() * 100:+.2f} [{d[0]:+.2f}, {d[1]:+.2f}]')
    a = res['word slots, x only, never type (any slot)'][:, 1]
    d = boot_diff(a, b, nw)
    out(f'errors left, x-only in any slot against today pick only (points, paired): {(a.sum() - b.sum()) / nw.sum() * 100:+.2f} [{d[0]:+.2f}, {d[1]:+.2f}]')

    out('\n-- 3. where the keys of the complete word-slot flow go, split B --')
    det = np.array([slots_flow(c, cfg, detail=True) for c in B], float)
    wrong = [c for c in B if c.texts[0] != c.ref]
    out(f'  moving {int(det[:, 2].sum())} keys, fixing {int(det[:, 0].sum() - det[:, 2].sum())} keys, {int(det[:, 3].sum())} slots changed;'
        f' {det[:, 4].sum() / det[:, 5].sum() * 100:.1f}% of shown slots flagged ({det[:, 4].mean():.2f} per sentence)')
    td = np.array([today(c)[0] for c in B])
    out(f'  today: {int((td == 1).sum())} sentences fixed with one key, {int((td > 1).sum())} retyped; '
        f'word slots cheaper than today in {int((det[:, 0] < td).sum())} sentences, dearer in {int((det[:, 0] > td).sum())}, of {len(wrong)} with a wrong first guess')
    one = np.array([slots_flow(c, cfg, 'all', 'none') for c in B])
    out(f'  sentences made fully right with x alone: {int(((one[:, 1] == 0) & (td > 0)).sum())} of {len(wrong)} (today\'s 1-3: {int((td == 1).sum())})')

    out('\n-- 4. sensitivity on B (not used for any choice): total keys of the complete word-slot flow --')
    for thr in (0.5, 0.8, 0.9, 0.95, 1.01):
        c2 = (cfg[0], cfg[1], cfg[2], thr, cfg[4])
        out(f'  flag below {thr}: {sum(slots_flow(c, c2)[0] for c in B)} keys')
    for m, dp in (('pivot', 10), ('rover', 10), ('pivot', 20), ('rover', 20)):
        c2 = (m, dp, cfg[2], cfg[3], cfg[4])
        out(f'  {m}, depth {dp}: {sum(slots_flow(c, c2)[0] for c in B)} keys')


if __name__ == '__main__':
    main()
