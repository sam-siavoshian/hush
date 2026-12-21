"""Question 1: how does the word error rate change when a clip starts or ends N frames early or late?

One side is moved, the other stays 8 frames (0.32 s) outside the sentence. N is counted in 25 fps frames from the
audio onset (start) or offset (end) of the sentence: N > 0 adds real video outside the sentence (the speaker at
rest), N < 0 cuts into the first or last word. A condition is skipped for a clip when the real rest video on
that side is shorter than N frames (it would run into the neighbouring sentence). MEAD takes have little rest
video (bound_lib), so their baseline is "up to 8 frames, as much as there is" on both sides.

  python eval/bound_sens.py run cremad|mead_test|mead_tune [N ...]    # resumable; default N: the whole grid
  python eval/bound_sens.py report
  python eval/bound_sens.py pick       # would reading several cuts and keeping the most confident help?
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import bound_lib as L

GRID = (-15, -10, -6, -3, 0, 3, 6, 8, 10, 15, 20, 25)
OTHER = 8


def span(s, side, n):
    """(t0, t1) for moving `side` by n frames, or None when there is not that much real rest video."""
    se = s.sents[0]; F = L.FRAME; tol = 0.5 / 30
    lo, hi = max(se['on'] - OTHER * F, se['on'] - s.rest_before), min(se['off'] + OTHER * F, se['off'] + s.rest_after)
    if n == OTHER and se['key'][0] in 'MW':
        return lo, hi     # MEAD baseline: up to 8 frames, as much real rest video as there is (often less)
    if side == 'S':
        if n > 0 and n * F > s.rest_before + tol:
            return None
        return se['on'] - n * F, hi
    if n > 0 and n * F > s.rest_after + tol:
        return None
    return lo, se['off'] + n * F


def clips(which):
    if which == 'cremad':
        return L.balanced(L.cremad_clips())
    return L.balanced(L.mead_clips(which.split('_')[1]))


def run(which, grid=GRID, limit=None):
    res = L.Results('sens'); rec = None
    todo = [c for c in clips(which) if os.path.exists(f'{L.TAKES}/{c[0]}.npz')][:limit]
    for i, (key, ref) in enumerate(todo):
        conds = [('S', OTHER)] + [(sd, n) for sd in 'SE' for n in grid if n != OTHER]
        if all(res.has(key, f'{sd}{n}') for sd, n in conds):
            continue
        s = L.unit(key, ref)
        for sd, n in conds:
            c = f'{sd}{n}'
            if res.has(key, c):
                continue
            sp = span(s, sd, n)
            if sp is None:
                res.put(key, c, skip=1); continue
            if rec is None:
                rec = L.make_rec(threads=1)
            r = L.decode(rec, s.cut(*sp), ref)
            res.put(key, c, **r)
        b = res.get(key, f'S{OTHER}')
        print(i, len(todo), key, 'base:', b.get('hyp'), '|', ref, flush=True)


def report():
    res = L.Results('sens')
    for name, cl in (('CREMA-D (180 takes, 15 speakers)', L.cremad_clips()), ('MEAD test (150 takes, 3 actors)', L.mead_clips('test')),
                     ('MEAD tune (150 takes, 3 actors)', L.mead_clips('tune'))):
        keys = [k for k, _ in cl if res.has(k, f'S{OTHER}') and not res.get(k, f'S{OTHER}').get('skip')]
        if not keys:
            continue
        base_all = wer([res.get(k, f'S{OTHER}') for k in keys])
        L.log(f'\n== sensitivity, {name}: {len(keys)} clips with both sides {OTHER} frames outside the sentence: {base_all:.1f}% of words wrong')
        for sd, label in (('S', 'start'), ('E', 'end')):
            L.log(f'  {label} moved by N frames (the other side stays at +{OTHER}); change against N=+{OTHER} on the same clips, 95% paired bootstrap')
            for n in GRID:
                c = f'S{OTHER}' if n == OTHER else f'{sd}{n}'
                ks = [k for k in keys if res.has(k, c) and not res.get(k, c).get('skip')]
                if len(ks) < 20:
                    continue
                a = [res.get(k, f'S{OTHER}') for k in ks]; b = [res.get(k, c) for k in ks]
                L.log(f'    N={n:+3d}  n={len(ks):3d}  {L.fmt_paired(a, b)}   (those clips at +{OTHER}: {wer(a):.1f}%)')


def wer(rows):
    return L.wer(rows)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        # optional: only some N, e.g.  run cremad -10 -3 0 3 25   (the +8 baseline is always read)
        # --first=K: only the first K clips of the balanced order
        lim = [int(x[8:]) for x in sys.argv if x.startswith('--first=')]
        run(sys.argv[2], tuple(int(x) for x in sys.argv[3:] if not x.startswith('--')) or GRID, lim[0] if lim else None)
    elif sys.argv[1] == 'report':
        report()


def pick():
    """Fix idea 'read a few boundary variants and keep the most confident': simulated on the takes read above.
    For each clip, among several cuts of one side, keep the reading with the highest confidence (the app's
    measure, hush.quality.confidence) and compare with always using one cut. Costs one more reading per variant."""
    res = L.Results('sens')
    keys = [k for k, _ in L.cremad_clips()]
    for label, variants, ref in (('start at +3 / +8 / +15 frames', ('S3', 'S8', 'S15'), 'S8'),
                                 ('start at +0 / +8 frames (press on the sound: is a tighter cut ever better?)', ('S0', 'S8'), 'S8'),
                                 ('end at +0 / +3 / +8 frames', ('E0', 'E3', 'S8'), 'S8'),
                                 ('end at +8 / +15 / +25 frames', ('S8', 'E15', 'E25'), 'S8'),
                                 ('start at +8 / +15 / +25 frames', ('S8', 'S15', 'S25'), 'S25')):
        ks = [k for k in keys if all(res.has(k, c) and not res.get(k, c).get('skip') for c in variants + (ref,))]
        if len(ks) < 20:
            continue
        a = [res.get(k, ref) for k in ks]
        b = [max((res.get(k, c) for c in variants), key=lambda r: r['conf']) for k in ks]
        o = [min((res.get(k, c) for c in variants), key=lambda r: r['err']) for k in ks]
        L.log(f'   most confident of: {label}  n={len(ks)}  against always {ref}: {L.fmt_paired(a, b)}   (best possible pick: {L.wer(o):.1f}%)')


if __name__ == '__main__' and sys.argv[1] == 'pick':
    L.log('\n== reading several cuts and keeping the most confident (CREMA-D)')
    pick()
