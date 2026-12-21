"""Question 2a: push-to-talk. The app keeps the 9 camera frames before the key press and stops at the release.
Here the key is pressed dp seconds after the sentence's audio onset and released dr seconds after its offset
(negative: early), and the take is cut exactly as hush/app.py would cut it, with a pre-roll of `pre` camera
frames and a post-roll of `post` camera frames recorded after the release (30 fps: 3 frames = 0.1 s of waiting).

Timing models (there is no measurement of how people really press; these are assumptions, stated as such):
  ontime   dp = 0,      dr = 0
  sloppy   dp = +0.15,  dr = -0.15
  late     dp = +0.30,  dr = -0.30
  careful  dp = -0.20,  dr = +0.20
  rand     per clip: dp ~ N(+0.10, 0.12), dr ~ N(-0.10, 0.12)  (fixed seed per clip)
Post-roll 'A<max>': adaptive, keep recording after the release only while the lips still move (MouthActivity),
at least 2 and at most <max> frames.

  python eval/bound_ptt.py run cremad|mead_tune|mead_test [conds...]
  python eval/bound_ptt.py report
"""
import sys, os, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import bound_lib as L

SCEN = dict(ontime=(0.0, 0.0), sloppy=(0.15, -0.15), late=(0.30, -0.30), careful=(-0.20, 0.20))
DEFAULT = ['rand/9/0', 'rand/9/4', 'rand/9/7', 'rand/9/10', 'rand/9/A10', 'late/9/0', 'late/9/7', 'ontime/9/0', 'ontime/9/7',
           'sloppy/9/0', 'sloppy/9/7', 'rand/15/0', 'rand/15/7']


def timing(key, scen):
    if scen in SCEN:
        return SCEN[scen]
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    return float(rng.normal(0.10, 0.12)), float(rng.normal(-0.10, 0.12))


def moving_after(s):
    """Per camera frame: seconds since the lips last moved, from the app's own MouthActivity (None while idle)."""
    from hush.segmenter import MouthActivity
    act = MouthActivity(); out = []
    for i in range(len(s.ts)):
        t = float(s.ts[i]); L.feed(act, s, i)
        out.append(t - act.t_last_active if act.active else None)
    return out


def take(s, key, cond, still=None):
    """-> (camera frame indices, post-roll frames actually recorded, clipped?)"""
    scen, pre, post = cond.split('/')
    dp, dr = timing(key, scen); se = s.sents[0]; pre = int(pre)
    press, release = se['on'] + dp, se['off'] + dr
    release = max(release, press + 0.3)
    ip = int(np.searchsorted(s.ts, press + 1e-6) - 1); ir = int(np.searchsorted(s.ts, release + 1e-6) - 1)
    if post.startswith('A'):
        mx = int(post[1:]); still = still if still is not None else moving_after(s); p = 0
        while p < mx and ir + p + 1 < len(s.ts):
            p += 1
            g = still[ir + p]
            if p >= 2 and (g is None or g >= 0.099):
                break
        post = p
    else:
        post = int(post)
    i0, i1 = ip - pre + 1, ir + post
    # only real rest video: not into the neighbouring sentence
    lo = int(np.searchsorted(s.ts, se['on'] - s.rest_before - 1e-6)); hi = int(np.searchsorted(s.ts, se['off'] + s.rest_after + 1e-6) - 1)
    clipped = i0 < lo or i1 > hi
    i0, i1 = max(i0, lo, 0), min(i1, hi, len(s.ts) - 1)
    return np.arange(i0, i1 + 1), post, clipped


def clips(which):
    return L.balanced(L.cremad_clips() if which == 'cremad' else L.mead_clips(which.split('_')[1]))


def run(which, conds, limit=None):
    res = L.Results('ptt'); rec = None
    todo = [c for c in clips(which) if os.path.exists(f'{L.TAKES}/{c[0]}.npz')][:limit]
    for i, (key, ref) in enumerate(todo):
        if all(res.has(key, c) for c in conds):
            continue
        s = L.unit(key, ref); still = moving_after(s) if any('/A' in c for c in conds) else None
        for c in conds:
            if res.has(key, c):
                continue
            idx, post, clipped = take(s, key, c, still)
            if rec is None:
                rec = L.make_rec(threads=1)
            r = L.decode(rec, L.crops_of(s, idx), ref)
            res.put(key, c, post=post, clipped=int(clipped), **r)
        print(i, len(todo), key, ' | '.join(f"{c}: {res.get(key, c)['err']}" for c in conds[:4]), flush=True)


def compare(pairs):
    """Direct comparisons between two settings on the clips that have both, per half."""
    res = L.Results('ptt')
    L.log('\n== push-to-talk, CREMA-D: one setting against another on the same clips (timing/pre-roll/post-roll)')
    for a, b in pairs:
        for h in ('tune', 'test'):
            ks = [k for k, _ in L.cremad_clips() if L.half(k) == h and res.has(k, a) and res.has(k, b)]
            if len(ks) >= 20:
                A = [res.get(k, a) for k in ks]; B = [res.get(k, b) for k in ks]
                L.log(f'   {a:>10} -> {b:<11} {h} half n={len(ks):3d}  {L.wer(A):5.1f}% -> {L.fmt_paired(A, B)}   frames {np.mean([r["T"] for r in A]):.0f} -> {np.mean([r["T"] for r in B]):.0f}')


def report():
    res = L.Results('ptt')
    conds = sorted({c for _, c in res.d}, key=lambda c: (c.split('/')[0], int(c.split('/')[1]), c.split('/')[2].zfill(4)))
    sets = [('CREMA-D tune half (speakers 1, 3, ..)', [k for k, _ in L.cremad_clips() if L.half(k) == 'tune']),
            ('CREMA-D test half', [k for k, _ in L.cremad_clips() if L.half(k) == 'test']),
            ('MEAD tune', [k for k, _ in L.mead_clips('tune')]), ('MEAD test', [k for k, _ in L.mead_clips('test')])]
    sets.append(('ALL tune', sets[0][1] + sets[2][1])); sets.append(('ALL test', sets[1][1] + sets[3][1]))
    for name, keys in sets:
        L.log(f'\n== push-to-talk, {name}')
        for scen in ('rand', 'ontime', 'careful', 'sloppy', 'late'):
            base = f'{scen}/9/0'
            ks = [k for k in keys if res.has(k, base)]
            if len(ks) < 20:
                continue
            a = [res.get(k, base) for k in ks]
            L.log(f'  timing {scen}: today (pre-roll 9, no post-roll) {L.wer(a):.1f}% of words wrong, n={len(ks)}')
            for c in conds:
                if c.split('/')[0] != scen or c == base:
                    continue
                k2 = [k for k in ks if res.has(k, c)]
                if len(k2) < 20:
                    continue
                a2 = [res.get(k, base) for k in k2]; b = [res.get(k, c) for k in k2]
                post = np.mean([r['post'] for r in b]); clip = np.mean([r['clipped'] for r in b])
                L.log(f'    pre {c.split("/")[1]:>2} post {c.split("/")[2]:>3}  n={len(k2):3d}  {L.wer(a2):5.1f}% -> {L.fmt_paired(a2, b)}   wait +{post / 30:.2f} s'
                      + (f'  ({clip:.0%} of takes shortened: no more real video)' if clip > 0.02 else ''))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        lim = [int(x[8:]) for x in sys.argv if x.startswith('--first=')]   # only the first K clips of the balanced order
        run(sys.argv[2], [x for x in sys.argv[3:] if not x.startswith('--')] or DEFAULT, lim[0] if lim else None)
    else:
        report()
        compare([('rand/9/0', 'rand/9/4'), ('rand/9/4', 'rand/9/7'), ('rand/9/7', 'rand/9/10'), ('rand/9/7', 'rand/9/A10'),
                 ('rand/9/0', 'rand/18/0'), ('rand/9/7', 'rand/18/7')])
