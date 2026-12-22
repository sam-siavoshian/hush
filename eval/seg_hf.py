"""Hands-free: one take per sentence? hush/segmenter.py (MouthActivity) decides where a take ends.

For some speakers the resting lips' landmark jitter stays above the stop threshold, so a take runs on into the next
sentence (CREMA-D speaker 1005 in the app: 12 sentences in 6 takes, one of them 30 s long). This measures how many
sentences come out as a take of their own, for today's rule and for candidates, and reads the takes.

Continuous video, 15 CREMA-D speakers x 12 sentences, landmarks as cached by eval/bound_prep.py:
  paused   every rest lengthened to at least 1.6 s after the sound by playing the take's last rest frames back and
           forth (bound_lib.cremad_stream; the set eval/bound_hf.py used)
  still    the same, but the frames played back and forth are the stillest of the rest, wherever they are (in
           some takes the speaker still moves on the last frames, and a loop of those is movement, not rest)
  natural  as recorded: a median 1.2 s between two sentences' sounds, too short for a 0.8 s wait to end a take
Candidates are chosen on the tune half of the speakers (1st, 3rd, ..) and reported on the test half. MEAD takes
(large faces) are used as in bound_hf.py: how often a take would end in mid-sentence.

A sentence has "its own take" if exactly one take holds at least half of it and that take holds no other sentence.

  python eval/seg_hf.py grid       # stop-rule candidates on the tune half (no lip-reading)
  python eval/seg_hf.py starts     # the start threshold, once takes end
  python eval/seg_hf.py bounds     # before / after on both halves, per speaker
  python eval/seg_hf.py run        # read the takes (resumable; flock /home/user/data/locks/heavy.lock)
  python eval/seg_hf.py report
Output: eval/seg_results.log
"""
import sys, os, time, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import bound_lib as L
from eval.bound_hf import speakers, match
from eval.seg_pause import log

REST = 1.6


class Variant:
    """MouthActivity with the candidates as options (defaults: the rule before this experiment).
    w: landmarks averaged over w frames before the frame-to-frame difference (smoothing). off_ratio: stop threshold
    as a share of the start threshold. off_px: movement under this many pixels a frame is not movement (what
    shipped, as hush.segmenter.NOISE_PX). stop_q/stop_win: a take goes on while the stop_q-th percentile of the
    movement of the last stop_win seconds is above the stop threshold. floor_k/floor_q: stop threshold at least
    floor_k times the floor_q-th percentile of the last 6 s of movement (a noise floor that keeps learning
    during a take; the built-in one only learns between takes, and never when a take does not end)."""

    def __init__(self, start_min=0.010, start_ratio=4.0, stop_after_s=0.8, min_len_s=0.5, smooth=5, w=1,
                 off_ratio=0.5, off_px=None, stop_q=None, stop_win=0.4, floor_k=None, floor_q=20, fps=30.0):
        self.hist = collections.deque(maxlen=smooth); self.pts = collections.deque(maxlen=w + 1)
        self.long = collections.deque(maxlen=int(6 * fps)); self.short = collections.deque(maxlen=max(1, int(stop_win * fps)))
        self.floor = None; self.width = None
        self.active = False; self.t_start = 0.0; self.t_last_active = 0.0
        self.c = dict(start_min=start_min, start_ratio=start_ratio, stop_after_s=stop_after_s, min_len_s=min_len_s, w=w,
                      off_ratio=off_ratio, off_px=off_px, stop_q=stop_q, floor_k=floor_k, floor_q=floor_q)

    prev = property(lambda self: None, lambda self, v: self.pts.clear())   # bound_lib.feed hides a join this way

    def update(self, lm68, t):
        c = self.c
        if lm68 is None:
            motion = 0.0; self.pts.clear()
        else:
            w = np.linalg.norm(lm68[54] - lm68[48]) + 1e-6
            self.width = w if self.width is None else 0.95 * self.width + 0.05 * w
            self.pts.append(np.r_[((lm68[48:68] - lm68[48:68].mean(0)) / w).ravel(), np.linalg.norm(lm68[66] - lm68[62]) / w])
            motion = 0.0
            if len(self.pts) == c['w'] + 1:
                p = list(self.pts); d = np.abs(np.mean(p[1:], 0) - np.mean(p[:-1], 0))
                motion = float(d[:-1].mean() + 0.5 * d[-1])
        self.hist.append(motion)
        e = float(np.mean(self.hist)); self.long.append(e); self.short.append(e)
        if self.floor is None:
            self.floor = e
        if not self.active:
            self.floor = 0.98 * self.floor + 0.02 * min(e, self.floor * 3 + 1e-4)
        thr_on = max(c['start_min'], c['start_ratio'] * self.floor)
        thr_off = c['off_ratio'] * thr_on
        if c['floor_k'] is not None and len(self.long) >= 30:
            thr_off = max(thr_off, min(thr_on, c['floor_k'] * float(np.percentile(self.long, c['floor_q']))))
        if c['off_px'] is not None and self.width:
            thr_off = max(thr_off, min(thr_on, c['off_px'] / self.width))
        if not self.active:
            if e > thr_on and len(self.hist) == self.hist.maxlen:
                self.active, self.t_start, self.t_last_active = True, t, t
                return 'start'
        else:
            if (np.percentile(self.short, c['stop_q']) if c['stop_q'] is not None else e) > thr_off:
                self.t_last_active = t
            elif t - self.t_last_active > c['stop_after_s']:
                self.active = False
                return 'stop' if self.t_last_active - self.t_start >= c['min_len_s'] else 'discard'
        return None


def segmenter(name):
    """'before': the rule until this experiment. Anything else: hush/segmenter.py as it is now."""
    from hush.segmenter import MouthActivity
    return MouthActivity(noise_px=0.0, start_ratio=4.0) if name == 'before' else MouthActivity()


# ---------------------------------------------------------------- streams
def still_stream(speaker, rest_s=REST, frames=True):
    """bound_lib.cremad_stream, except that the rest is lengthened at its stillest stretch of 3-10 frames (anywhere
    from 0.3 s after the sound on), played back and forth there, and the take then goes on to its end."""
    from hush.quality import lip_motion
    al = L.align(); s = L.Stream()
    for k, ref in L.cremad_clips():
        if k[:4] != speaker or not os.path.exists(f'{L.TAKES}/{k}.npz'):
            continue
        z = L.load_take(k); fps = float(z['fps']); patch, lm = z['patch'], z['lm']
        n = len(patch); off = al[k]['off']
        if n / fps - off < rest_s:
            mot = lip_motion([None if np.isnan(l).any() else l for l in lm])
            lo = min(int(np.ceil((off + 0.3) * fps)), n - 3)
            _, a, b = min((round(float(mot[a + 1:a + kk].mean()), 4), a, a + kk - 1) for kk in range(3, 11) for a in range(lo, n - kk + 1))
            need = int(np.ceil((rest_s - (n / fps - off)) * fps))
            period = list(range(b - 1, a - 1, -1)) + list(range(a + 1, b + 1))
            order = list(range(b + 1)) + period * int(np.ceil(need / len(period))) + list(range(b + 1, n))
            patch, lm = patch[order], lm[order]
        s.add(patch if frames else np.zeros((len(lm), 1, 1), np.uint8), lm, fps, k, ref, al[k]['on'], off)
    return s.done()


_STREAMS = {}


def stream_of(sp, kind):
    if (sp, kind) not in _STREAMS:
        _STREAMS[(sp, kind)] = still_stream(sp) if kind == 'still' else L.cremad_stream(sp, REST if kind == 'paused' else None)
    return _STREAMS[(sp, kind)]


# ---------------------------------------------------------------- take counts
def count(kind, sps, make):
    """-> dict of totals, and per sentence whether it has its own take."""
    o = dict(n=0, takes=0, merged=0, missed=0, spurious=0, late=0, early=0, wait=[], longest=0.0, own=[])
    for sp in sps:
        s = stream_of(sp, kind)
        kept = [g for g in L.handsfree_segments(s, make(), tail_s=0.3) if not g['dropped']]
        by_sent, by_seg = match(s, kept)
        o['n'] += len(s.sents); o['takes'] += len(kept)
        o['spurious'] += sum(1 for x in by_seg if not x); o['merged'] += sum(1 for x in by_seg if len(x) > 1)
        for j, (se, hit) in enumerate(zip(s.sents, by_sent)):
            o['own'].append(int(len(hit) == 1 and len(by_seg[hit[0]]) == 1))
            if not hit:
                o['missed'] += 1; continue
            g = kept[hit[0]]
            if by_seg[hit[0]][0] == j:      # a take that starts under 0.1 s before the sound, or ends under 0.1 s after
                o['late'] += s.ts[g['i0']] > se['on'] - 0.1
            g = kept[hit[-1]]
            if by_seg[hit[-1]][-1] == j:
                o['early'] += s.ts[g['i1']] < se['off'] + 0.1; o['wait'].append(g['t_stop'] - se['off'])
        o['longest'] = max([o['longest']] + [float(s.ts[g['i1']] - s.ts[g['i0']]) for g in kept])
    return o


def fmt(o):
    return (f"own take {sum(o['own']):3d}/{o['n']} ({100 * np.mean(o['own']):4.1f}%)  takes {o['takes']:3d}  holding 2+ {o['merged']:2d}  missed {o['missed']}  "
            f"no sentence {o['spurious']}  late start {o['late']}  early end {o['early']}  wait {np.median(o['wait']):.2f} s  longest {o['longest']:4.1f} s")


def own_ci(a, b, n_boot=10000, seed=0):
    a, b = np.array(a), np.array(b); idx = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    d = (b[idx].mean(1) - a[idx].mean(1)) * 100
    return f'{(b.mean() - a.mean()) * 100:+5.1f} points [{np.percentile(d, 2.5):+5.1f}, {np.percentile(d, 97.5):+5.1f}]'


_MEAD = None


def mead_mid(make):
    """MEAD tune and test takes (150 each): how many would end before the sentence is over (bound_hf.pauses)."""
    global _MEAD
    if _MEAD is None:
        _MEAD = [[L.unit(k, r, context=False) for k, r in L.mead_clips(part) if os.path.exists(f'{L.TAKES}/{k}.npz')] for part in ('tune', 'test')]
    out = []
    for ss in _MEAD:
        out.append(sum(any(g['t_active'] < s.sents[0]['off'] - 0.3 and g['t_stop'] < s.ts[-1] for g in L.handsfree_segments(s, make()))
                       for s in ss))
    return out


def grid():
    sps = speakers()[0::2]
    cands = [('before', {})]
    cands += [(f'stop threshold {r} x start', dict(off_ratio=r)) for r in (0.7, 1.0)]
    cands += [(f'smoothed over {w} frames, stop {r} x start', dict(w=w, off_ratio=r)) for w in (2, 3) for r in (0.5, 1.0)]
    cands += [(f'movement mean over {m} frames, stop {r} x start', dict(smooth=m, off_ratio=r)) for m in (9, 15) for r in (0.5, 1.0)]
    cands += [(f'percentile {q} of the last {w} s, stop {r} x start', dict(stop_q=q, stop_win=w, off_ratio=r))
              for q, w in ((50, 0.4), (70, 0.8), (30, 0.8)) for r in (0.5, 1.0)]
    cands += [(f'noise floor learned during takes x {k}', dict(floor_k=k)) for k in (1.3, 2.0)]
    cands += [(f'under {p} pixels is not movement', dict(off_px=p)) for p in (0.2, 0.3, 0.4, 0.5, 0.8)]
    cands += [(f'under 0.4 pixels, smoothed over 3 frames', dict(off_px=0.4, w=3)), ('under 0.4 pixels, wait 0.6 s', dict(off_px=0.4, stop_after_s=0.6))]
    log(f'\n== hands-free stop rules, tune half ({len(sps)} speakers, {12 * len(sps)} sentences): sentences with a take of their own on the '
        f'paused / still / natural streams; early ends and late starts (paused); MEAD takes ended in mid-sentence (of 150 tune, 150 test)')
    for name, cfg in cands:
        make = lambda: Variant(**cfg)
        p, st, na = (count(k, sps, make) for k in ('paused', 'still', 'natural'))
        log(f"   {name:52s} {sum(p['own']):2d} / {sum(st['own']):2d} / {sum(na['own']):2d}   early {p['early']} late {p['late']} missed {p['missed']}   "
            f"wait {np.median(p['wait']):.2f} s   MEAD {mead_mid(make)}")


def starts():
    """The start threshold as a multiple of the resting movement learned between takes, with the new stop rule.
    The tune half has no speaker whom this touches, so it is shown, and was chosen, on all 15."""
    sps = speakers()
    log(f'\n== start threshold = max(0.010, k x resting movement), with the new stop rule, all 15 speakers (180 sentences): '
        f'paused / still / natural streams')
    for k in (4.0, 3.0, 2.5, 2.0, 1.5):
        make = lambda: Variant(off_px=0.4, start_ratio=k)
        o = [count(kind, sps, make) for kind in ('paused', 'still', 'natural')]
        f = lambda key: ' / '.join(str(sum(x[key]) if key == 'own' else x[key]) for x in o)
        log(f"   k = {k}: own take {f('own')}   never started {f('missed')}   takes with no sentence {f('spurious')}   "
            f"late starts {f('late')}   MEAD mid-sentence {mead_mid(make)}")


def bounds():
    sp_all = speakers()
    for kind in ('paused', 'still', 'natural'):
        for label, sps in (('tune half', sp_all[0::2]), ('test half', sp_all[1::2]), ('all 15 speakers', sp_all)):
            a, b = (count(kind, sps, lambda: segmenter(n)) for n in ('before', 'new'))
            log(f'\n== hands-free takes on the {kind} streams, {label}')
            log(f'   before: {fmt(a)}'); log(f'   after:  {fmt(b)}')
            log(f'   sentences with a take of their own, after against before: {own_ci(a["own"], b["own"])}')
        for sp in sp_all:
            a, b = (count(kind, [sp], lambda: segmenter(n)) for n in ('before', 'new'))
            log(f"   {sp}: own take {sum(a['own']):2d} -> {sum(b['own']):2d} of 12; takes {a['takes']:2d} -> {b['takes']:2d}; longest {a['longest']:4.1f} -> {b['longest']:4.1f} s")
    log(f"\n   MEAD takes ended in mid-sentence (of 150 tune, 150 test): before {mead_mid(lambda: segmenter('before'))}, after {mead_mid(lambda: segmenter('new'))}")


# ---------------------------------------------------------------- reading
CONDS = ('before', 'before+spans', 'new+spans')   # segmenter, and how a take over 6 s is cut (old cuts / read_spans)


def run():
    from hush import quality
    res = L.Results('seghf'); rec = None
    for sp in speakers():
        if all(res.has(sp, c) for c in CONDS):
            continue
        s = stream_of(sp, 'paused'); cache = {}
        for cond in CONDS:
            if res.has(sp, cond):
                continue
            if rec is None:
                rec = L.make_rec(threads=3)
            segs = [g for g in L.handsfree_segments(s, segmenter(cond.split('+')[0]), tail_s=0.3) if not g['dropped']]
            orig = quality.read_spans
            if not cond.endswith('spans'):   # the cuts before this experiment
                quality.read_spans = lambda lms: (lambda c: list(zip([0] + c, c + [len(lms)])))(quality.split_points(lms))
            try:
                out = []
                for g in segs:
                    key = (g['i0'], g['i1'], cond.endswith('spans'))
                    whole = (g['i0'], g['i1'])   # a take that is not cut reads the same either way
                    if key not in cache and whole not in cache:
                        r = L.read_take(rec, s, np.arange(g['i0'], g['i1'] + 1))
                        cache[key] = r
                        if r['pieces'] == 1 and r['T'] <= 150:
                            cache[whole] = r
                    r = dict(cache.get(key) or cache[whole], t0=round(float(s.ts[g['i0']]), 3), t1=round(float(s.ts[g['i1']]), 3), t_stop=round(g['t_stop'], 3))
                    out.append(r)
            finally:
                quality.read_spans = orig
            refs = [se['ref'] for se in s.sents]
            err = L.sentence_errors(refs, [r['hyp'] for r in out])
            res.put(sp, cond, takes=out, err=err, nw=[len(r.split()) for r in refs])
            print(sp, cond, sum(err), ' / '.join(r['hyp'] for r in out)[:160], flush=True)


def report():
    from hush import quality
    res = L.Results('seghf'); sp_all = speakers()
    for label, sps in (('tune half', sp_all[0::2]), ('test half', sp_all[1::2]), ('all 15 speakers', sp_all)):
        if not all(res.has(x, c) for x in sps for c in CONDS):
            continue
        rows = {c: [dict(err=e, nw=n) for x in sps for e, n in zip(res.get(x, c)['err'], res.get(x, c)['nw'])] for c in CONDS}
        log(f'\n== hands-free on the paused CREMA-D streams, read with the two models, {label}: {len(rows[CONDS[0]])} sentences')
        for c, what in zip(CONDS, ('stop rule and cuts as before        ', 'stop rule as before, pauses not read', 'new stop rule, pauses not read      ')):
            tk = [t for x in sps for t in res.get(x, c)['takes']]
            fr, sec = sum(t['read'] for t in tk), sum(t['sec'] for t in tk)
            log(f'   {what} {L.wer(rows[c]):5.1f}% of words wrong; {len(tk)} takes, {sum(t["conf"] < quality.LOW_CONF for t in tk)} "Not sure", '
                f'{sum(t["T"] > 150 for t in tk)} over 6 s, longest {max(t["T"] for t in tk) / 25:.1f} s; {fr} frames read in {sec:.0f} s; '
                f'reading a take: median {np.median([t["sec"] for t in tk]):.2f} s, longest {max(t["sec"] for t in tk):.1f} s')
        log(f'   pauses not read against before:            {L.fmt_paired(rows[CONDS[0]], rows[CONDS[1]])}')
        log(f'   new stop rule against old (pauses not read): {L.fmt_paired(rows[CONDS[1]], rows[CONDS[2]])}')
        log(f'   both against before:                        {L.fmt_paired(rows[CONDS[0]], rows[CONDS[2]])}')


if __name__ == '__main__':
    dict(grid=grid, starts=starts, bounds=bounds, run=run, report=report)[sys.argv[1]]()
