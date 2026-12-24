"""Why do takes run on through rests on webcams? The fresh FOSDEM speakers (6 + 4 near misses), every rest of 1.5 s or more
between two stretches of their own speech: how long, who talks then, and what the lips do at the moments that keep the take
going. No new model; a description.  python eval/r6_activity_ranon.py [sheet]"""
import os, sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import r6_activity_lib as A, r6_activity_events as E, r6_activity_fresh as F
from hush.activity import BS_NAMES, make_activity
OFF, WAIT = 0.0, 0.7


def trace(z):
    """The detector's log-odds at every tick, with the app's logic, and its takes."""
    lm = z['lm'].astype(np.float64); ts = np.arange(len(lm)) / z['fps']; a = make_activity(); n = len(z['y']); p = np.full(n, -9.0); t = 0
    for i in range(len(lm)):
        a.update(None if np.isnan(lm[i, 0, 0]) else lm[i], ts[i]); k = min(n, int(ts[i] * 25 + 1e-6) + 1); p[t:k] = a.logit; t = max(t, k)
    return p, E.takes(make_activity(), lm, ts, z['bs27'])


def rests():
    names = None; out = []
    for z in [z for z in F.people() if z['near']]:
        raw = np.load(f"{A.OUT}/fosdem/{z['key']}.npz"); ix = [raw['names'].tolist().index(b) for b in BS_NAMES]; bs = raw['bs'][:, ix].astype(np.float32); p, tk = trace(z); n = len(p); g = np.arange(n) / 25; fr = np.minimum((g * z['fps']).round().astype(int), len(bs) - 1); B = bs[fr]
        lm = z['lm'][fr].astype(np.float64); w = np.linalg.norm(lm[:, 54] - lm[:, 48], axis=1); face = np.isfinite(w); opening = np.linalg.norm(lm[:, 66] - lm[:, 62], axis=1) / w; nose = np.r_[0, np.linalg.norm(np.diff(lm[:, 33], axis=0), axis=1)] / np.nanmedian(w)
        smile = B[:, [BS_NAMES.index('mouthSmileLeft'), BS_NAMES.index('mouthSmileRight')]].mean(1); sp = np.zeros(n, bool)
        for a, b, who in z['runs']:
            if who == 1: sp[(g >= a) & (g <= b)] = True
        sp &= face; s = np.flatnonzero(sp)
        for a, b in zip(s[:-1], s[1:]):
            if b - a <= 37: continue
            k = slice(a + 8, b - 7); hot = p[k] > OFF; ended = any(a / 25 < stop <= b / 25 for _, _, stop, _ in tk); covered = any(t0 <= a / 25 and stop >= b / 25 for t0, _, stop, _ in tk)
            if not covered and not ended: ended = True
            quiet = max((len(q) for q in ''.join('x' if h else '.' for h in hot).split('x')), default=0) / 25
            out.append(dict(z=z, a=a, b=b, dur=(b - a) / 25, ended=ended, hot=hot.mean(), quiet=quiet, other=(z['sil'][k] == 2).mean(), unsure=(z['y'][k] < 0).mean(), noface=(~face[k]).mean(),
                            opening=np.nanstd(opening[k][hot]) if hot.sum() > 3 else 0, smile=np.nanmean(smile[k]) - np.nanpercentile(smile, 25), nose=np.nanmedian(nose[k]), p=p[k], speech_open=np.nanstd(opening[sp]), nose_all=np.nanmedian(nose)))
    return out


def why(r):
    """One reason per rest, the first that fits."""
    if r['unsure'] > 0.4: return 'whose voice it is was unclear (the truth may be wrong)'
    if r['dur'] < 2.2 and r['quiet'] < WAIT and r['hot'] < 0.75: return 'short rest: lips move after the last and before the next sound'
    if r['hot'] > 0.75 and r['opening'] > 0.6 * r['speech_open']: return 'lips open and close as in speech all the time'
    if r['smile'] > 0.25: return 'smiling'
    if r['hot'] <= 0.5: return 'mostly still, with small moves under 0.7 s apart'
    return 'other movement'


if __name__ == '__main__':
    R = rests(); X = [r for r in R if not r['ended']]; import collections
    A.log(f'\n== rests of 1.5 s or more, 10 webcam speakers: {len(R)}, a take runs on through {len(X)} (version 2)')
    for lo, hi in ((1.5, 2.2), (2.2, 3.5), (3.5, 99)):
        q = [r for r in R if lo <= r['dur'] < hi]; A.log(f'   {lo}-{hi} s: {len(q)} rests, run on through {sum(not r["ended"] for r in q)} ({100 * np.mean([not r["ended"] for r in q]) if q else 0:.0f}%)')
    for w, c in collections.Counter(why(r) for r in X).most_common(): A.log(f'   {c:3d}  {w}')
    m = lambda k, q: float(np.nanmedian([r[k] for r in q]))
    for name, q in (('run on', X), ('ended', [r for r in R if r['ended']])): A.log(f"   {name:7s} medians: rest {m('dur', q):.1f} s, share of ticks taken for speech {m('hot', q):.2f}, longest quiet stretch {m('quiet', q):.2f} s, opening varies {m('opening', q):.3f} (speech {m('speech_open', q):.3f}), smile {m('smile', q):+.2f}, head movement against usual {np.nanmedian([r['nose'] / r['nose_all'] for r in q]):.2f}, somebody else talks {m('other', q):.2f}")
    A.log('   per speaker, run on / rests: ' + ', '.join(f"{k[:14]} {sum(not r['ended'] for r in R if r['z']['key'] == k)}/{sum(r['z']['key'] == k for r in R)}" for k in sorted({r['z']['key'] for r in R})))
    if 'sheet' in sys.argv:
        import cv2; I = []; rng = np.random.default_rng(0)
        for r in [X[i] for i in rng.choice(len(X), min(16, len(X)), replace=False)]:
            t = np.linspace(r['a'] + 4, r['b'] - 4, 14).astype(int); row = np.hstack([np.asarray(r['z']['crops'][i]) for i in t]); cv2.putText(row, f"{r['z']['key'][:9]} {r['dur']:.1f}s {why(r)[:34]}", (2, 10), 0, .36, 255, 1)
            for j, i in enumerate(t): cv2.putText(row, f"{r['p'][min(max(0, i - r['a'] - 8), len(r['p']) - 1)]:.0f}", (j * 96 + 74, 92), 0, .4, 255, 1)
            I.append(row)
        cv2.imwrite('/tmp/claude-0/s/889264456705/scratchpad/ranon.png', np.vstack(I))
    # Is it really a rest? Any voice then (whoever's), and do these lips move in step with it?
    for r in R:
        z = r['z']; g = np.arange(r['a'] + 8, r['b'] - 7) / 25; v = np.zeros(len(g), int)
        for a, b, who in z['runs']: v[(g >= a) & (g <= b)] = 3 if who == -1 else int(who)
        r['voice_unclear'], r['voice_other'], r['no_voice'] = (v == 3).mean(), (v == 2).mean(), (v == 0).mean()
    def step(q):
        """Lip movement against loudness inside these rests, against the same with the sound moved by 1 s."""
        c = {0: [], 25: []}
        for r in q:
            z = r['z']; x = z.setdefault('loud', None)
            if x is None:
                s = np.fromfile(f"{A.OUT}/fosdem/{z['key']}.s16", np.int16).astype(np.float32) / 32768; x = z['loud'] = np.log(np.add.reduceat(s ** 2, np.arange(0, len(s), 640)) + 1e-6)
                lm = z['lm'][np.minimum((np.arange(len(z['y'])) / 25 * z['fps']).round().astype(int), len(z['lm']) - 1)]; z['open'] = np.linalg.norm(lm[:, 66] - lm[:, 62], axis=1) / np.linalg.norm(lm[:, 54] - lm[:, 48], axis=1); z['late'] = int(round(z['lag'][0] * 25))
            i = np.arange(r['a'] + 8, r['b'] - 7); o = z['open'][i]
            for d in c:
                j = (i + z['late'] + d); ok = (j >= 0) & (j < len(x)) & np.isfinite(o)
                if ok.sum() > 15 and np.std(o[ok]) > 0 and np.std(x[j[ok]]) > 0: c[d].append(np.corrcoef(o[ok], x[j[ok]])[0, 1])
        return c
    for name, q in (('run on', X), ('ended', [r for r in R if r['ended']])):
        c = step(q); d = np.array(c[0]).mean() - np.array(c[25]).mean() if c[0] else 0; f = lambda k: np.mean([r[k] for r in q])
        A.log(f"   {name:7s} during the rest: a voice of unclear owner {f('voice_unclear'):.2f}, somebody else's {f('voice_other'):.2f}, none {f('no_voice'):.2f} of the time; lips against loudness r = {np.mean(c[0]):+.2f}, with the sound moved 1 s {np.mean(c[25]):+.2f} ({len(c[0])} rests)")
    q = [r for r in R if r['voice_unclear'] < 0.1]
    A.log(f"   without the rests that hold a voice of unclear owner: run on through {sum(not r['ended'] for r in q)} of {len(q)} ({100 * np.mean([not r['ended'] for r in q]):.0f}%); of those with somebody else clearly talking {sum(not r['ended'] for r in q if r['voice_other'] > .3)} of {sum(r['voice_other'] > .3 for r in q)}, of silent ones {sum(not r['ended'] for r in q if r['voice_other'] <= .3)} of {sum(r['voice_other'] <= .3 for r in q)}")
    A.log('   run on in silence, lengths: ' + ' '.join(f"{r['dur']:.1f}" for r in sorted((r for r in q if not r['ended'] and r['voice_other'] <= .3), key=lambda r: r['dur'])))
