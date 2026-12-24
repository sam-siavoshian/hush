"""Mouth-activity detector, step 4: what the user feels. The app's hands-free logic replayed on continuous video, today's
rule (hush.segmenter.MouthActivity) against the learned detector.

CREMA-D: the streams of eval/seg_hf.py (15 speakers x 12 sentences; paused, still, natural), same counts.
NASA:    interviews of people the detector never saw, real and unedited in time: they talk, pause, and listen to a
         reporter with a face that smiles, nods and licks its lips. Counted against the sound:
   lost     share of the speech (seconds) that is in no take
   false    takes with under 0.2 s of speech of the person in view, per minute in which they do not speak
   cut      takes ended although the person goes on speaking within the wait, per minute of speech
   ran on   rests of 1.5 s or more between two stretches of their speech through which one take ran on, share of such rests
   delay    end of the sound to the end of the take, where at least 2 s of rest follow (median, 90th percentile)

  python eval/r6_activity_events.py tune|test|<..> <model tag> ...
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import r6_activity_lib as A, r6_activity_train as T

PRE, TAIL = 18, 0.3
_W = {}


def weights(tag):
    if tag not in _W:
        import torch
        d = torch.load(f'{A.OUT}/models/{tag}.pt', weights_only=False); _W[tag] = {k: v.numpy() for k, v in d['sd'].items() if 'cnn' not in k and 'drop' not in k}
    return _W[tag]


def maker(name, **kw):
    """'rule' (today's), 'before' (round 4's), or a model tag."""
    if name in ('rule', 'before'):
        from eval.seg_hf import segmenter
        return lambda: segmenter('new' if name == 'rule' else 'before')
    from hush.activity import LearnedActivity
    return lambda: LearnedActivity(weights(name), **kw)


def step(act, lm, t, bs):
    lm = None if lm is None or not np.isfinite(lm[0, 0]) else lm
    return act.update(lm, t, bs) if hasattr(act, 'net') else act.update(lm, t)


def takes(act, lm, ts, bs, tail=TAIL):
    """hush/app.py step() in hands-free mode -> [(first frame time, last frame time, stop time, last active)]"""
    out, on = [], None
    for i in range(len(lm)):
        t = float(ts[i]); ev = step(act, lm[i], t, bs[i])
        if ev == 'start' and on is None: on = float(ts[max(0, i - PRE + 1)])
        elif ev in ('stop', 'discard') and on is not None:
            end = min(t, act.t_last_active + tail)
            if ev == 'stop' and end - on >= 0.6: out.append((on, end, t, act.t_last_active))
            on = None
    if on is not None: out.append((on, float(ts[-1]), float(ts[-1]), act.t_last_active))
    return out


# ---------------------------------------------------------------- NASA
_N = {}


def nasa(part):
    if part not in _N:
        _N[part] = []
        for k in A.keys('nasa', part):
            z = A.load('nasa', k)
            if ((z['y'] == 1).sum() < 250): continue
            z['bs27'] = T.bs_of(z); _N[part].append(z)
    return _N[part]


def nasa_one(z, act):
    lm = z['lm'].astype(np.float64); ts = np.arange(len(lm)) / z['fps']; tk = takes(act, lm, ts, z['bs27'])
    n = len(z['y']); g = np.arange(n) / 25
    known = z['y'] >= 0; face = known | (z['sil'] == 0)
    sp = np.zeros(n, bool)                                     # speech of the person in view, exact in time
    for a, b, w in z['runs']:
        if w == 1: sp[(g >= a) & (g <= b)] = True
    nf = np.isnan(z['lm'][:, 0, 0])[np.minimum((g * z['fps']).round().astype(int), len(lm) - 1)]
    sp &= ~nf; cov = np.zeros(n, bool)
    r = dict(speech=sp.sum() / 25, quiet=((z['y'] == 0)).sum() / 25, takes=len(tk), false=0, cut=0, merged=0, rests=int((np.diff(np.flatnonzero(sp)) > 1.5 * 25).sum()), delay=[])
    for a, b, stop, act_t in tk:
        k = (g >= a) & (g <= b); cov |= k
        if sp[k].sum() < 5:
            if (z['y'][k] == 0).mean() > 0.6: r['false'] += 1
            continue
        s = np.flatnonzero(k & sp); r['merged'] += int((np.diff(s) > 1.5 * 25).sum())
        w = (g > b) & (g <= stop); r['cut'] += bool(sp[w].sum() >= 3)
        e = g[s[-1]]; after = (g > e) & (g < e + 2.0)
        if not sp[after].any() and stop < ts[-1] - 0.1 and (z['y'][after] >= 0).mean() > 0.6: r['delay'].append(stop - e)
    r['lost'] = (sp & ~cov).sum() / 25
    return r


def nasa_score(part, make):
    rs = [nasa_one(z, make()) for z in nasa(part)]
    t = lambda k: sum(r[k] for r in rs); d = [x for r in rs for x in r['delay']]
    return dict(lost=100 * t('lost') / t('speech'), false=t('false') / (t('quiet') / 60), cut=t('cut') / (t('speech') / 60), merged=100 * t('merged') / max(1, t('rests')),
                delay=float(np.median(d)) if d else 9, delay90=float(np.percentile(d, 90)) if d else 9, takes=t('takes'), videos=len(rs), minutes=(t('speech') + t('quiet')) / 60), rs


def nasa_fmt(o):
    return (f"lost {o['lost']:4.1f}%  false {o['false']:.2f}/min  cut {o['cut']:.2f}/min  ran on {o['merged']:4.1f}%  delay {o['delay']:.2f} (90%: {o['delay90']:.2f}) s  "
            f"[{o['takes']} takes, {o['videos']} videos, {o['minutes']:.0f} min]")


# ---------------------------------------------------------------- CREMA-D streams, exactly those of eval/seg_hf.py
_BS = {}


def with_bs(act):
    """bound_lib.feed gives landmarks only; the blendshapes of the same frame are looked up by the landmarks."""
    if not _BS: with_bs_loaded()
    up = act.update
    act.update = lambda lm, t: up(lm, t, None if lm is None else _BS[lm.astype(np.float32).tobytes()])
    return act


def crema(kind, sps, make):
    from eval import seg_hf as S
    return S.count(kind, sps, lambda: (lambda a: with_bs(a) if hasattr(a, 'net') else a)(make()))


_VAL = {}
TURN = None   # (squeeze, shear, roll): the validation landmarks as if the head were turned


def crema_val(kind, make, sps=None):
    """The same streams and counts for CREMA-D's validation speakers (12 neutral takes each; sentence boundaries from
    the voice activity labels), to choose settings without looking at the 15 speakers of the test."""
    import contextlib
    from eval import bound_lib as L, seg_hf as S
    sps = sps or A.CREMA_VAL
    if not _VAL:
        al, tk = {}, {}
        for k in A.keys('cremad', 'val'):
            if 'NEU_XX' not in k: continue
            z = A.load('cremad', k); r = z['runs']
            if not len(r) or np.isnan(z['lm'][:, 0, 0]).mean() > 0.1: continue
            al[k] = dict(on=float(r[0][0]), off=float(r[-1][1])); tk[k] = dict(patch=np.zeros((len(z['lm']), 1, 1), np.uint8), lm=z['lm'], fps=z['fps'])
            if TURN: z['lm'] = tk[k]['lm'] = T.turned(z['lm'].astype(np.float64), *TURN).astype(np.float32)
            b = T.bs_of(z)
            for i in range(len(b)): _BS[z['lm'][i].tobytes()] = b[i]
        _VAL.update(al=al, tk=tk, st={})
    if (kind, tuple(sps)) not in _VAL['st']:
        old = L.align, L.cremad_clips, L.load_take, L.os.path.exists
        L.align = lambda: _VAL['al']; L.cremad_clips = lambda: [(k, 'X') for k in sorted(_VAL['tk'])]; L.load_take = lambda k: _VAL['tk'][k]
        L.os.path.exists = lambda p: True
        try:
            _VAL['st'][(kind, tuple(sps))] = {sp: (S.still_stream(sp) if kind == 'still' else L.cremad_stream(sp, S.REST if kind == 'paused' else None)) for sp in sps}
        finally:
            L.align, L.cremad_clips, L.load_take, L.os.path.exists = old
    st = _VAL['st'][(kind, tuple(sps))]; keep = S.stream_of
    S.stream_of = lambda sp, k: st[sp]
    try:
        return S.count(kind, sps, lambda: (lambda a: with_bs(a) if hasattr(a, 'net') else a)(make()))
    finally:
        S.stream_of = keep


def with_bs_loaded():
    from eval import bound_lib as L
    for k, _ in L.cremad_clips():
        z = np.load(f'{A.OUT}/cremad/{k}.npz'); b = T.bs_of(dict(bs=z['bs'].astype(np.float32))); lm = np.load(f'{L.TAKES}/{k}.npz')['lm']
        for i in range(len(lm)): _BS[lm[i].tobytes()] = b[i]


def short(o):
    return f"own {sum(o['own']):3d}/{o['n']} missed {o['missed']} none {o['spurious']} late {o['late']} early {o['early']} wait {np.median(o['wait']):.2f}"


if __name__ == '__main__':
    part, names = sys.argv[1], sys.argv[2:]
    from eval.seg_hf import fmt
    for n in names:
        tag, _, kw = n.partition(':'); kw = {a.split('=')[0]: float(a.split('=')[1]) for a in kw.split(',') if a}
        print(f'{n:30s} NASA {nasa_fmt(nasa_score(part, maker(tag, **kw))[0])}', flush=True)
        for kind in ('paused', 'still', 'natural'):
            print(f'{"":20s} {kind:8s} {fmt(crema_val(kind, maker(tag, **kw)) if part == "val" else crema(kind, A.SP15, maker(tag, **kw)))}', flush=True)
