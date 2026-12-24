"""Mouth-activity detector: the 15 CREMA-D test speakers' takes filmed worse, tracked again, and counted again.

  dim      a dark room: brightness x 0.25 and sensor noise
  hand     the mouth covered by a hand-sized patch for 0.4 s in the middle of each sentence
  second   a second, smaller person beside the user who talks all the time (another speaker's take, mirrored)
  half     half the picture size (a face far from the camera)
  turn     the head turned about 25 degrees (the face squeezed to 0.75 of its width and sheared: a crude stand-in)
Frame rates (15, 20, 24) need no new pictures: frames are left out. Glasses, beards and real head turns are compared
between people, in the interviews (r6_activity_events.py prints every video with `each`).

  python eval/r6_activity_robust.py render <condition> ...   (4 processes)
  python eval/r6_activity_robust.py report <model tag>[:settings]
"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('GLOG_minloglevel', '3')
import numpy as np, cv2
from eval import r6_activity_lib as A
R = A.OUT + '/robust'


def frames(k):
    from eval.roi_common import read_frames
    return read_frames(f'/home/user/data/cremad/{k}.flv')


def one(job):
    cond, k = job; out = f'{R}/{cond}/{k}.npz'
    if os.path.exists(out): return
    import json
    from hush.landmarks import FaceLandmarks68
    cv2.setNumThreads(1); fr, fps = frames(k); a = json.load(open('/home/user/data/bound/align.json'))[k]; rng = np.random.default_rng(int(k[:4]))
    h, w = fr[0].shape[:2]; base = np.load(f'{A.OUT}/cremad/{k}.npz')['lm']
    if cond == 'second':
        sp = A.SP15[(A.SP15.index(k[:4]) + 5) % 15]; other = [x[::2, ::2][:, ::-1] for x in frames(k.replace(k[:4], sp))[0]]
        lo = max(0, int(json.load(open('/home/user/data/bound/align.json'))[k.replace(k[:4], sp)]['on'] * fps)); other = other[lo:lo + 40]
    fl = FaceLandmarks68(); lms, bss = [], []
    for i, x in enumerate(fr):
        if cond == 'dim': x = np.clip(x * 0.25 + rng.normal(0, 4, x.shape), 0, 255).astype(np.uint8)
        elif cond == 'half': x = cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        elif cond == 'turn':
            M = np.float32([[0.75, 0, 0.125 * w], [0.10, 1, -0.05 * w]]); x = cv2.warpAffine(x, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        elif cond == 'hand':
            m = (a['on'] + a['off']) / 2
            if abs(i / fps - m) < 0.2 and np.isfinite(base[i, 0, 0]):
                c = base[i, 48:68].mean(0).astype(int); r = int(1.1 * np.linalg.norm(base[i, 54] - base[i, 48])); x = x.copy(); cv2.ellipse(x, tuple(int(v) for v in c), (r, int(.75 * r)), 0, 0, 360, (140, 160, 205), -1)
        elif cond == 'second':
            o = other[i % len(other) if (i // len(other)) % 2 == 0 else len(other) - 1 - i % len(other)]; big = np.zeros((h, w + o.shape[1], 3), np.uint8); big[:, :w] = x; big[h - o.shape[0]:, w:] = o; x = big
        lm, bs = fl.track(cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_BGR2RGB), i / fps * 1000)
        lms.append(np.full((68, 2), np.nan) if lm is None else lm); bss.append([bs[n] for n in sorted(bs)] if bs else [np.nan] * 52)
    fl.close(); np.savez(out, lm=np.array(lms, np.float32), bs=np.array(bss, np.float16), fps=fps)


def streams(cond, kind='paused', every=None):
    """The seg_hf streams with other landmarks."""
    from eval import bound_lib as L, seg_hf as S
    old = L.load_take
    def load(k):
        z = np.load(f'{R}/{cond}/{k}.npz' if cond else f'{A.OUT}/cremad/{k}.npz'); return dict(patch=np.zeros((len(z['lm']), 1, 1), np.uint8), lm=z['lm'], fps=float(z['fps']))
    L.load_take = load
    try: return {sp: L.cremad_stream(sp, S.REST) for sp in A.SP15}
    finally: L.load_take = old


def thin(s, fps):
    """The same stream from a slower camera: every frame kept with even spacing in time."""
    from eval import bound_lib as L
    t = np.arange(0, s.ts[-1], 1 / fps); ix = np.unique(np.searchsorted(s.ts, t).clip(0, len(s.ts) - 1)); o = L.Stream(); o.ts = s.ts[ix]; o.lms = [s.lms[i] for i in ix]; o.frames = [s.frames[i] for i in ix]
    o.sents, o.t_end = s.sents, s.t_end; cut = sorted(s.cut_idx); o.cut_idx = {int(np.searchsorted(ix, c)) for c in cut}; return o


def report(names):
    from eval import seg_hf as S, r6_activity_events as E
    st0 = streams(None); conds = [('as filmed', st0)] + [(f'{f} frames a second', {k: thin(s, f) for k, s in st0.items()}) for f in (24, 20, 15)]
    conds += [(c, streams(c)) for c in ('dim', 'half', 'turn', 'hand', 'second') if len(glob.glob(f'{R}/{c}/*.npz')) == 180]
    keep = S.stream_of
    A.log('\n== filmed worse: 15 CREMA-D test speakers, 180 sentences, paused streams')
    for cname, st in conds:
        for n in names:
            tag, _, kw = n.partition(':'); kw = {a.split('=')[0]: float(a.split('=')[1]) for a in kw.split(',') if a}
            S.stream_of = lambda sp, kind: st[sp]
            try: o = S.count('paused', A.SP15, E.maker(tag, **kw))
            finally: S.stream_of = keep
            lost = np.mean([l is None for s in st.values() for l in s.lms]) * 100
            A.log(f'   {cname:20s} {tag:8s} {S.fmt(o)}' + (f'  (no face in {lost:.0f}% of frames)' if lost > 0.5 else ''))


if __name__ == '__main__':
    if sys.argv[1] == 'render':
        import multiprocessing as mp
        ks = sorted(os.path.basename(f)[:-4] for f in glob.glob('/home/user/data/cremad/*.flv'))
        for c in sys.argv[2:]: os.makedirs(f'{R}/{c}', exist_ok=True)
        with mp.get_context('spawn').Pool(int(os.environ.get('N', 4))) as p: list(p.imap_unordered(one, [(c, k) for c in sys.argv[2:] for k in ks]))
    else: report(sys.argv[2:])
