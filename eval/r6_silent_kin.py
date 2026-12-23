"""What a camera sees change when the voice goes away: the same items voiced and whispered by the same people
(Audio-Visual Whisper Database in Chinese). Ratios whispered / voiced, per item pair, then per speaker.
  python eval/r6_silent_kin.py"""
import sys, os, glob, json; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mp
from r6_silent_lib import CROPS


def meas(f):
    from hush.silent import motion_stats
    z = np.load(f); p = z['lm']; t0, t1 = z['t0'], z['t1']; syl = [str(s) for s in z['syl']]
    if not len(syl): return None
    a, b = max(0, int(t0[0] * 25) - 3), min(len(p), int(np.ceil(t1[-1] * 25)) + 3); q = p[a:b]
    if len(q) < 6: return None
    gap = np.linalg.norm(p[:, 61:64].mean(1) - p[:, 65:68].mean(1), axis=1); g = gap[a:b]          # inner lips, crop pixels
    wid = np.linalg.norm(q[:, 48] - q[:, 54], axis=1); jaw = q[:, 8, 1] - q[:, 27:31, 1].mean(1)
    out = dict(syl_s=float((t1[-1] - t0[0]) / len(syl)), open_mean=float(g.mean()), open_peak=float(np.percentile(g, 95)), open_range=float(np.percentile(g, 95) - np.percentile(g, 5)),
               width_range=float(np.percentile(wid, 95) - np.percentile(wid, 5)), width_min=float(np.percentile(wid, 5)), jaw_range=float(np.percentile(jaw, 95) - np.percentile(jaw, 5)),
               lip_speed=float(np.sqrt((np.diff(q[:, 48:68], axis=0) ** 2).sum(-1).mean())), lip_amp=float(np.sqrt(((q[:, 48:68] - q[:, 48:68].mean(0)) ** 2).sum(-1).mean())))
    m = motion_stats(z['v'][a:b]); out['flow_amp'] = m['amp']; out['flow_speed'] = m['speed']
    clo = []; THR = np.percentile(gap, 5) + 0.12 * (np.percentile(gap, 95) - np.percentile(gap, 5))   # relative: landmark bias differs by face
    for s, u, v in zip(syl, t0, t1):                                 # lip closure for b, p, m: time with the lips together around the syllable's start
        if s[0] in 'bpm':
            i, j = max(0, int((u - 0.16) * 25)), min(len(gap), int((u + 0.12) * 25) + 1); clo.append(float((gap[i:j] < THR).sum() * 40))
    out['closure_ms'] = float(np.mean(clo)) if clo else np.nan
    s, mo, i = os.path.basename(f)[:-4].split('_'); return (s, mo, int(i)), out


if __name__ == '__main__':
    with mp.Pool(int(os.environ.get('NP', 4))) as p: R = dict(x for x in p.imap_unordered(meas, [f for f in glob.glob(f'{CROPS}/*.npz') if '.tmp' not in f], chunksize=16) if x)
    S = sorted({k[0] for k in R}); rng = np.random.default_rng(0); print('speakers', S)
    json.dump([(*k, v) for k, v in R.items()], open('/home/user/data/avw_kin.json', 'w'))
    for part, test in (('phrases', lambda i: i > 103), ('syllables', lambda i: i <= 103)):
        for k in next(iter(R.values())):
            per = []
            for s in S:
                d = [(R[s, 'normal', i][k], R[s, 'whisper', i][k]) for i in range(1, 204) if test(i) and (s, 'normal', i) in R and (s, 'whisper', i) in R]
                d = np.array([x for x in d if np.isfinite(x).all()])
                if len(d) > 5: per.append(d[:, 1].mean() / max(d[:, 0].mean(), 1e-6) if d[:, 0].mean() > 0 else np.nan)
            per = np.array(per); l = np.log(per[np.isfinite(per) & (per > 0)])
            if len(l) < 2: continue
            ci = np.exp(np.percentile([rng.choice(l, len(l)).mean() for _ in range(4000)], [2.5, 97.5]))
            print(f'{part:<10}{k:<12} whispered/voiced x{np.exp(l.mean()):.2f} [{ci[0]:.2f}, {ci[1]:.2f}]  up in {(l > 0).sum()}/{len(l)} speakers  each: ' + ' '.join(f'{x:.2f}' for x in per))
