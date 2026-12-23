"""Does a mouth crop that follows the tracker frame by frame cost accuracy? hush/roi.py averages the landmarks' shape over 13
frames but takes their centre from each single frame, so tracker jitter moves the crop. Same dev clips, cropped again from the
source picture, read by both models. Settings fixed before the first decode (question from r6/diagnose):

  app      today's code
  mean13   centre averaged over the same 13 frames as the shape                                (main comparison 1)
  steady   hush.roi.mouth_crops(steady=True) of branch r6/diagnose, commit 965567d: measures how far the picture jumped between
           crops and cuts each crop again, moved back against the fast part (Gaussian 0.4 s)   (main comparison 2)
  mean5    (secondary) centre averaged over 5 frames
  poly13   (secondary) centre from a parabola fitted to 13 frames: follows real head motion, drops jitter

Two main comparisons and two secondary ones on the 130 dev clips frozen with this file. The steadiest half is reported apart: a
useful setting must do no harm there.

  python eval/r6_openbench_smooth.py crop | decode | report
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, meta, as_camera, cut, read_run, wer_table, wer, boot, decode
WAYS = ('app', 'mean13', 'steady', 'mean5', 'poly13')
STEADY = '965567d'
D = f'{DATA}/smooth'


def centre(c, way):
    """c: (T, 2) centre of the landmarks -> centre used for the crop. Near the ends the window shrinks on both sides, like the app's."""
    if way == 'app': return c
    h = 2 if way == 'mean5' else 6; T = len(c); out = np.empty_like(c)
    for i in range(T):
        m = min(h, i, T - 1 - i); w = c[i - m:i + m + 1]
        out[i] = np.array([np.polyval(np.polyfit(np.arange(-m, m + 1), w[:, k], 2), 0) for k in (0, 1)]) if way == 'poly13' and m >= 2 else w.mean(0)
    return out


def steady_roi():
    """hush/roi.py of r6/diagnose at the fixed commit, next to our own."""
    import importlib.util, subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); p = f'{D}/hush/roi_{STEADY}.py'
    if not os.path.exists(p):
        os.makedirs(f'{D}/hush', exist_ok=True); t = subprocess.run(['git', '-C', root, 'show', f'{STEADY}:hush/roi.py'], capture_output=True, check=True, text=True).stdout
        t = t.replace("os.path.dirname(os.path.dirname(os.path.abspath(__file__)))", repr(root)); q = f'{p}.{os.getpid()}'; open(q, 'w').write(t); os.replace(q, p)
    s = importlib.util.spec_from_file_location('roi_steady', p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def shake(x):
    import cv2
    w = cv2.createHanningWindow((96, 96), cv2.CV_32F)
    return float(np.mean([min(10, np.hypot(*cv2.phaseCorrelate(np.float32(p), np.float32(q), w)[0])) for p, q in zip(x[:-1], x[1:])]))


def crop(c):
    import cv2
    from hush.landmarks import FaceLandmarks68
    from hush.roi import interpolate, smoothed_landmarks, crop_mouth, REF, resample_to_25fps
    if os.path.exists(f'{D}/{c["id"]}.json'): return
    f, fps = as_camera(*cut(f'{DATA}/clips/{c["id"]}.mp4', 0, 60)); tr = FaceLandmarks68(); ts = np.arange(len(f)) / fps
    L = [tr.track(cv2.cvtColor(x, cv2.COLOR_BGR2RGB), t * 1000)[0] for x, t in zip(f, ts)]; tr.close(); sel = resample_to_25fps(ts)
    lm = np.stack(interpolate([L[i] for i in sel])); G = [cv2.cvtColor(f[i], cv2.COLOR_BGR2GRAY) for i in sel]; T = len(lm)
    sm = np.stack([smoothed_landmarks(lm, i, 12, T) for i in range(T)]); c0 = lm.mean(1)
    px = np.linalg.norm(REF[36] - REF[45]) / np.median(np.linalg.norm(lm[:, 36] - lm[:, 45], axis=1))   # source pixels -> crop pixels
    st = dict(id=c['id'])
    for w in WAYS:
        x = steady_roi().mouth_crops(G, list(lm), steady=True) if w == 'steady' else np.stack([crop_mouth(G[i], sm[i] + (centre(c0, w)[i] - c0[i])) for i in range(T)]); np.save(f'{D}/{c["id"]}.{w}.npy', x); st[w] = round(shake(x), 3)
    p = centre(c0, 'poly13'); j = c0 - p
    st['jitter'] = round(float(np.linalg.norm(np.diff(j, axis=0), axis=1).mean() * px), 3); st['head'] = round(float(np.linalg.norm(np.diff(p, axis=0), axis=1).mean() * px), 3)
    json.dump(st, open(f'{D}/{c["id"]}.json', 'w'))


if __name__ == '__main__':
    os.makedirs(D, exist_ok=True); C = meta('dev')
    if sys.argv[1] == 'crop':
        from multiprocessing import get_context
        with get_context('spawn').Pool(4) as p: p.map(crop, C, chunksize=4)
    elif sys.argv[1] == 'decode':
        for w in sys.argv[2:] or WAYS: decode('dev', 'both', f'{DATA}/runs/smooth_{w}.jsonl', [dict(c, crops=np.load(f'{D}/{c["id"]}.{w}.npy')) for c in C])
    else:
        S = {c['id']: json.load(open(f'{D}/{c["id"]}.json')) for c in C}; R = {w: read_run(f'{DATA}/runs/smooth_{w}.jsonl') for w in WAYS}
        print('Movement per frame in crop pixels, mean over clips:', {k: round(float(np.mean([s[k] for s in S.values()])), 2) for k in ('head', 'jitter')}, '; left in the picture:', {w: round(float(np.mean([s[w] for s in S.values()])), 2) for w in WAYS})
        by = sorted(C, key=lambda c: S[c['id']]['app']); n = len(by); part = {c['id']: min(4, 5 * i // n) for i, c in enumerate(by)}
        calm = {c['id'] for c in by[:n // 2]}
        head = {c['id'] for c in C if S[c['id']]['head'] > S[c['id']]['jitter']}
        for name, keep in [('all', lambda i: True), ('steadiest half', lambda i: i in calm), ('shakiest half', lambda i: i not in calm)] + [(f'fifth {k + 1} by shake' + (' (steadiest)' if k == 0 else ' (shakiest)' if k == 4 else ''), lambda i, k=k: part[i] == k) for k in range(5)] + [('mostly head motion', lambda i: i in head), ('mostly tracker jitter', lambda i: i not in head)]:
            b = [r for r in R['app'] if keep(r['id'])]
            if not b: continue
            print(f"{name:26s}{len(b):4d} clips  app {wer(b):5.1f}%", end='')
            for w in WAYS[1:]:
                e = {r['id']: r['err'] for r in R[w]}; x = [dict(r, new=e[r['id']]) for r in b]; f = lambda q: wer(q, 'new') - wer(q); lo, hi = boot(x, f); print(f'   {w} {f(x):+.1f} ({lo:+.1f} to {hi:+.1f})', end='')
            print()
