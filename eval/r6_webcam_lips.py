"""How far do the lips open, and how much of the lips can be seen? Dev clips, from landmarks and mouth crops.

    python eval/r6_webcam_lips.py measure [--shard 0/3]
    python eval/r6_webcam_lips.py report          # needs eval/r6_webcam_text.py run once

open   95th percentile of the gap between the inner lips over the mouth's width (how wide the mouth gets)
work   mean change of that gap from picture to picture, x100 (how much the lips do per 1/25 s)
wide   spread of the mouth's width over the face's width (spreading and rounding), x100
pitch  height of the nose tip between the eyes and the chin (camera above or below)
detail detail of the mouth picture that lasts: contrast at 2 to 5 pixels after averaging each picture with its neighbours
       aligned by whole-crop shift, over the crop's contrast. Coding blocks and noise change from picture to picture and drop out.
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import hush.recognizer
D = '/home/user/data/openbench'; OUT = '/home/user/data/webcam/lips'; OB = os.environ.get('OPENBENCH_REPO', '/home/user/ob')


def detail(x):
    import cv2
    x = x[:, 16:80, 16:80].astype(np.float32); y = (x[:-2] + x[1:-1] + x[2:]) / 3
    return float(np.mean([(cv2.GaussianBlur(f, (0, 0), 1.0) - cv2.GaussianBlur(f, (0, 0), 2.5)).std() / (f.std() + 1e-6) for f in y]) * 100)


def measure(video, crops):
    import cv2
    from hush.landmarks import FaceLandmarks68
    v = cv2.VideoCapture(video); fps = v.get(cv2.CAP_PROP_FPS); k = max(1, round(fps / 30)); fl = FaceLandmarks68(video_mode=True); L = []; i = 0
    while True:
        ok, f = v.read()
        if not ok: break
        if i % k == 0: L.append(fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), 1000 * i / fps)[0])
        i += 1
    L = np.array([l for l in L if l is not None]); d = lambda a, b: np.linalg.norm(L[:, a] - L[:, b], axis=1); w = d(48, 54); face = d(0, 16)
    gap = np.mean([d(61, 67), d(62, 66), d(63, 65)], 0) / w; eye = L[:, 36:48].mean(1)
    pitch = np.linalg.norm(L[:, 30] - eye, axis=1) / np.linalg.norm(L[:, 8] - eye, axis=1)
    return dict(open=float(np.percentile(gap, 95)), work=float(100 * np.abs(np.diff(gap)).mean() * min(1, fps / k / 25)), wide=float(100 * (w / face).std()), pitch=float(np.median(pitch)), detail=detail(crops))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step'); ap.add_argument('--shard', default='0/1'); a = ap.parse_args(); i, n = map(int, a.shard.split('/'))
    import importlib.util as u
    q = u.spec_from_file_location('ob', f'{OB}/eval/openbench.py'); N = u.module_from_spec(q); q.loader.exec_module(N)
    if a.step == 'measure':
        import cv2; cv2.setNumThreads(1); os.makedirs(OUT, exist_ok=True)
        for c in N.meta('dev')[i::n]:
            if not os.path.exists(f'{OUT}/{c["id"]}.json'):
                json.dump(measure(f'{D}/clips/{c["id"]}.mp4', np.load(f'{D}/clips/{c["id"]}.npy')), open(f'{OUT}/{c["id"]}.json', 'w'))
        sys.exit()
    from eval.r6_webcam_text import fit
    rows = N.read_run(f'{D}/runs/dev_both.jsonl'); F = json.load(open(f'{D}/why.json')); T = json.load(open('/home/user/data/webcam/text.json'))
    for r in rows: r.update(F[r['id']]); r.update(T[r['id']]); r.update(json.load(open(f'{OUT}/{r["id"]}.json')))
    A = [r for r in rows if r['kind'] != 'webcam']; B = [r for r in rows if r['kind'] == 'webcam' and r['face'] >= 200 and r['live_fps'] >= 20]; R = A + B
    K = ('open', 'work', 'wide', 'pitch', 'detail'); print(f'{"quarters":8s}{"NASA":>26s}{"desk webcam":>28s}')
    for k in K: print(f'{k:8s}' + ''.join(f'{" / ".join(f"{v:.2f}" for v in np.percentile([r[k] for r in G], [25, 50, 75])):>28s}' for G in (A, B)))
    for k in K:
        e = np.percentile([r[k] for r in R], [0, 25, 50, 75, 100]); print(f'\nWER by {k}, quarters of both groups together')
        for a_, b_ in zip(e[:-1], e[1:]): print(f'  {a_:6.2f} to {b_:6.2f}  ' + '   '.join(f'{n_} {N.wer(g):5.1f}% ({len(g)} clips, {len({r["speaker"] for r in g})} speakers)' for n_, G in (('NASA', A), ('webcam', B)) for g in [[r for r in G if a_ <= r[k] <= b_]] if g))
    S = sorted({r['speaker'] for r in R}); by = {s: [r for r in R if r['speaker'] == s] for s in S}; rng = np.random.default_rng(0)
    print('\nOdds of a wrong word on a webcam against NASA at equal ... (95% interval over speakers); then each measure, per standard deviation')
    for use in ((), ('open', 'work', 'wide'), ('detail',), ('detail', 'open', 'work', 'wide'), ('detail', 'open', 'work', 'wide', 'pitch', 'bits', 'own', 'rate', 'shake', 'live_fps')):
        m = {k: np.mean([r[k] for r in R]) for k in use}; s = {k: np.std([r[k] for r in R]) for k in use}
        def go(R): return fit(np.column_stack([np.ones(len(R)), [float(r['kind'] == 'webcam') for r in R]] + [[(r[k] - m[k]) / s[k] for r in R] for k in use]), np.array([min(r['err'], r['words']) for r in R], float), np.array([r['words'] for r in R], float))
        b = go(R); Z = np.array([go([r for i in rng.integers(0, len(S), len(S)) for r in by[S[i]]]) for _ in range(400)]); q = np.exp(np.percentile(Z, [2.5, 97.5], axis=0))
        print(f'{", ".join(use) or "nothing"}: webcam x{np.exp(b[1]):.1f} ({q[0, 1]:.1f} to {q[1, 1]:.1f}); ' + ', '.join(f'{k} x{np.exp(v):.2f} ({lo:.2f} to {hi:.2f})' for k, v, lo, hi in zip(use, b[2:], q[0, 2:], q[1, 2:])))
