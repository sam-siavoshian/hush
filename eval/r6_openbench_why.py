"""What makes webcam clips hard: small pictures, few pictures per second, blur, or webcams as such? No decoding, dev only.

  python eval/r6_openbench_why.py [RUN.jsonl]
Tables of WER by face width (pixels at 720p), real new pictures per second and sharpness, then one joint model: log-odds that a word of
the reference is wrong, on all of them at once, standardised, with speakers resampled for the intervals. Vocabulary is in the model as the
loss per word of the reference under Qwen2.5-0.5B without context, and the share of words under 10 uses per million (pip install wordfreq).
Sharpness here = share of the mouth crop's detail in the upper half of the spatial frequencies (does not depend on brightness or contrast).
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, read_run, wer, boot


def features(c):
    import cv2
    from eval.r6_openbench_build import all_faces
    p = f'{DATA}/clips/{c["id"]}'; v = cv2.VideoCapture(p + '.mp4'); n = int(v.get(cv2.CAP_PROP_FRAME_COUNT)); w = []
    for q in (.3, .5, .7):
        v.set(cv2.CAP_PROP_POS_FRAMES, int(n * q)); ok, f = v.read(); F = all_faces(f) if ok else []
        if F: w.append(np.linalg.norm(F[0][0] - F[0][16]))
    x = np.load(p + '.npy')[::5, 16:80, 16:80].astype(np.float32); h = np.hanning(64)[:, None] * np.hanning(64)[None]
    P = np.mean([np.abs(np.fft.fftshift(np.fft.fft2((q - q.mean()) * h))) ** 2 for q in x], 0); r = np.hypot(*np.mgrid[-32:32, -32:32]); s = np.sqrt(P)
    return dict(face=float(np.median(w)) if w else c['mouth_px'] / 0.37, sharp=float(100 * s[(r > 16) & (r <= 32)].sum() / s[(r > 1) & (r <= 32)].sum()), light=float(np.load(p + '.npy').mean()))


def vocabulary(rows, F):
    todo = [r for r in rows if 'lm_loss' not in F[r['id']]]
    if not todo: return
    from hush.llm import NBestRescorer
    from wordfreq import zipf_frequency
    q = NBestRescorer(verbose=False)
    for i in range(0, len(todo), 8):
        for r, v in zip(todo[i:i + 8], q.logprobs([r['ref'] for r in todo[i:i + 8]])):
            w = r['ref'].split(); F[r['id']].update(lm_loss=-float(v) / len(w), rare_share=100 * float(np.mean([zipf_frequency(x.lower(), 'en') < 3 for x in w])), speed=len(w) / (r['end'] - r['start']))


def table(rows, key, edges, name):
    print(f'\n{name:34s}{"speakers":>9s}{"clips":>7s}{"webcam":>8s}{"WER":>8s}  95% interval')
    for a, b in zip(edges[:-1], edges[1:]):
        R = [r for r in rows if a <= r[key] < b]
        if R: lo, hi = boot(R, wer) if len({r['speaker'] for r in R}) > 1 else (np.nan,) * 2; print(f'{a:>14g} to {b:<16g}{len({r["speaker"] for r in R}):9d}{len(R):7d}{sum(r["kind"] == "webcam" for r in R):8d}{wer(R):7.1f}%  {lo:.0f} to {hi:.0f}')


def fit(X, k, n):
    """Binomial logistic regression (IRLS, tiny ridge)."""
    b = np.zeros(X.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-X @ b)); W = n * p * (1 - p) + 1e-9; d = np.linalg.solve(X.T @ (W[:, None] * X) + 1e-3 * np.eye(len(b)), X.T @ (k - n * p) - 1e-3 * b); b += np.clip(d, -2, 2)
        if np.abs(d).max() < 1e-6: break
    return b


if __name__ == '__main__':
    rows = [r for r in read_run(sys.argv[1] if len(sys.argv) > 1 else f'{DATA}/runs/dev_both.jsonl') if r['split'] == 'dev']; C = f'{DATA}/why.json'; F = json.load(open(C)) if os.path.exists(C) else {}
    for r in rows:
        if r['id'] not in F: F[r['id']] = features(r)
    vocabulary(rows, F); json.dump(F, open(C, 'w'))
    for r in rows: r.update(F[r['id']])
    print('Webcam against studio, medians:', {k: (round(float(np.median([r[k] for r in rows if r['kind'] == 'webcam'])), 2), round(float(np.median([r[k] for r in rows if r['kind'] != 'webcam'])), 2)) for k in ('face', 'live_fps', 'sharp', 'shake', 'light', 'lm_loss', 'rare_share', 'speed')})
    q = lambda k: [round(float(v), 1) for v in np.percentile([r[k] for r in rows], [0, 25, 50, 75])] + [9999]
    table(rows, 'face', [0, 100, 150, 200, 250, 300, 9999], 'face width, pixels'); table(rows, 'live_fps', [0, 20, 23, 24.5, 26], 'new pictures per second'); table(rows, 'sharp', q('sharp'), 'sharpness, quarters')
    W = [r for r in rows if r['kind'] == 'webcam']; print('\nWebcams only'); table(W, 'face', [0, 100, 150, 200, 250, 300, 9999], 'face width, pixels'); table(W, 'lm_loss', [round(float(v), 1) for v in np.percentile([r['lm_loss'] for r in W], [0, 33, 67])] + [9999], 'language-model loss per word'); table([r for r in rows if r['kind'] != 'webcam'], 'lm_loss', [0, 3.5, 4.5, 9999], 'the same, studio'); table(W, 'sharp', [round(float(v), 1) for v in np.percentile([r['sharp'] for r in W], [0, 25, 50, 75])] + [9999], 'sharpness, quarters')
    for name, D in (('all', rows), ('webcam', W)):
        D = [r for r in D if r['face'] >= 200 and r['live_fps'] >= 20]; lo, hi = boot(D, wer); print(f"\nDesk set-up ({name}: face >= 200 px, >= 20 new pictures/s): {wer(D):.1f}% ({lo:.0f} to {hi:.0f}), {len(D)} clips, {len({r['speaker'] for r in D})} speakers", end='')
    print('\n\nJoint model: odds of a wrong word, multiplied by this for one standard deviation more (webcam: yes against no)')
    keys = ('face', 'live_fps', 'sharp', 'shake', 'yaw', 'light', 'lm_loss', 'rare_share', 'speed')
    def design(R, m, s): return np.column_stack([np.ones(len(R))] + [([r[k] for r in R] - m[k]) / s[k] for k in keys] + [[float(r['kind'] == 'webcam') for r in R], [np.log(r['words']) - 2.4 for r in R]])
    m = {k: np.mean([r[k] for r in rows]) for k in keys}; s = {k: np.std([r[k] for r in rows]) for k in keys}; y = lambda R: (np.array([min(r['err'], r['words']) for r in R], float), np.array([r['words'] for r in R], float))
    b = fit(design(rows, m, s), *y(rows)); S = sorted({r['speaker'] for r in rows}); by = {k: [r for r in rows if r['speaker'] == k] for k in S}; g = np.random.default_rng(0)
    B = np.array([fit(design(R, m, s), *y(R)) for R in ([r for i in g.integers(0, len(S), len(S)) for r in by[S[i]]] for _ in range(500))])
    for i, k in enumerate(keys + ('webcam', 'log words')): lo, hi = np.exp(np.percentile(B[:, i + 1], [2.5, 97.5])); print(f'  {k:10s} x{np.exp(b[i + 1]):.2f} ({lo:.2f} to {hi:.2f})' + (f'   sd {s[k]:.1f}' if k in s else ''))
