"""Do jumps of the crop CAUSE errors, or do they only mark hard clips?   Two arms, read as the app reads:
  inject     100 random clips of the steadier four fifths, moved frame by frame along the path measured in a random clip of the
             shakiest fifth (its fast part only, at most 30 px). The mouth, the speaker and the sentence stay the same.
  stabilise  the shakiest fifth, moved back against its own fast motion. Only possible while the mouth is still in the picture:
             these are the file's own 96x96 crops, what lies outside is lost.

  control    20 clips of both groups through the same code without any movement: must give the cached first guess.

    /home/user/data/locks/lane.sh long python eval/r6_diagnose_jitter.py        # resumable; then prints the report
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np, torch
from eval.r6_diagnose_lib import *
from eval.r6_diagnose_crops import shake

J = shake(); T = rows(f'{D}/truth.jsonl'); o = sorted(T, key=lambda i: J[i]); cut = 4 * len(o) // 5; calm, wild = o[:cut], o[cut:]; h = cv2.createHanningWindow((96, 96), cv2.CV_32F); rng = np.random.default_rng(0)
load = lambda i: np.load(f'/home/user/data/roi/lrs3/{i}.npy')


def steps(v): f = v.astype(np.float32); return np.array([(0, 0)] + [cv2.phaseCorrelate(a, b, h)[0] for a, b in zip(f[:-1], f[1:])], float)
def fast(v):
    """The path of the picture minus its slow part (Gaussian, 0.4 s)."""
    c = np.cumsum(steps(v), 0);
    s = np.stack([[(c[:, d] * (g := np.exp(-.5 * ((np.arange(len(c)) - t) / 10) ** 2))).sum() / g.sum() for t in range(len(c))] for d in (0, 1)], 1); return np.clip(c - s, -30, 30)
def move(v, p): return np.stack([cv2.warpAffine(f, np.float32([[1, 0, x], [0, 1, y]]), (96, 96), borderMode=cv2.BORDER_REPLICATE) for f, (x, y) in zip(v, p)])
def tile(p, n):
    while len(p) < n: p = np.concatenate([p, p[::-1]])
    return p[:n]


jobs = [('inject', int(i), int(k)) for i, k in zip(rng.permutation(calm)[:100], rng.choice(wild, 100))] + [('stabilise', int(i), int(i)) for i in wild] + [('control', int(i), int(i)) for i in calm[::50][:10] + wild[::13][:10]]; OUT = f'{D}/jitter.jsonl'; key = lambda r: (r['arm'], r['clip'])
have = {key(r): r for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else {}
if '--report' not in sys.argv and any((a, i) not in have for a, i, _ in jobs):
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1))); rec = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=True)
    with open(OUT, 'a') as f:
        for a, i, k in jobs:
            if (a, i) in have: continue
            v = load(i); p = tile(fast(load(k)), len(v)); w = move(v, p * {'inject': 1, 'stabilise': -1, 'control': 0}[a]); r = dict(arm=a, clip=i, donor=k, shake=[J[i], float(np.abs(steps(w)[1:]).mean()) if len(w) > 1 else 0], hyp=rec(w, nbest=1)[0]['text']); have[a, i] = r; f.write(json.dumps(r) + '\n'); f.flush()
for a in ('inject', 'stabilise', 'control'):
    q = [r for (x, _), r in have.items() if x == a]
    if not q: continue
    n = np.array([len(T[r['clip']]['ref'].split()) for r in q]); e0 = np.array([edits(T[r['clip']]['hyp'].split(), T[r['clip']]['ref'].split()) for r in q]); e1 = np.array([edits(r['hyp'].split(), T[r['clip']]['ref'].split()) for r in q]); lo, hi = boot(e1 - e0, n, [meta()[r['clip']]['talk'] for r in q])
    print(f"{a:10s} {len(q)} clips, median shake {np.median([r['shake'][0] for r in q]):.2f} -> {np.median([r['shake'][1] for r in q]):.2f} px; WER {100 * e0.sum() / n.sum():.1f}% -> {100 * e1.sum() / n.sum():.1f}% ({100 * (e1 - e0).sum() / n.sum():+.1f}, {lo:+.1f} to {hi:+.1f} over talks); {(e1 < e0).sum()} better, {(e1 > e0).sum()} worse, {sum(r['hyp'] == T[r['clip']]['hyp'] for r in q)} the same text")
q = [r for (x, _), r in have.items() if x == 'stabilise']
if len(q) == len(wild):
    E = {i: edits(T[i]['hyp'].split(), T[i]['ref'].split()) for i in T}; N = {i: len(T[i]['ref'].split()) for i in T}; d = {i: 0 for i in T}; d.update({r['clip']: edits(r['hyp'].split(), T[r['clip']]['ref'].split()) - E[r['clip']] for r in q}); ids = sorted(T); lo, hi = boot([d[i] for i in ids], [N[i] for i in ids], [meta()[i]['talk'] for i in ids])
    print(f"all 661 clips, only the shakiest fifth stabilised: {100 * sum(E.values()) / sum(N.values()):.2f}% -> {100 * (sum(E.values()) + sum(d.values())) / sum(N.values()):.2f}% ({100 * sum(d.values()) / sum(N.values()):+.2f}, {lo:+.2f} to {hi:+.2f} over talks)")
    from eval.r6_diagnose_crops import EYE
    for k, nm in (('M', 'mouth out at times'), ('S', 'side view'), ('L', 'blurred'), ('F', 'fine')):
        z = [r['clip'] for r in q if EYE.get(r['clip']) == k]; print(f"  by eye {nm:20s} {len(z):3d} clips: {100 * sum(E[i] for i in z) / sum(N[i] for i in z):.1f}% -> {100 * sum(E[i] + d[i] for i in z) / sum(N[i] for i in z):.1f}%")
