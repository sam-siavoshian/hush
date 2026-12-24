"""Contact sheets for the by-eye part of docs/research/r7_long.md: is something in front of the mouth? Long stretches and as many control windows, shuffled, numbered, without text or result.
  python eval/r7_long_look.py DIR       # sheet_*.png and key.json (which number is what: opened only after the labels are written down)"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from eval.r7_long_force import places, right
from eval.r7_long_measure import FILES, LONG


def pieces(name='vote'):
    """[(clip, first word, end word, long stretch?)]: the long stretches with true words in them, and the controls (runs read right, in windows of five)"""
    d = json.load(open(f'{FILES}/{name}.json')); out = []
    for i, r in sorted(d.items()):
        a, b = r['ref'].split(), r['hyp'].split()
        out += [(i, s, e, True, max(e - s, y - x)) for (s, e), (x, y) in places(a, b) if max(e - s, y - x) >= 5]; ok = np.r_[right(a, b), False]; s = 0
        for k, v in enumerate(ok):
            if not v:
                out += [(i, q, q + 5, False, 0) for q in range(s, k - 4, 5)]; s = k + 1
    return out


def main(out):
    from eval.openbench import DATA, as_camera
    os.makedirs(out, exist_ok=True); P = pieces(); g = np.random.default_rng(0); L = [p for p in P if p[3]]; C = [p for p in P if not p[3]]; C = [C[k] for k in g.permutation(len(C))[:len(L)]]
    A = L + C; A = [A[k] for k in g.permutation(len(A))]; json.dump([list(p[:4]) for p in A], open(out + '/key.json', 'w')); rows = []
    for n, (i, s, e, *_) in enumerate(A):
        W = json.load(open(f'{LONG}/sound_{i}.json'))['words']; e = max(e, s + 1); t0, t1 = W[min(s, len(W) - 1)][0], W[min(e, len(W)) - 1][1]; v = cv2.VideoCapture(f'{DATA}/clips/{i}.mp4'); fps = v.get(cv2.CAP_PROP_FPS); fr = []
        while (r := v.read())[0]: fr.append(r[1])
        fr, fps = as_camera(fr, fps); m = np.load(f'{LONG}/frames_{i}.npz')['m']; from hush.landmarks import FaceLandmarks68; fl = FaceLandmarks68(video_mode=False); row = []
        for t in np.linspace(max(0, t0), max(t0 + .1, t1), 8):
            f = fr[min(len(fr) - 1, max(0, int(t * fps)))]; l = fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))[0]
            if l is None: row.append(cv2.resize(f, (150, 150))); continue
            c = l[48:68].mean(0); w = 1.5 * np.linalg.norm(l[54] - l[48]) + 1; x, y = int(c[0]), int(c[1]); w = int(w); q = cv2.copyMakeBorder(f, w, w, w, w, cv2.BORDER_CONSTANT)[max(0, y):y + 2 * w, max(0, x):x + 2 * w]; row.append(cv2.resize(q, (150, 150)))
        fl.close(); row = np.hstack(row); cv2.putText(row, str(n), (3, 24), 0, .8, (0, 255, 255), 2); rows.append(row)
    for k in range(0, len(rows), 9): cv2.imwrite(f'{out}/sheet_{k // 9:02d}.jpg', np.vstack(rows[k:k + 9]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(len(L), 'long', len(C), 'controls', len(range(0, len(rows), 9)), 'sheets')


if __name__ == '__main__': main(sys.argv[1])
