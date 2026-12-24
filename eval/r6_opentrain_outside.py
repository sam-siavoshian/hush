"""Is anybody of a test list (r6/speed's eval/outside.jsonl) also in the training or tuning clips? Faces only; no lip model reads them.

    python eval/r6_opentrain_outside.py LIST.jsonl      # frames are held in memory, nothing of the videos is kept
Prints clip ids whose face, alone or averaged over the listed speaker, is closer than 0.50 to a person of a training or tuning talk.
"""
import os, sys, json, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT
import r6_opentrain_data as D
import r6_opentrain_faces as F


def frames(c):
    out = []
    for q in (.2, .4, .6, .8):
        for _ in range(3):
            b = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{c["start"] + q * (c["end"] - c["start"]):.2f}', '-i', c['media'], '-frames:v', '1', '-f', 'image2pipe', '-c:v', 'png', '-'], capture_output=True).stdout
            if b: out.append(cv2.imdecode(np.frombuffer(b, np.uint8), 1)); break
    return out


def largest(f, det):
    """The largest face with the margin our own face pictures have."""
    det.setInputSize((f.shape[1], f.shape[0])); r = det.detect(f)[1]
    if r is None: return None
    x, y, w, h = max(r, key=lambda z: z[2])[:4]; m = .3 * w
    return f[max(0, int(y - m)):int(y + h + m), max(0, int(x - m)):int(x + w + m)]


if __name__ == '__main__':
    cv2.setNumThreads(1); L = [json.loads(l) for l in open(sys.argv[1])]
    det = cv2.FaceDetectorYN.create(f'{OT}/models/yunet.onnx', '', (320, 320), 0.6); rec = cv2.FaceRecognizerSF.create(f'{OT}/models/sface.onnx', ''); W, no = {}, []
    with ThreadPoolExecutor(3) as ex:
        for c, fr in zip(L, ex.map(frames, L)):
            v = F.vector([g for g in (largest(f, det) for f in fr) if g is not None and g.size], det, rec)
            if v is None: no.append(c['id'])
            else: W[c['id']] = v
    V = dict(np.load(f'{OT}/faces.npz')); g = {}
    for c in D.clips():
        if c['split'] != 'held' and c['id'] in V and V[c['id']].any(): g.setdefault(c['talk'], []).append(c['id'])
    P = [(t, p) for t, ids in g.items() for p in F.people(ids, V)]; X = np.stack([np.sum([V[i] for i in p], 0) for _, p in P]); X /= np.linalg.norm(X, axis=1, keepdims=True)
    spk = {}
    for c in L:
        if c['id'] in W: spk.setdefault(c['speaker'], []).append(c['id'])
    M = {s: np.sum([W[i] for i in ids], 0) for s, ids in spk.items()}; best = {}; own = []
    for s, ids in spk.items():
        m = X @ (M[s] / np.linalg.norm(M[s])); own += [float(W[a] @ W[b]) for k, a in enumerate(ids) for b in ids[:k]]
        for i in ids: best[i] = (float((X @ W[i]).max()), float(m.max()), P[int(m.argmax())][0])
    b = np.array([x[:2] for x in best.values()]); print(len(L), 'clips,', len(spk), 'speakers;', len(P), 'people in', len(g), 'training and tuning talks; no face found:', no)
    print('closest person, 50/90/95/100%: single clips', np.percentile(b[:, 0], [50, 90, 95, 100]).round(2), 'speaker means', np.percentile(b[:, 1], [50, 90, 95, 100]).round(2), '| two clips of one listed speaker 5/50%', np.percentile(own, [5, 50]).round(2))
    for i, x in sorted(best.items(), key=lambda z: -max(z[1][:2]))[:12]: print(' ', i, 'clip %.2f speaker %.2f %s' % x)
    print('REMOVE:', [i for i, x in best.items() if max(x[:2]) > F.SAME] or 'none')
