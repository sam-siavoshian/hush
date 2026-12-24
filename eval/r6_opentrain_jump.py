"""Did the landmark tracker ever leave the face in a training clip? (hush.quality.face_jump needs landmarks, which are not kept.)

The harvest already drops a clip whose whole face moves more than 0.6 eye distances between two frames. Here: the spread of that stored
number, and a second look without the tracker: YuNet must find a face in the middle of the stored face crop, in every 5th frame."""
import os, sys, json
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
import r6_opentrain_data as D
from r6_opentrain_harvest import OT, load
if __name__ == '__main__':
    cv2.setNumThreads(1); det = cv2.FaceDetectorYN.create(f'{OT}/models/yunet.onnx', '', (256, 256), 0.5); rows = []
    C = [dict(c, split=s) for s in ('train', 'dev') for c in D.clips(s)]; by = {}
    for c in C: by.setdefault(c['talk'], []).append(c)
    for t, cs in sorted(by.items()):
        F = {m['k']: f for m, f in load(f'{OT}/clips/{t}.npz', faces=True)}
        for c in cs:
            miss, sizes, f = 0, [], F[c['k']][::5]
            for g in f:
                r = det.detect(cv2.cvtColor(cv2.resize(g, (256, 256)), cv2.COLOR_GRAY2BGR))[1]
                r = [] if r is None else [x for x in r if abs(x[0] + x[2] / 2 - 128) < 60 and abs(x[1] + x[3] / 2 - 128) < 60]
                miss += not r; sizes += [max(x[3] for x in r)] if r else []
            rows.append((c['id'], c['split'], float(c['jump']), miss / len(f), float(max(sizes) / min(sizes)) if sizes else 9.0))
    j, m, s = (np.array([r[i] for r in rows], float) for i in (2, 3, 4))
    print(len(rows), 'clips; largest step, eye distances: 50/95/99/100%', np.percentile(j, [50, 95, 99, 100]).round(2)); print('share of frames without a face: 90/99/100%', np.percentile(m, [90, 99, 100]).round(2), '| largest/smallest face: 50/95/99/100%', np.percentile(s, [50, 95, 99, 100]).round(2))
    bad = [r for r in rows if r[3] > .15 or r[4] > 1.6 or r[2] > .45]; print(len(bad), 'to look at'); json.dump(bad, open(f'{OT}/jump_look.json', 'w')); [print(' ', *r) for r in sorted(bad, key=lambda r: -r[3])[:25]]
