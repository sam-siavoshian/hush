"""Cut every usable clip of the passing talks again exactly as freeze() will (shifted by the talk's lag) and measure the mouth's path."""
import sys, os, json; sys.path.insert(0, os.getcwd())
import numpy as np, cv2
import eval.r6_cohort_webcam_make as M
from eval import cohort as C
import eval.r6_cohort_find as F
S = '/home/user/data/share_out'; O = '/home/user/data/recut'; T = sys.argv[1].split(','); I = {t['id']: t for t in json.load(open(f'{M.W}/fill.json'))}; L = json.load(open(f'{S}/lag.json')); M.W = S; cv2.setNumThreads(1)
det = cv2.FaceDetectorYN.create(f'{C.DATA}/models/yunet.onnx', '', (640, 360), 0.7); rec = cv2.FaceRecognizerSF.create(f'{C.DATA}/models/sface.onnx', '')
keep = {}; real = C.crop_frames
def spy(fr, ts, lms=None): keep['lm'] = lms; return real(fr, ts, lms)
F.crop_frames = spy
for t in T:
    os.makedirs(f'{O}/{t}', exist_ok=True); d = L[t][0]; d = d if abs(d) >= .06 else 0.0; v = C.Video(I[t]['url'])
    for q in M.usable(t):
        p = f'{O}/{t}/{int(q["start"] * 100):07d}'
        if os.path.exists(p + '.json'): continue
        r = F.look(*v.frames(round(q['start'] + d, 2), round(q['end'] + d, 2)), det, rec, M.STILL); lm = keep.get('lm') or []; ok = [l for l in lm if l is not None]; out = dict(talk=t, start=q['start'], text=q['text'], ok='T' in r)
        if 'T' in r:
            a = np.array(ok); c = a[:, 48:68].mean(1); w = max(np.median(np.linalg.norm(a[:, 54] - a[:, 48], axis=1)), 1); x, y, bw, bh = r['box']
            out.update(jump=float(np.linalg.norm(np.diff(c, axis=0), axis=1).max() / w), mouth=[round(float(z), 1) for z in np.median(c, 0)], far=float(np.linalg.norm(c - np.median(c, 0), axis=1).max() / w), width=float(w), lost=len(lm) - len(ok), n=len(lm), box=[int(z) for z in r['box']], face=r['face'])
            np.save(p + '.npy', r['crops'])
        json.dump(out, open(p + '.json', 'w')); keep.clear()
    print(t, 'done', flush=True)
