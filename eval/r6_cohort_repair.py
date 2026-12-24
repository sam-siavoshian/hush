"""Finds clips whose mouth crops leave the face, and gives them a narrower search window ('box') in the list.

The landmark tracker looks for the face in a window five face widths wide (eval/cohort.py, track()). In some clips it jumps to an object
in the background although the face is in view. Found by r6/objective (eval/r6_objective_crops.py), whose measure is used here: between
neighbouring frames the mouth centre moves by more than one mouth width; speech stays under a quarter of that. A tracker that sits
on an object all the time does not jump, so the mouth must also lie inside the face that another detector (YuNet) sees.

  python eval/r6_cohort_repair.py scan   S02 S03 ...     # over built clips -> /home/user/data/cohort/bad.json
  python eval/r6_cohort_repair.py repair                 # tries windows of 3, 2.5 and 2 face widths; writes box, mean and 'repaired' into the list
Afterwards `cohort.py build` makes the repaired clips again. A clip that no window repairs is marked 'bad' and must be looked at. Of the 8 NASA clips
of 2026-12-23, 6 training clips got the split 'out' (4 shot cuts, 2 where every window fails), one test clip has one wrong frame of 226 and
stays, and one was a false alarm (the head moves a lot).
"""
import sys, os, json
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from eval import cohort as C
JUMP = 1.0


def jump(lm):
    """The largest step of the mouth centre between frames that have landmarks, in mouth widths. lm: (N, 68, 2), NaN where none."""
    lm = lm[~np.isnan(lm[:, 0, 0])]
    if len(lm) < 2: return 0.0
    m = lm[:, 48:68]; w = np.median(np.linalg.norm(m[:, 6] - m[:, 0], axis=1))
    return float(np.linalg.norm(np.diff(m.mean(1), axis=0), axis=1).max() / w)


def detector():
    import cv2
    return cv2.FaceDetectorYN.create(f'{C.DATA}/models/yunet.onnx', '', (224, 224), 0.6)


def outside(name, det, n=6):
    """In how many of n frames the mouth is not inside the face that YuNet finds (no face found counts too)."""
    import cv2
    z = np.load(C.face_path(name)); e = np.cumsum(z['n']); bad = 0
    for i in np.linspace(0, len(e) - 1, n).astype(int):
        g = cv2.imdecode(z['jpg'][e[i] - z['n'][i]:e[i]], 1); _, B = det.detect(g); m = z['landmarks'][i, 48:68].mean(0)
        if np.isnan(m[0]): continue
        bad += B is None or not any(b[0] <= m[0] <= b[0] + b[2] and b[1] + .4 * b[3] <= m[1] <= b[1] + 1.1 * b[3] for b in B)
    return bad


def scan(who):
    det = detector(); out = {}
    for s in who:
        k = 0
        for c in C.clips(s):
            if not C.ready(c['name']): continue
            j = jump(np.load(C.face_path(c['name']))['landmarks']); o = outside(c['name'], det); k += 1
            if j > JUMP or o >= 2: out[c['name']] = dict(jump=round(j, 2), outside=o, split=c['split'])
        print(s, k, 'clips', {n: v for n, v in out.items() if n.startswith(s)}, flush=True)
    json.dump(out, open(f'{C.DATA}/bad.json', 'w'), indent=0)


def repair():
    import cv2
    import eval.r6_cohort_find as F
    bad = json.load(open(f'{C.DATA}/bad.json')); det = cv2.FaceDetectorYN.create(f'{C.DATA}/models/yunet.onnx', '', (640, 360), 0.7)
    for path in (C.LIST, C.WEBCAM):
        d = C.cohort(path); todo = [c for v in d['speakers'].values() for c in v['clips'] if c['name'] in bad and 'repaired' not in c]
        if not todo: continue
        url = C.addresses(sorted({c['rec'] for c in todo})); V = {}
        for c in sorted(todo, key=lambda c: (c['rec'], c['start'])):
            if c['rec'] not in V: V.clear(); V[c['rec']] = C.Video(url[c['rec']])
            fr, ts = V[c['rec']].frames(c['start'], c['end']); H, W = fr[0].shape[:2]; bx = []; done = ''
            for f in fr[::max(1, len(fr) // 12)]:
                g = cv2.resize(f, (640, round(640 * H / W)), interpolation=cv2.INTER_AREA); det.setInputSize(g.shape[1::-1]); _, B = det.detect(g)
                if B is not None: bx.append(max(B, key=lambda b: b[2])[:4] * W / 640)
            for wide in (3, 2.5, 2) if bx else ():
                box = F.window(np.array(bx), W, H, wide); lms = C.track(fr, ts, box); lm = np.stack([np.full((68, 2), np.nan) if l is None else l for l in lms]); x, _ = C.crop_frames(fr, ts, lms)
                if x is None or jump(lm) > JUMP: continue
                m = np.nanmean(lm[:, 48:68].mean(1), 0); b = np.median(np.array(bx), 0)
                if not (b[0] <= m[0] <= b[0] + b[2] and b[1] + .4 * b[3] <= m[1] <= b[1] + 1.1 * b[3]): continue
                c.update(box=box, T=len(x), mean=round(float(x.mean()), 2), repaired=1); done = f'window {wide} faces, jump {bad[c["name"]]["jump"]} -> {jump(lm):.2f}'; break
            if not done: c['bad'] = 1
            print(c['name'], c['split'], done or 'NOT REPAIRED', flush=True)
        C.save(path, d)


if __name__ == '__main__':
    scan([s for g in sys.argv[2:] for s in (C.speakers(g) if g in C.GROUPS else [g])]) if sys.argv[1] == 'scan' else repair()
