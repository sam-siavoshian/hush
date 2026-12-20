"""Cache FAN 68-point landmarks (pip face-alignment: S3FD box + 2D-FAN-4; the detector family Auto-AVSR's training
crops came from) on every 4th of the 25 fps frames the app would use (STEP; the official preprocessing averages
landmarks over 13 frames, so the systematic difference to MediaPipe is what matters and it changes slowly). Slow
(1-3 s/frame on one busy core), resumable, any prefix of the clip order is balanced across speakers.  python eval/roi_fan_cache.py cremad:3 mead_test"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2, torch
torch.set_num_threads(1)
import face_alignment
from eval.roi_common import clip_list, read_frames, CACHE
from hush.roi import resample_to_25fps

STEP = int(os.environ.get('FAN_STEP', 4))
fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device='cpu', face_detector='sfd')
lists = []
for a in sys.argv[1:]:
    w, _, s = a.partition(':')
    lists.append(clip_list(w)[::int(s or 1)])
order = [c for i in range(max(map(len, lists))) for l in lists if i < len(l) for c in [l[i]]]
for key, path, _ in order:
    out = f'{CACHE}/fan/{key}.npz'
    if os.path.exists(out):
        continue
    fr, fps = read_frames(path)  # same frames as the MediaPipe cache
    sel = resample_to_25fps(np.arange(len(fr)) / fps)
    h, w = fr[0].shape[:2]; s = 360 / h; t0 = time.time()
    boxes = {}
    for i in sorted({int(sel[0]), int(sel[-1])}):  # S3FD is slow: 2 frames, at 360p
        small = cv2.cvtColor(cv2.resize(fr[i], None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        d = fa.face_detector.detect_from_image(small.copy())
        if d:
            boxes[i] = max(d, key=lambda b: (b[2] - b[0]) + (b[3] - b[1]))[:4] / s
    lm = np.full((len(sel), 68, 2), np.nan, np.float32)
    if boxes:
        ks = sorted(boxes); B = np.stack([boxes[k] for k in ks])
        for j, i in enumerate(sel):
            if j % STEP and j != len(sel) - 1:
                continue
            box = np.array([np.interp(i, ks, B[:, c]) for c in range(4)])
            p = fa.get_landmarks_from_image(cv2.cvtColor(fr[i], cv2.COLOR_BGR2RGB), detected_faces=[np.append(box, 1.0)])
            if p:
                lm[j] = p[0]
    np.savez(out, lm=lm, sel=sel, fps=fps, size=np.array([w, h]))
    print(key, len(sel), round((time.time() - t0) / len(sel), 2), 's/frame', flush=True)
