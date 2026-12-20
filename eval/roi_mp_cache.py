"""Cache MediaPipe's full 478-point mesh for every frame of the evaluation clips (tracker in video mode, as in the app)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
import mediapipe as mp
from eval.roi_common import clip_list, read_frames, CACHE
from hush.landmarks import FaceLandmarks68

for which in sys.argv[1:]:
    for key, path, _ in clip_list(which):
        out = f'{CACHE}/mp/{key}.npz'
        if os.path.exists(out):
            continue
        fr, fps = read_frames(path)
        fl = FaceLandmarks68(video_mode=True); h, w = fr[0].shape[:2]; lm = np.full((len(fr), 478, 2), np.nan, np.float32)
        t0 = time.time()
        for i, f in enumerate(fr):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            res = fl.lm.detect_for_video(img, int(i / fps * 1000) + i)  # strictly increasing
            if res.face_landmarks:
                faces = [np.array([[p.x * w, p.y * h] for p in face], np.float32) for face in res.face_landmarks]
                k = int(np.argmax([np.linalg.norm(f_[33] - f_[263]) for f_ in faces]))
                lm[i] = faces[k]
        fl.close()
        np.savez(out, lm=lm, fps=fps, size=np.array([w, h]))
        print(key, len(fr), round((time.time() - t0) / len(fr) * 1000, 1), 'ms/frame', flush=True)
