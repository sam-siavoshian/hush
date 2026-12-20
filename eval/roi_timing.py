"""CPU time (not wall time: the test machine is shared) of the per-frame input work: MediaPipe tracking at 720p,
and the crop step per 25 fps frame, for the variants considered."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from eval.roi_common import *
from eval.roi_sweep import make_crops, V
from hush.landmarks import FaceLandmarks68
from hush.roi import mouth_crops, resample_to_25fps
import hush.roi as R

key, path, _ = clip_list('mead_test')[0]
fr, fps = read_frames(path)
fl = FaceLandmarks68(video_mode=True)
rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in fr]
t = time.process_time(); lms = [fl.track(x, i * 33.4)[0] for i, x in enumerate(rgb)]; t_mp = (time.process_time() - t) / len(fr)
gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in fr]; ts = np.arange(len(fr)) / fps
res = dict(exp='timing_cpu_ms_per_frame', frame=list(fr[0].shape[:2]), mediapipe_track=round(t_mp * 1000, 2))
sel = resample_to_25fps(ts)
for name, fn in (('mouth_crops_nearest', lambda: mouth_crops([gray[i] for i in sel], [lms[i] for i in sel])),
                 ('resample_blend+mouth_crops', (lambda: mouth_crops(*R.resample_frames(ts, gray, lms))) if hasattr(R, 'resample_frames') else None)):
    if fn is None:
        continue
    t = time.process_time()
    for _ in range(3):
        out = fn()
    res[name] = round((time.process_time() - t) / 3 / len(out) * 1000, 2)
log(res)
