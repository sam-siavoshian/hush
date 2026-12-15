"""Face landmarks with MediaPipe FaceLandmarker (478 pts), mapped to the iBUG 68-point layout
that the Auto-AVSR model's preprocessing was built around."""
import os
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# iBUG-68 index -> MediaPipe FaceMesh index
MP_TO_68 = np.array([
    127, 234, 93, 132, 58, 172, 136, 150, 152, 377, 365, 397, 288, 361, 323, 454, 356,   # jaw 0-16
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,                                        # brows 17-26
    168, 197, 5, 4, 75, 97, 2, 326, 305,                                                  # nose 27-35
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,                            # eyes 36-47
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,                                  # outer lips 48-59
    78, 82, 13, 312, 308, 317, 14, 87,                                                    # inner lips 60-67
])

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'face_landmarker.task')


class FaceLandmarks68:
    """Per-frame landmark tracker. Use .track(rgb, t_ms) for live/video streams."""

    def __init__(self, model_path=DEFAULT_MODEL, video_mode=True):
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
            num_faces=3, min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5, min_tracking_confidence=0.5,
            output_face_blendshapes=True)
        self.lm = vision.FaceLandmarker.create_from_options(opts)
        self.video_mode = video_mode
        self._last_t = -1

    def track(self, rgb, t_ms=None):
        """Returns (68x2 float array in pixels or None, blendshapes dict or None)."""
        h, w = rgb.shape[:2]
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.video_mode:
            t = int(t_ms) if t_ms is not None else self._last_t + 40
            t = max(t, self._last_t + 1)  # MediaPipe requires strictly increasing timestamps
            self._last_t = t
            res = self.lm.detect_for_video(img, t)
        else:
            res = self.lm.detect(img)
        if not res.face_landmarks:
            return None, None
        # several people in view: follow the closest (largest) face, which is the user at the keyboard
        faces = [np.array([[p[i].x * w, p[i].y * h] for i in MP_TO_68], dtype=np.float64) for p in res.face_landmarks]
        sizes = [np.linalg.norm(f[36:42].mean(0) - f[42:48].mean(0)) for f in faces]
        k = int(np.argmax(sizes)); xy = faces[k]
        bs = {c.category_name: c.score for c in res.face_blendshapes[k]} if res.face_blendshapes else None
        return xy, bs

    def close(self):
        self.lm.close()
