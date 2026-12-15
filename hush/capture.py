"""Camera capture on its own thread. Every frame keeps its real capture timestamp, so the
recognizer can resample to exactly 25 fps no matter what rate the webcam actually delivers."""
import threading, time
import cv2


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f'Cannot open camera {index}. On macOS, allow camera access for your terminal in System Settings > Privacy.')
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self._lock = threading.Condition()
        self._frame, self._t, self._seq = None, 0.0, 0
        self._running = True
        self._th = threading.Thread(target=self._loop, daemon=True); self._th.start()

    def _loop(self):
        while self._running:
            ok, f = self.cap.read()
            t = time.monotonic()
            if not ok:
                time.sleep(0.01); continue
            with self._lock:
                self._frame, self._t, self._seq = f, t, self._seq + 1
                self._lock.notify_all()

    def read(self, last_seq=0, timeout=1.0):
        """Block until a frame newer than last_seq arrives. Returns (seq, t, bgr_frame)."""
        with self._lock:
            self._lock.wait_for(lambda: self._seq > last_seq or not self._running, timeout)
            return self._seq, self._t, self._frame

    def close(self):
        self._running = False
        self._th.join(timeout=1)
        self.cap.release()


class VideoFileCamera:
    """Plays a video file as if it were a live camera (real timestamps from the file's fps). For testing."""
    def __init__(self, path, realtime=False):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.i = 0; self.realtime = realtime; self.t0 = time.monotonic(); self.done = False

    def read(self, last_seq=0, timeout=1.0):
        ok, f = self.cap.read()
        if not ok:
            self.done = True
            return last_seq, 0.0, None
        t = self.t0 + self.i / self.fps
        if self.realtime:
            time.sleep(max(0.0, t - time.monotonic()))
        self.i += 1
        return self.i, t, f

    def close(self):
        self.cap.release()
