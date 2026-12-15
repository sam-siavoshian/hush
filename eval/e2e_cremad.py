"""End-to-end test on real full-face video (CREMA-D, 29.97 fps, 480x360):
original Chaplin capture+preprocessing vs the new Hush pipeline."""
import sys, os, json, time, glob, argparse, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2, torch, jiwer
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from eval.bench import Model
from hush.landmarks import FaceLandmarks68
from hush.roi import mouth_crops, resample_to_25fps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENT = {'IEO': "IT'S ELEVEN O'CLOCK", 'TIE': 'THAT IS EXACTLY WHAT HAPPENED', 'IOM': "I'M ON MY WAY TO THE MEETING",
        'IWW': 'I WONDER WHAT THIS IS ABOUT', 'TAI': 'THE AIRPLANE IS ALMOST FULL', 'MTI': 'MAYBE TOMORROW IT WILL BE COLD',
        'IWL': 'I WOULD LIKE A NEW ALARM CLOCK', 'ITH': "I THINK I HAVE A DOCTOR'S APPOINTMENT", 'DFA': "DON'T FORGET A JACKET",
        'ITS': "I THINK I'VE SEEN THIS BEFORE", 'TSI': 'THE SURFACE IS SLICK', 'WSI': "WE'LL STOP IN A COUPLE OF MINUTES"}


def read_video(path):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    return frames, fps


class ChaplinEmulation:
    """Reproduces chaplin.py capture (res/3, JPEG q25 gray, 16 fps, mp4v) + its mediapipe preprocessing."""
    def __init__(self):
        from pipelines.detectors.mediapipe.video_process import VideoProcess
        self.vp = VideoProcess(convert_gray=True)
        opts = vision.FaceDetectorOptions(base_options=mp_python.BaseOptions(model_asset_path=os.path.join(ROOT, 'models/blaze_face_short_range.tflite')), min_detection_confidence=0.5)
        self.det = vision.FaceDetector.create_from_options(opts)

    def crops(self, frames, fps):
        h, w = frames[0].shape[:2]; size = (w // 3, h // 3)
        n16 = int(len(frames) / fps * 16)
        idx = np.round(np.linspace(0, len(frames) - 1, n16)).astype(int)
        tmp = tempfile.mktemp(suffix='.mp4')
        out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), 16, size, False)
        for i in idx:
            f = cv2.resize(frames[i], size, interpolation=cv2.INTER_AREA)
            _, b = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 25])
            out.write(cv2.imdecode(b, cv2.IMREAD_GRAYSCALE))
        out.release()
        import av
        with av.open(tmp) as c: vid = np.stack([fr.to_ndarray(format='rgb24') for fr in c.decode(video=0)])
        os.remove(tmp)
        lms = []
        for fr in vid:
            r = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr)))
            if not r.detections: lms.append(None); continue
            kp = r.detections[0].keypoints; ih, iw = fr.shape[:2]
            lms.append(np.array([[int(kp[k].x * iw), int(kp[k].y * ih)] for k in range(4)]))
        if all(l is None for l in lms): return None
        return self.vp(vid, lms)


class HushPipeline:
    def __init__(self):
        self.fl = None

    def crops(self, frames, fps, scale=1.0):
        self.fl = FaceLandmarks68(video_mode=True)  # fresh tracker per clip
        ts = np.arange(len(frames)) / fps
        lms, grays = [], []
        for i, f in enumerate(frames):
            if scale != 1.0:
                f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            xy, _ = self.fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), ts[i] * 1000)
            lms.append(xy); grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        sel = resample_to_25fps(ts)
        return mouth_crops([grays[i] for i in sel], [lms[i] for i in sel])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=180)
    ap.add_argument('--pipes', default='chaplin,hush'); ap.add_argument('--stride', type=int, default=1); ap.add_argument('--offset', type=int, default=0); ap.add_argument('--tag', default='e2e')
    a = ap.parse_args(); torch.set_num_threads(4)
    files = sorted(glob.glob('/home/user/data/cremad/*.flv'))[a.offset::a.stride][:a.n]
    model = Model()
    pipes = {}
    if 'chaplin' in a.pipes: pipes['chaplin'] = ChaplinEmulation()
    if 'hush' in a.pipes: pipes['hush'] = HushPipeline()
    res = {k: [] for k in pipes}
    for fp in files:
        ref = SENT[os.path.basename(fp).split('_')[1]]
        frames, fps = read_video(fp)
        for k, p in pipes.items():
            c = p.crops(frames, fps)
            hyp = model(c) if c is not None and len(c) > 0 else ''
            res[k].append((ref, hyp, os.path.basename(fp)))
            if k == 'hush': np.save(f'/home/user/data/cremad_crops/{os.path.basename(fp)[:-4]}.npy', c) if c is not None else None
        print(os.path.basename(fp), ' | '.join(f'{k}: {res[k][-1][1]}' for k in pipes), flush=True)
    for k in pipes:
        refs = [r for r, _, _ in res[k]]; hyps = [h if h else '<empty>' for _, h, _ in res[k]]
        w = jiwer.wer(refs, hyps); sacc = np.mean([r == h for r, h, _ in res[k]])
        out = dict(tag=f'{a.tag}_{k}', n=len(refs), wer=round(w, 4), word_acc=round(1 - w, 4), sentence_exact=round(float(sacc), 4))
        print(json.dumps(out))
        with open(os.path.join(ROOT, 'eval/results.jsonl'), 'a') as f: f.write(json.dumps(out) + '\n')
        with open(os.path.join(ROOT, f'eval/hyps_{a.tag}_{k}.json'), 'w') as f: json.dump(res[k], f, indent=0)
