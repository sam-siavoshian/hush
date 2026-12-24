"""Group segments by speaker, only so that no speaker is in two parts of the data and intervals can resample speakers.
One frame per segment -> YuNet + SFace (OpenCV zoo, MIT / Apache 2.0) -> average-link clusters. Writes anonymous numbers
(meta/spk.json); no face picture or embedding is stored. Then picks sentences and splits them into parts.
  python eval/r6_frames_speakers.py [--split]"""
import argparse, json, os, sys, subprocess, urllib.request, concurrent.futures as cf, collections, glob
import numpy as np, cv2
D = '/home/user/data/fps'; RATE = 60000 / 1001; Z = 'https://huggingface.co/opencv/'


def model(repo, f):
    p = f'{D}/{f}'
    if not os.path.exists(p): urllib.request.urlretrieve(f'{Z}{repo}/resolve/main/{f}', p)
    return p


def frame(url, t):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.3f}', '-i', url, '-frames:v', '1', '-vf', 'scale=1280:720:flags=area', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-'], capture_output=True, timeout=90).stdout
    return np.frombuffer(r, np.uint8).reshape(720, 1280, 3) if len(r) == 1280 * 720 * 3 else None


def embed():
    det = cv2.FaceDetectorYN.create(model('face_detection_yunet', 'face_detection_yunet_2023mar.onnx'), '', (1280, 720), .6)
    rec = cv2.FaceRecognizerSF.create(model('face_recognition_sface', 'face_recognition_sface_2021dec.onnx'), '')
    E = {}; J = []
    for f in glob.glob(f'{D}/win/*.json'):
        w = json.load(open(f)); J += [(f"{w['k']}_{j}", w['url'], w['start'] + q * a / RATE + (1 - q) * b / RATE) for j, (a, b) in enumerate(w['segs']) for q in (.3, .7)]
    with cf.ThreadPoolExecutor(10) as ex:
        for (k, u, t), im in zip(J, ex.map(lambda x: frame(x[1], x[2]), J)):
            if im is None: continue
            fs = det.detect(im)[1]
            if fs is None: continue
            fs = max(fs, key=lambda x: x[2] * x[3]); v = rec.feature(rec.alignCrop(im, fs))[0]; E.setdefault(k, []).append(v / np.linalg.norm(v))
    return {k: np.mean(v, 0) for k, v in E.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--thr', type=float, default=.36); a = ap.parse_args()
    from scipy.cluster.hierarchy import linkage, fcluster
    E = embed(); K = sorted(E); X = np.stack([E[k] / np.linalg.norm(E[k]) for k in K]); S = X @ X.T; iu = np.triu_indices(len(K), 1)
    Zl = linkage(X, 'average', metric='cosine'); C = fcluster(Zl, 1 - a.thr, 'distance'); print(len(K), 'segments', len(set(C)), 'speakers', collections.Counter(C).most_common(8))
    print('similarity histogram', np.histogram(S[iu], np.arange(-.3, 1.01, .1))[0])
    json.dump({k: int(c) for k, c in zip(K, C)}, open(f'{D}/meta/spk.json', 'w'))
