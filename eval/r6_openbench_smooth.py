"""Does the smoothing of the face landmarks (hush/roi.py, window_margin 12: 6 frames to each side) cost accuracy? The same dev
clips, cropped from the source picture with less and more smoothing, read by both models. A question from r6/diagnose.

  python eval/r6_openbench_smooth.py crop | decode | report
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, meta, as_camera, cut, read_run, wer_table, decode
MARGINS = (0, 4, 12, 24)   # 12 is the app
D = f'{DATA}/smooth'


def crop(c):
    import cv2
    from hush.landmarks import FaceLandmarks68
    from hush.roi import mouth_crops, resample_to_25fps
    if all(os.path.exists(f'{D}/{c["id"]}.{m}.npy') for m in MARGINS): return
    f, fps = as_camera(*cut(f'{DATA}/clips/{c["id"]}.mp4', 0, 60)); tr = FaceLandmarks68(); ts = np.arange(len(f)) / fps
    L = [tr.track(cv2.cvtColor(x, cv2.COLOR_BGR2RGB), t * 1000)[0] for x, t in zip(f, ts)]; tr.close(); sel = resample_to_25fps(ts)
    for m in MARGINS: np.save(f'{D}/{c["id"]}.{m}.npy', mouth_crops([cv2.cvtColor(f[i], cv2.COLOR_BGR2GRAY) for i in sel], [L[i] for i in sel], window_margin=m))


if __name__ == '__main__':
    os.makedirs(D, exist_ok=True); C = meta('dev')
    if sys.argv[1] == 'crop':
        from multiprocessing import get_context
        with get_context('spawn').Pool(4) as p: p.map(crop, C, chunksize=4)
    elif sys.argv[1] == 'decode':
        for m in MARGINS: decode('dev', 'both', f'{DATA}/runs/smooth_{m}.jsonl', [dict(c, crops=np.load(f'{D}/{c["id"]}.{m}.npy')) for c in C])
    else:
        b = read_run(f'{DATA}/runs/smooth_12.jsonl')
        for m in MARGINS: print('\nwindow margin', m, '(the app)' if m == 12 else ''); wer_table(read_run(f'{DATA}/runs/smooth_{m}.jsonl'), None if m == 12 else b)
