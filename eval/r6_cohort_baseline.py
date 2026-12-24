"""Machine check: read LRS3 test clips as the app does (both models, beam 20, 8-bit decoder) and time each part.

  python eval/r6_cohort_baseline.py [--n 30] [--offset 0] [--full-precision]
"""
import sys, os, time, json, argparse, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np, pyarrow.parquet as pq
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL
from hush.trainer import word_errors

ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=30); ap.add_argument('--offset', type=int, default=0)
ap.add_argument('--full-precision', action='store_true'); ap.add_argument('--show', action='store_true')
a = ap.parse_args(); torch.set_num_threads(os.cpu_count())
clips, i = [], 0
for b in pq.ParquetFile('/home/user/data/lrs3test/p0.parquet').iter_batches(batch_size=5, columns=['video', 'label']):  # small batches: the whole table needs several GB
    for r in b.to_pylist():
        if a.offset <= i < a.offset + a.n:
            clips.append((np.array(r['video'], dtype=np.uint8), r['label'].upper().strip()))
        i += 1
    if i >= a.offset + a.n:
        break
t = time.time(); rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=not a.full_precision); load = time.time() - t
assert rec.voting, 'the second model is missing'
err = words = frames = 0; te = td = 0.0
for v, ref in clips:
    t = time.time(); e = rec.encode(v); te += time.time() - t
    t = time.time(); h = rec.decode(e); td += time.time() - t
    h = h[0]['text'] if h else ''; err += word_errors(ref, h); words += len(ref.split()); frames += len(v)
    if a.show: print('REF', ref, '\nHYP', h, flush=True)
print(json.dumps(dict(n=len(clips), offset=a.offset, wer=round(err / words, 4), errors=err, words=words, seconds_of_video=round(frames / 25 / len(clips), 2),
                      encode_s=round(te / len(clips), 2), decode_s=round(td / len(clips), 2), load_s=round(load, 1), quantized=not a.full_precision,
                      peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1), cpus=os.cpu_count())))
