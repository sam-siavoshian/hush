"""Stream the LRS3 test parquet once and keep only the evaluation clips (A = 0-199, B = 300-499) as a small pickle,
so experiments don't hold the whole decoded parquet (~5.5 GB of Python lists) in memory. Same rows/labels as
eval/bench.py load_clips(n, offset)."""
import os, pickle
import numpy as np, pyarrow.parquet as pq
OUT = '/home/user/data/usr/clips_{}.pkl'
SPLITS = {'A': (0, 200), 'B': (300, 200)}


def build(path='/home/user/data/lrs3test/p0.parquet'):
    want = {k: range(o, o + n) for k, (o, n) in SPLITS.items()}
    got = {k: [] for k in SPLITS}; i = 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=8, columns=['video', 'label']):
        for r in b.to_pylist():
            for k, rg in want.items():
                if i in rg: got[k].append((np.array(r['video'], dtype=np.uint8), r['label'].upper()))
            i += 1
    for k in SPLITS:
        pickle.dump(got[k], open(OUT.format(k), 'wb'))


def load(k):
    if not os.path.exists(OUT.format(k)): build()
    return pickle.load(open(OUT.format(k), 'rb'))


if __name__ == '__main__':
    build(); print({k: len(load(k)) for k in SPLITS})
