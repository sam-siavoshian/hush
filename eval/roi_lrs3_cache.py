"""One-time: unpack the LRS3 test parquet into per-clip .npy (the parquet is one row group; reading it through
Python lists needs many GB). Run under the heavy lock."""
import json, numpy as np, pyarrow.parquet as pq
t = pq.read_table('/home/user/data/lrs3test/p0.parquet', columns=['video', 'label'])
labels = [s.upper() for s in t.column('label').to_pylist()]
json.dump(labels, open('/home/user/data/roi/lrs3/labels.json', 'w'))
i = 0
for ch in t.column('video').chunks:
    off = ch.offsets.to_numpy()
    flat = ch.values.values.values.to_numpy(zero_copy_only=False)
    for r in range(len(ch)):
        T = off[r + 1] - off[r]
        np.save(f'/home/user/data/roi/lrs3/{i}.npy', flat[off[r] * 9216:off[r + 1] * 9216].reshape(T, 96, 96)); i += 1
print(i)
