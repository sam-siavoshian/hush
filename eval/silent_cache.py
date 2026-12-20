"""One-off: LRS3 test clips from the parquet into a compact per-split .npz (the parquet reader needs ~8 GB via to_pylist)."""
import sys, numpy as np, pyarrow.parquet as pq
OUT = '/home/user/data/silent'
t = pq.read_table('/home/user/data/lrs3test/p0.parquet', columns=['video', 'label'])
vid = t.column('video').combine_chunks(); lab = t.column('label').to_pylist()
off = vid.offsets.to_numpy()                      # clip -> frame range
flat = vid.values.values.values.to_numpy(zero_copy_only=False)   # all pixels
frames = flat.reshape(-1, 96, 96).astype(np.uint8)
print(frames.shape, len(lab))
for name, o, n in (('A', 0, 200), ('B', 300, 200), ('C', 200, 100), ('D', 500, 161)):
    d = {f'v{i}': frames[off[o + i]:off[o + i + 1]] for i in range(n)}
    np.savez(f'{OUT}/lrs3_{name}.npz', labels=np.array([l.upper() for l in lab[o:o + n]]), **d)
    print(name, n)
