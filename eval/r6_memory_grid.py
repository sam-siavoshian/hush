"""Lombard Grid front videos (Zenodo 3736465, CC BY 4.0) -> mouth crops with the app's own pipeline, one file per speaker.
  python eval/r6_memory_grid.py [workers]      # resumable; /home/user/data/lombardgrid/front.zip must be there
"""
import os, sys, re, zipfile, tempfile, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from multiprocessing import Pool
ROOT = '/home/user/data/lombardgrid'; OUT = f'{ROOT}/crops'
W = dict(verb=dict(b='BIN', l='LAY', p='PLACE', s='SET'), color=dict(b='BLUE', g='GREEN', r='RED', w='WHITE'),
         prep=dict(a='AT', b='BY', i='IN', w='WITH'),
         digit=dict(zip('z123456789', 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split())),
         adv=dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON'))


def text(c):
    return ' '.join([W['verb'][c[0]], W['color'][c[1]], W['prep'][c[2]], c[3].upper(), W['digit'][c[4]], W['adv'][c[5]]])


def files():
    by = collections.defaultdict(list)
    for n in sorted(zipfile.ZipFile(f'{ROOT}/front.zip').namelist()):
        m = re.search(r'(s\d+)_([lp])_(\w{6})\.mov$', n)
        if m: by[m.group(1)].append((n, m.group(2), m.group(3)))
    return by


def one(spk):
    out = f'{OUT}/{spk}.npz'
    if os.path.exists(out): return spk, 0
    cv2.setNumThreads(1)
    from eval.e2e_cremad import HushPipeline, read_video
    z = zipfile.ZipFile(f'{ROOT}/front.zip'); d = {}
    with tempfile.TemporaryDirectory() as t:
        for n, cond, code in files()[spk]:
            p = f'{t}/c.mov'; open(p, 'wb').write(z.read(n))
            fr, fps = read_video(p); hp = HushPipeline(); c = hp.crops(fr, fps); hp.fl.close()
            if c is not None and len(c) >= 10: d[f'{code}_{cond}'] = c
    np.savez(out + '.tmp.npz', **d); os.replace(out + '.tmp.npz', out)
    return spk, len(d)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    spk = sorted(files(), key=lambda s: int(s[1:]))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4, maxtasksperchild=1) as p:
        for s, n in p.imap_unordered(one, spk): print(s, n, flush=True)
