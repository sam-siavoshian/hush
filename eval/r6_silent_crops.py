"""Mouth crops, landmarks and syllable times for the Audio-Visual Whisper Database in Chinese (Zhou, Anhui University;
Zenodo 17424107, CC BY 4.0): 10 speakers, 203 items each, the same items voiced and whispered, 1080p 30 fps.

  python eval/r6_silent_crops.py            # every clip on disk that has no crop yet; 4 processes; safe to run again

Out: /home/user/data/avw_crops/<speaker>_<normal|whisper>_<item>.npz  (v: T,96,96 at 25 fps; lm: T,68,2 in crop
coordinates; syl, t0, t1: pinyin syllables and their times in seconds)."""
import os, sys, glob, re, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
SRC, OUT = '/home/user/data/avw', '/home/user/data/avw_crops'


def textgrid(path):
    b = open(path, 'rb').read()
    t = b.decode('utf-16') if b[:2] in (b'\xfe\xff', b'\xff\xfe') else b.decode('utf8', 'replace')
    t = t.split('item [2]:')[0]
    return [(x.strip(), float(a), float(z)) for a, z, x in re.findall(r'xmin = ([\d.eE+-]+)\s+xmax = ([\d.eE+-]+)\s+text = "([^"]*)"', t) if x.strip()]


def one(avi):
    import cv2; cv2.setNumThreads(1)
    import silent_raw as R
    p = avi.split('/'); spk, mode, item = p[-4], p[-3], p[-2]
    out = f'{OUT}/{spk}_{mode}_{item}.npz'
    if os.path.exists(out): return None
    try:
        tg = textgrid(glob.glob(os.path.dirname(avi) + '/*.TextGrid')[0])
        c, lm = R.video_to_crops(avi)
        if c is None: return f'no face {avi}'
        np.savez(out[:-4] + '.tmp.npz', v=c, lm=lm, syl=np.array([x for x, _, _ in tg]), t0=np.array([a for _, a, _ in tg]), t1=np.array([b for _, _, b in tg]))
        os.replace(out[:-4] + '.tmp.npz', out)
    except Exception as e:
        return f'{avi}: {e!r}'


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    todo = [a for a in sorted(glob.glob(f'{SRC}/*/*/*/*.avi')) if not os.path.exists(f"{OUT}/{'_'.join(a.split('/')[-4:-1])}.npz")]
    print(len(todo), 'to do', flush=True)
    with mp.Pool(int(os.environ.get('NP', 4))) as pool:
        for r in pool.imap_unordered(one, todo, chunksize=4):
            if r: print(r, flush=True)
    print('have', len(glob.glob(f'{OUT}/*.npz')))
