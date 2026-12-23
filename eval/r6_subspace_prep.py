"""Mouth crops (the app's own pipeline) for the open data of the subspace study.

  python eval/r6_subspace_prep.py lombard --shard 0/4     # Lombard Grid front videos, CC BY 4.0, Zenodo 3736465
  python eval/r6_subspace_prep.py cremad  --shard 0/4     # CREMA-D, ODbL, authors' GitHub (evaluation only)

One .npz per speaker in $HUSH_DATA/subspace/<set>/<speaker>.npz: v0, v1, ... (T,96,96 uint8), text, name.
Safe to stop and run again: finished speakers are skipped.
"""
import argparse, glob, os, random, re, sys, tempfile, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
D = os.environ.get('HUSH_DATA', '/home/user/data')
GRID = [dict(b='BIN', l='LAY', p='PLACE', s='SET'), dict(b='BLUE', g='GREEN', r='RED', w='WHITE'),
        dict(a='AT', b='BY', i='IN', w='WITH'), None,
        dict(zip('z123456789', 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split())),
        dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON')]


def grid_text(code):
    return ' '.join(g[c] if g else c.upper() for g, c in zip(GRID, code))


def lombard_items(per):
    z = zipfile.ZipFile(f'{D}/lombard/front.zip'); by = {}
    for n in sorted(z.namelist()):
        m = re.search(r'(s\d+)_([lp])_(\w{6})\.(mov|mp4|avi)$', n)
        if m and '__MACOSX' not in n:
            by.setdefault(m[1], {}).setdefault(m[2], []).append((n, m[3]))
    for s in sorted(by, key=lambda s: int(s[1:])):
        for v in by[s].values():   # the same sentences for both conditions, in random order (by name they all start with BIN)
            random.Random(s).shuffle(v)
        out = []
        for i in range(per):   # plain and Lombard speech in turn
            for c in 'pl':
                if i < len(by[s].get(c, [])):
                    n, code = by[s][c][i]
                    out.append((n, grid_text(code), lambda n=n: z.read(n)))
        yield s, out


def cremad_items(per):
    from eval.e2e_cremad import SENT
    fs = sorted(glob.glob(f'{D}/cremad/*.flv'))
    for s in sorted({os.path.basename(f)[:4] for f in fs}):
        yield s, [(os.path.basename(f)[:-4], SENT[os.path.basename(f).split('_')[1]], lambda f=f: open(f, 'rb').read())
                  for f in fs if os.path.basename(f).startswith(s)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('set', choices=['lombard', 'cremad'])
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--per', type=int, default=30, help='Lombard Grid: clips per condition')
    a = ap.parse_args(); k, n = map(int, a.shard.split('/')); cv2.setNumThreads(1)
    from eval.e2e_cremad import HushPipeline, read_video
    hp = HushPipeline(); out = f'{D}/subspace/{a.set}'; os.makedirs(out, exist_ok=True)
    for j, (spk, items) in enumerate({'lombard': lombard_items, 'cremad': cremad_items}[a.set](a.per)):
        p = f'{out}/{spk}.npz'
        if j % n != k or os.path.exists(p):
            continue
        arr, text, names = {}, [], []
        for name, t, read in items:
            with tempfile.NamedTemporaryFile(suffix=os.path.splitext(name)[1] or '.flv') as f:
                f.write(read()); f.flush(); fr, fps = read_video(f.name)
            c = hp.crops(fr, fps) if fr else None
            if c is not None and len(c) >= 10:
                arr[f'v{len(text)}'] = c; text.append(t); names.append(name)
        np.savez(p + '.tmp.npz', text=np.array(text), name=np.array(names), **arr); os.replace(p + '.tmp.npz', p)
        print(spk, len(text), 'of', len(items), 'mean frames', round(np.mean([len(arr[f'v{i}']) for i in range(len(text))]), 1), flush=True)


if __name__ == '__main__':
    main()
