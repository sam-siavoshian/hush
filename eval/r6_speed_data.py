"""Test clips for the speed work: mouth crops and both encoders' outputs, cached.

    python eval/r6_speed_data.py      # needs CREMA-D .flv in /home/user/data/cremad/v, lombardgrid_front.zip in /home/user/data/lg.zip

Sets: crema (varied everyday sentences), lombard (54 speakers, one clip each), long (several CREMA-D clips of one
speaker joined to 5-12 s, reference = the sentences in order; the joins are cuts, so only good for timing and parity).
"""
import glob, io, json, os, random, re, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.e2e_cremad import HushPipeline, read_video, SENT
D = '/home/user/data'; OUT = f'{D}/speed'
CMD = dict(b='BIN', l='LAY', p='PLACE', s='SET'); COL = dict(b='BLUE', g='GREEN', r='RED', w='WHITE')
PRE = dict(a='AT', b='BY', i='IN', w='WITH'); ADV = dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON')
DIG = dict(zip('z123456789', 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split()))


def grid_text(u):
    return ' '.join([CMD[u[0]], COL[u[1]], PRE[u[2]], u[3].upper(), DIG[u[4]], ADV[u[5]]])


def load(kind=None):
    """[(name, kind, crops, reference)]"""
    m = json.load(open(f'{OUT}/index.json'))
    return [(n, k, np.load(f'{OUT}/{n}.npy'), r) for n, k, r in m if kind in (None, k)]


def _crops(path):
    torch.set_num_threads(1)
    return HushPipeline().crops(*read_video(path))


def encoded(name):
    return torch.load(f'{OUT}/{name}.enc.pt')


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(4)
    os.makedirs(OUT, exist_ok=True); index = []

    def add(name, kind, crops, ref):
        if crops is None or len(crops) < 12:
            return print('skipped', name)
        np.save(f'{OUT}/{name}.npy', crops); index.append((name, kind, ref))
    by = {}
    files = sorted(glob.glob(f'{D}/cremad/v/*.flv'))
    for f, c in zip(files, pool.map(_crops, files)):
        k = os.path.basename(f)[:-4]; a, s = k.split('_')[:2]
        if c is not None: by.setdefault(a, []).append((k, SENT[s], c))
    for a, L in by.items():
        for k, t, c in L: add(k, 'crema', c, t)
    rng = random.Random(0)
    for j, a in enumerate(sorted(by)):
        L = by[a][:]; rng.shuffle(L); L = L[:2 + j % 4]
        add(f'long_{a}', 'long', np.concatenate([c for *_, c in L]), ' '.join(t for _, t, _ in L))
    z = zipfile.ZipFile(f'{D}/lg.zip'); seen = set()
    names = sorted(n for n in z.namelist() if re.search(r'/s\d+_[lp]_[a-z0-9]{6}\.mov$', n))
    rng.shuffle(names)
    os.makedirs(f'{D}/lombard', exist_ok=True); todo = []
    for n in names:
        b = os.path.basename(n)[:-4]; sp, _, u = b.split('_')
        if sp in seen: continue
        seen.add(sp); p = f'{D}/lombard/{b}.mov'; open(p, 'wb').write(z.read(n))
        todo.append((b, p, grid_text(u)))
    for (b, _, t), c in zip(todo, pool.map(_crops, [p for _, p, _ in todo])):
        add(b, 'lombard', c, t)
    json.dump(index, open(f'{OUT}/index.json', 'w'))
    print({k: sum(i[1] == k for i in index) for k in ('crema', 'lombard', 'long')}, flush=True)
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    rec = Recognizer(beam=20, second_model=SECOND_MODEL)
    for n, k, r in index:
        torch.save(rec.encode(np.load(f'{OUT}/{n}.npy')), f'{OUT}/{n}.enc.pt')
