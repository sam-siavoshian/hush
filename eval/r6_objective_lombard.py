"""Lombard Grid (CC BY 4.0, Zenodo 3736465) front videos -> mouth crops made by the app's own pipeline.
Fixed grammar ("bin blue at f two now"), so it checks code and speed, not language.
  python eval/r6_objective_lombard.py s2 s5 ...      # needs lombardgrid_front.zip and _json.zip in /home/user/data/lombard
Per speaker: 40 pool and 40 test clips (plain voice first), split at random with a fixed seed."""
import sys, os, json, zipfile, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from r6_objective_lib import DATA
from eval.e2e_cremad import HushPipeline, read_video
SRC = '/home/user/data/lombard'
W = [dict(b='BIN', l='LAY', p='PLACE', s='SET'), dict(b='BLUE', g='GREEN', r='RED', w='WHITE'), dict(a='AT', b='BY', i='IN', w='WITH'),
     None, dict(zip('z123456789', 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split())), dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON')]


def text(u):
    return ' '.join(c.upper() if w is None else w[c] for w, c in zip(W, u))


if __name__ == '__main__':
    z = zipfile.ZipFile(f'{SRC}/lombardgrid_front.zip'); js = zipfile.ZipFile(f'{SRC}/lombardgrid_json.zip')
    vids = {os.path.basename(n)[:-4]: n for n in z.namelist() if n.endswith('.mov')}
    pipe = HushPipeline()
    for spk in sys.argv[1:]:
        d = f'{DATA}/lombard/{spk}'; os.makedirs(d, exist_ok=True)
        meta = json.loads(js.read(f'lombardgrid/json/{spk}.json'))
        keys = {}
        for m in meta:
            k = f"{spk}_{m['COND']}_{m['UTTERANCE']}"
            if k in vids and m['STATUS'] == 'CORRECT': keys[k] = text(m['UTTERANCE'])
        order = sorted(keys, key=lambda k: k.split('_')[1] != 'p'); rng = np.random.default_rng(0)
        order = [str(k) for k in rng.permutation(order[:80])]
        good = []
        for k in order:
            if not os.path.exists(f'{d}/{k}.npy'):
                with tempfile.NamedTemporaryFile(suffix='.mov') as t:
                    t.write(z.read(vids[k])); t.flush(); fr, fps = read_video(t.name)
                c = pipe.crops(fr, fps)
                if c is None: continue
                np.save(f'{d}/{k}.npy', c)
            good.append(k)
        json.dump(dict(pool=good[:40], test=good[40:], text={k: keys[k] for k in good}), open(f'{d}/split.json', 'w'))
        print(spk, len(good), flush=True)
