"""Cohort speakers (eval/cohort.py build first) -> clip store and PEOPLE.json for eval/r6_flare_personal.py.
  python eval/r6_flare_cohort.py S02 S03 S04 S06      # /home/user/data/store_cohort, .../people_<speakers>.json"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import get_context
from eval import cohort as C
from eval.r6_flare_lib import *
OUT = os.environ.get('OUT', '/home/user/data/store_cohort')


def one(name):
    from hush.flare import face_crops
    cv2.setNumThreads(1)
    if os.path.exists(f'{OUT}/{name}.npz'): return
    lip = np.load(C.crop_path(name)); fr, t, lm = C.face(name); sel = resample_to_25fps(t); p = 60          # the saved picture is tight: repeat its edges
    g = [cv2.copyMakeBorder(cv2.cvtColor(fr[i], cv2.COLOR_RGB2GRAY), p, p, p, p, cv2.BORDER_REPLICATE) for i in sel]
    face = face_crops(g, [None if np.isnan(lm[i]).any() else lm[i].astype(float) + p for i in sel]); n = min(len(lip), len(face)); np.savez(f'{OUT}/{name}.npz', lip=lip[:n], face=face[:n])


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); who = sys.argv[1:]; P = {s: dict(group=C._list(s)['speakers'][s]['group'], **{k: [[c['name'], c['text']] for c in C.clips(s, sp)] for k, sp in (('train', 'rec20'), ('test', 'test'))}) for s in who}
    with get_context('spawn').Pool(4) as p: p.map(one, [k for v in P.values() for k, _ in v['train'] + v['test']], chunksize=4)
    json.dump(P, open(f'{OUT}/people_{"_".join(who)}.json', 'w')); print({s: (len(v['train']), len(v['test'])) for s, v in P.items()}, C.fingerprint())
