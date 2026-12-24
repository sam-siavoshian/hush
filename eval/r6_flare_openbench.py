"""Open benchmark clips (eval/openbench.py fetch first) -> a clip store with lips, face and head angle.
  python eval/r6_flare_openbench.py dev|report"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import get_context
from eval.r6_flare_lib import *


def yaw(lms):
    """Head turn in degrees (rough): where the nose tip sits between the two sides of the face, median over the clip."""
    v = [np.degrees(np.arcsin(np.clip((2 * l[30, 0] - l[1, 0] - l[15, 0]) / max(1, l[15, 0] - l[1, 0]), -1, 1))) for l in lms if l is not None]
    return float(np.median(np.abs(v)))


def one(a):
    c, out = a
    from eval.openbench import DATA as OB, as_camera
    from hush.landmarks import FaceLandmarks68
    from hush.flare import face_crops
    cv2.setNumThreads(1); p = f'{OB}/clips/{c["id"]}'; cap = cv2.VideoCapture(p + '.mp4'); fps, fr = cap.get(cv2.CAP_PROP_FPS), []
    while (r := cap.read())[0]: fr.append(r[1])
    fr, fps = as_camera(fr, fps); lip = np.load(p + '.npy'); fl = FaceLandmarks68(video_mode=True); t = np.arange(len(fr)) / fps
    l = [fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), x * 1000)[0] for f, x in zip(fr, t)]; fl.close()
    sel = resample_to_25fps(t); lm = [l[i] for i in sel]; face = face_crops([cv2.cvtColor(fr[i], cv2.COLOR_BGR2GRAY) for i in sel], lm)
    if face is None: return c['id'], None
    n = min(len(lip), len(face)); np.savez(out, lip=lip[:n], face=face[:n]); return c['id'], (yaw(lm), len(lip) - len(face))


if __name__ == '__main__':
    from eval.openbench import meta, normalize
    sp = sys.argv[1]; store = f'/home/user/data/store_ob_{sp}'; os.makedirs(store, exist_ok=True); m = meta(sp)
    old = json.load(open(store + '/refs.json')) if os.path.exists(store + '/refs.json') else {}
    first = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'openbench', 'dev_first130.txt')).read().split()); seen = {c['speaker'] for c in m if c['id'] in first}
    with get_context('spawn').Pool(3) as p: r = dict(p.map(one, [(c, f'{store}/{c["id"]}.npz') for c in m if c['id'] not in old], chunksize=1))
    r.update({k: (v['yaw'], 0) for k, v in old.items()})
    print('no face:', [k for k, v in r.items() if v is None], 'length differences:', sorted({v[1] for v in r.values() if v}))
    json.dump({c['id']: dict(ref=normalize(norm(c['text'])), spk=c['speaker'], part='tune' if sp == 'dev' else 'report', yaw=r[c['id']][0], mouth=c['mouth_px'], kind=c['kind'], voice=c['voice'], context=c.get('context', ''),
               part130='first' if c['id'] in first else 'new' if c['speaker'] not in seen else 'later')
               for c in m if r[c['id']]}, open(store + '/refs.json', 'w')); print(len(m), 'clips')
