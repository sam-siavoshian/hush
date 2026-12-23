"""Mouth crops (the app's pipeline, at the app's 1280x720) for MEAD clips that have none yet. A light job: no lip
model is loaded. Clips listed in /home/user/data/voice/crop_first.json (written by voice_split.py) come first.

  python eval/voice_crop.py --actors M009,W036 [--max 300]
"""
import argparse, random, time
import cv2
from voice_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('--actors', default=','.join(ACTORS)); ap.add_argument('--max', type=int, default=0)
ap.add_argument('--only-listed', action='store_true')
a = ap.parse_args(); cv2.setNumThreads(1)
from eval.e2e_cremad import HushPipeline
hp = HushPipeline(); n = 0; t0 = time.time()
todo = {}
for actor in a.actors.split(','):
    ks = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{MEAD}/{actor}/*.mp4'))
    random.Random(0).shuffle(ks); todo[actor] = ks
while any(todo.values()):
    first = json.load(open(f'{V}/crop_first.json')) if os.path.exists(f'{V}/crop_first.json') else {}
    for actor in list(todo):   # one clip per actor in turn
        ks = todo[actor]
        want = [k for k in first.get(actor, []) if k in ks]
        if a.only_listed and not want:
            todo[actor] = []; continue
        k = want[0] if want else (ks[0] if ks else None)
        if k is None:
            continue
        ks.remove(k)
        p = f'{CROPS}/{actor}/{k}.npy'
        if os.path.exists(p) or os.path.exists(p + '.none'):
            continue
        cap = cv2.VideoCapture(f'{MEAD}/{actor}/{k}.mp4'); fps = cap.get(cv2.CAP_PROP_FPS); fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(cv2.resize(f, (round(f.shape[1] * 720 / f.shape[0]), 720), interpolation=cv2.INTER_AREA))
        c = hp.crops(fr, fps) if fr else None
        if c is None:
            open(p + '.none', 'w').close()
        else:
            np.save(p + '.tmp.npy', c); os.replace(p + '.tmp.npy', p)
        n += 1
        if n % 25 == 0:
            print(f'{n} clips in {time.time() - t0:.0f}s', flush=True)
        if a.max and n >= a.max:
            raise SystemExit
