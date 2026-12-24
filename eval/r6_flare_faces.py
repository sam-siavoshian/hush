"""Face-stream variants on the open benchmark: other box sizes and places, other fill outside the picture, eyes hidden.
  python eval/r6_flare_faces.py make                  # -> store_ob_dev/faces/<key>.npz, one array per variant
  python eval/r6_flare_faces.py score base|large      # log-probability per piece of the true text, and words wrong"""
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import get_context
from eval.r6_flare_lib import *
S = '/home/user/data/store_ob_dev'
VARS = dict(standard={}, small_box=dict(scale=.8), large_box=dict(scale=1.2), box_up=dict(dy=-.3), box_down=dict(dy=.3), edge_repeat=dict(edge=True),
            nose_to_neck=dict(hide='upper'), mouth_hidden=dict(hide='lower'))


def make(key):
    from eval.openbench import DATA as OB, as_camera
    from hush.landmarks import FaceLandmarks68
    from hush.flare import face_crops
    cv2.setNumThreads(1); cap = cv2.VideoCapture(f'{OB}/clips/{key}.mp4'); fps, fr = cap.get(cv2.CAP_PROP_FPS), []
    while (r := cap.read())[0]: fr.append(r[1])
    fr, fps = as_camera(fr, fps); fl = FaceLandmarks68(video_mode=True); t = np.arange(len(fr)) / fps
    l = [fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), x * 1000)[0] for f, x in zip(fr, t)]; fl.close()
    sel = resample_to_25fps(t); lm = interpolate([l[i] for i in sel]); g = [cv2.cvtColor(fr[i], cv2.COLOR_BGR2GRAY) for i in sel]; out = {}
    for n, v in VARS.items():
        v = dict(v); hide = v.pop('hide', None); G, L = g, lm
        if v.pop('edge', None):
            p = g[0].shape[0] // 2; G = [cv2.copyMakeBorder(x, p, p, p, p, cv2.BORDER_REPLICATE) for x in g]; L = [x + p for x in lm]
        if hide:                                       # flat grey above (or below) the middle of the nose
            G = [x.copy() for x in g]
            for x, m in zip(G, lm):
                y = int(np.clip(m[29, 1], 0, len(x)));
                if hide == 'upper': x[:y] = 110
                else: x[y:] = 110
        out[n] = face_crops(G, L, **v)
    np.savez(f'{S}/faces/{key}.npz', **out)


def score(a):
    key, size, ref = a
    import torch
    from hush.flare import Flare
    global M
    if 'M' not in globals(): torch.set_num_threads(1); M = Flare.load(f'{DATA}/{size}/flare.pt')
    lip = np.load(f'{S}/{key}.npz')['lip']; z = np.load(f'{S}/faces/{key}.npz'); out = {}
    with torch.inference_mode():
        a = M.frontend(M.normalize(lip))
        for v in ['lips only'] + list(VARS):
            b = None if v == 'lips only' else M.frontend(M.normalize(z[v][:len(lip)]))
            if b is not None and b.shape[1] < a.shape[1]: b = torch.cat((b, b[:, -1:].expand(-1, a.shape[1] - b.shape[1], -1)), 1)
            e = M.encode_features(a, b); lp, n = M.score(e, [ref.lower()]); out[v] = (lp[0] / n[0], errors(ref, norm(M.text(M.beam(e, 8)[0][1]))))
    return key, out


if __name__ == '__main__':
    refs = json.load(open(S + '/refs.json')); os.makedirs(S + '/faces', exist_ok=True)
    if sys.argv[1] == 'make':
        todo = [k for k in sorted(refs) if not os.path.exists(f'{S}/faces/{k}.npz')]
        with get_context('spawn').Pool(4) as p: p.map(make, todo, chunksize=1)
        sys.exit()
    with get_context('spawn').Pool(4) as p: r = dict(p.map(score, [(k, sys.argv[2], refs[k]['ref']) for k in sorted(refs)], chunksize=1))
    ks = sorted(r); n = [len(refs[k]['ref'].split()) for k in ks]; spk = [refs[k]['spk'] for k in ks]
    for v in ['lips only'] + list(VARS):
        d = np.array([r[k][v][0] - r[k]['standard'][0] for k in ks]); c = boot([r[k]['standard'][1] for k in ks], [r[k][v][1] for k in ks], n, spk)
        print(f'{sys.argv[2]} {v:13s} true text {np.mean([r[k][v][0] for k in ks]):.3f} per piece, change {d.mean():+.3f} +- {2 * d.std() / len(d) ** .5:.3f};  words wrong {100 * sum(r[k][v][1] for k in ks) / sum(n):.1f} ({c[0]:+.1f}, {c[1]:+.1f} to {c[2]:+.1f} over speakers), beam 8')
