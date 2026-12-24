"""How much does FLARE care where the face box sits? Log-probability per word piece of the true sentence, and words wrong
by greedy decoding, for shifted and scaled boxes. python eval/r6_flare_framing.py FOLDER_OF_TRACKED_CLIPS base|large [every]"""
import sys, glob, os, json, pickle; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from multiprocessing import get_context
from eval.r6_flare_lib import *
VARS = [(1, 0, 0)] + [(s, 0, 0) for s in (.6, .7, .8, .9, 1.1, 1.25, 1.5)] + [(1, d, 0) for d in (-.3, .3)] + [(1, 0, d) for d in (-.6, -.4, -.2, .2, .4)]


def one(a):
    f, size, ref = a
    from hush.flare import Flare, face_crops
    global M
    if 'M' not in globals(): torch.set_num_threads(1); M = Flare.load(f'{DATA}/{size}/flare.pt')
    g, l = pickle.load(open(f, 'rb')); lip = mouth_crops(g, l); out = []
    with torch.inference_mode():
        fl = M.frontend(M.normalize(lip))
        for v in VARS + ['none']:
            ff = None if v == 'none' else M.frontend(M.normalize(face_crops(g, l, scale=v[0], dx=v[1], dy=v[2])))
            row = []
            for s in ((fl, ff), (None, ff)) if ff is not None else ((fl, None),):
                e = M.encode_features(*s); lp, n = M.score(e, [ref]); h = M.beam(e, 4)
                row += [lp[0] / n[0], errors(norm(ref), norm(M.text(h[0][1])))]
            out.append(row)
    return out, len(norm(ref).split())


if __name__ == '__main__':
    refs = json.load(open(sys.argv[3])); fs = [f for f in sorted(glob.glob(sys.argv[1] + '/*.pkl')) if os.path.basename(f)[:-4] in refs][::int(sys.argv[4])]
    with get_context('spawn').Pool(4) as p: r = p.map(one, [(f, sys.argv[2], refs[os.path.basename(f)[:-4]]['ref']) for f in fs], chunksize=1)
    n = sum(x[1] for x in r); print(sys.argv[2], len(fs), 'clips; box (scale, dx, dy): lips+face logp/piece, words wrong %, change of logp +- 2 se | face only: the same')
    for i, v in enumerate(VARS + ['none']):
        cols = []
        for j in (0, 2):
            if len(r[0][0][i]) > j:
                d = np.array([x[0][i][j] - x[0][0][j] for x in r])
                cols.append(f"{np.mean([x[0][i][j] for x in r]):.3f} {100 * sum(x[0][i][j + 1] for x in r) / n:5.1f}% {d.mean():+.3f}+-{2 * d.std() / len(d) ** .5:.3f}")
        print(f'{str(v):18s}', ' | '.join(cols), flush=True)
