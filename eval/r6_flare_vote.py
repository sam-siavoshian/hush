"""Voting across word pieces that differ: every system scores every candidate sentence of all lists.
  python eval/r6_flare_vote.py score RUNDIR SYSTEM OUT.jsonl LIST.jsonl [LIST.jsonl ...]   # SYSTEM: hush | base:lip+face ...
RUNDIR/enc/<system>/<key>.npz are the encoder outputs saved by r6_flare_decode.py --enc. Output per clip:
{key, sc: {normalized sentence: scores}}; a sentence with several spellings ('50', 'FIFTY', 'TO MORROW') gets its best one."""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import get_context
from eval.r6_flare_lib import DATA, norm


def read(path):
    return {r['key']: r for r in map(json.loads, open(path))} if os.path.exists(path) else {}


def start(system, encdir, threads=1):
    global SCORE, DIR
    import torch
    torch.set_num_threads(threads); DIR = encdir
    if system == 'hush':
        from eval.mbr_lib import load_decoders, score_all, fused
        from eval.hush_tf import HushTF
        rec, _ = load_decoders(20); tf = HushTF(rec)

        def SCORE(e, texts):
            with torch.no_grad():
                return [dict(s, total=fused(s)) for s in score_all(rec, [tf.ids(t.upper()) for t in texts], *e)]
    else:
        from hush.flare import Flare
        m = Flare.load(f'{DATA}/{system.split(":")[0]}/flare.pt'); m.layers = m.frontend = None

        def SCORE(e, texts):
            lp, n = m.score(e[0][None], [t.lower() for t in texts])
            return [dict(total=a, n=b) for a, b in zip(lp, n)]


def one(a):
    import numpy as np, torch
    key, forms = a; z = np.load(f'{DIR}/{key}.npz'); flat = [(k, t) for k, v in forms.items() for t in v]; out = {}
    if flat:
        for (k, _), s in zip(flat, SCORE([torch.from_numpy(z[f]).float() for f in z.files], [t for _, t in flat])):
            if k not in out or s['total'] > out[k]['total']: out[k] = {x: round(y, 3) for x, y in s.items()}
    return dict(key=key, sc=out)


def candidates(runs):
    out = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in runs:
        for key, d in r.items():
            for h in d['nbest']:
                k = norm(h['text'])
                if k: out[key][k] |= {h['text'].upper(), k}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step'); ap.add_argument('rundir'); ap.add_argument('system'); ap.add_argument('out'); ap.add_argument('lists', nargs='+')
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args(); done = read(a.out)
    todo = [(k, {t: sorted(v) for t, v in f.items()}) for k, f in sorted(candidates([read(l) for l in a.lists]).items()) if k not in done]
    with get_context('spawn').Pool(a.workers, start, (a.system, f'{a.rundir}/enc/{a.system}', a.threads)) as p, open(a.out, 'a') as f:
        for r in p.imap_unordered(one, todo): f.write(json.dumps(r) + '\n'); f.flush()
    print(a.system, len(todo), 'clips scored')
