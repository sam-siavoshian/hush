"""How much of the silent gap shows up in whispering? A reader trained on VOICED clips of other speakers, tested on an
unseen speaker's voiced and whispered clips of unseen items.  python eval/r6_silent_gap.py --layer l6 [--train normal|both]"""
import sys, os, argparse, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, numpy as np, r6_silent_lib as W, multiprocessing as mp
ap = argparse.ArgumentParser(); ap.add_argument('--layer', default='l6'); ap.add_argument('--train', default='normal'); ap.add_argument('--epochs', type=int, default=25)
ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--speakers', default=None); ap.add_argument('--folds', type=int, default=4); ap.add_argument('--np', type=int, default=4); a = ap.parse_args()


def job(x):
    spk, k = x; torch.set_num_threads(1)
    tr = [d for d in D if d['spk'] != spk and W.fold(d['item']) != k and (a.train == 'both' or d['mode'] == 'normal')]
    te = [d for d in D if d['spk'] == spk and W.fold(d['item']) == k]
    h = W.fit(W.Head(tr[0]['x'].shape[1], len(V) + 1), tr, V, a.epochs, a.lr)
    return [(d['spk'], d['item'], d['mode'], W.dist(d['u'], r), len(d['u']), d['n_syl']) for d, r in zip(te, W.read(h, te, INV))]


if __name__ == '__main__':
    D = W.load(a.layer, a.speakers and a.speakers.split(',')); V = {u: i + 1 for i, u in enumerate(sorted({u for d in D for u in d['u']}))}; INV = {i: u for u, i in V.items()}
    S = sorted({d['spk'] for d in D})
    with mp.Pool(a.np) as p: R = [r for x in p.imap_unordered(job, [(s, k) for s in S for k in range(4)][:len(S) * a.folds]) for r in x]
    for part, test in (('phrases', lambda i: i > 103), ('syllables', lambda i: i <= 103)):
        by = {}
        for s, i, m, e, n, _ in R:
            if test(i): by.setdefault((s, i), {})[m] = (e, n)
        rows = [(s, i, {m: v[m][0] for m in v}, v['normal'][1]) for (s, i), v in by.items() if len(v) == 2 and v['normal'][1] == v['whisper'][1]]
        if not rows: continue
        w = sum(r[3] for r in rows); g = W.boot(rows, 'whisper', 'normal')
        print(json.dumps(dict(layer=a.layer, train=a.train, epochs=a.epochs, lr=a.lr, part=part, speakers=len(S), pairs=len(rows), voiced=round(100 * sum(r[2]['normal'] for r in rows) / w, 1),
              whisper=round(100 * sum(r[2]['whisper'] for r in rows) / w, 1), gap=[round(x, 1) for x in g[:3]], per_speaker={s: round(x, 1) for s, x in g[3].items()})), flush=True)
