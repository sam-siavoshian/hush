"""Decode groups of repeated takes in several ways. One JSON line per (group, arm); resumable.

  python eval/r6_retake_eval.py cremad --procs 4 --arms base,joint [--limit 200] [--minutes 1]
  python eval/r6_retake_stats.py cremad

Arms (t0, t1, t2: the takes in the group's fixed random order; "first" is t0):
  base      t0, t1 (and t2) each on its own                         -> one0 one1 one2
  joint     t0 + t1 in one beam search, log-probabilities added     -> joint
  scale     joint, lips weighted 1.5 and 2 times against the LM     -> joint_s1.5 joint_s2
  conf      joint, takes weighted by their own confidence           -> joint_conf1 joint_conf3
  three     t0 + t1 + t2                                            -> joint3
  union     the best of both n-best lists by the joint score        -> union   (Liberman et al., ICASSP 2013: mean score)
  align     t1's encoder output warped onto t0's (DTW), averaged    -> align
  single    model 1 alone: t0; t0 + t1 (as much computing as the two-model vote on t0) -> m1_one0 m1_joint
Data set lombardg: Lombard Grid with its six-word pattern in place of the language model (no 'union').
  same      control: t0 + t0 moved by 3 pixels and mirrored         -> same      (loads the encoders: more memory)
"""
import time, argparse, subprocess
from r6_retake_lib import *
import r6_retake_joint as retake


def dtw_average(a, b):
    """Frames of b averaged onto a's timeline along the cheapest monotone path (cosine distance), then mean."""
    x, y = torch.nn.functional.normalize(a, dim=1), torch.nn.functional.normalize(b, dim=1)
    c = (1 - x @ y.T).numpy(); n, m = c.shape
    d = np.full((n + 1, m + 1), np.inf); d[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = c[i - 1, j - 1] + min(d[i - 1, j - 1], d[i - 1, j], d[i, j - 1])
    i, j = n, m; hit = [[] for _ in range(n)]
    while i > 0 and j > 0:
        hit[i - 1].append(j - 1)
        k = int(np.argmin([d[i - 1, j - 1], d[i - 1, j], d[i, j - 1]]))
        i, j = i - (k != 2), j - (k != 1)
    return 0.5 * (a + torch.stack([b[h].mean(0) for h in hit]))


def run(rec, dataset, g, arm, cache, full=None):
    E = [cache.setdefault(t, None) or enc(dataset, t) for t in g['takes'][:3]]
    for t, e in zip(g['takes'], E): cache[t] = e
    out = {}
    pack = lambda nb: [dict(text=h['text'], score=round(h['score'], 3), conf=round(conf(h), 3),
                            **({'takes': [round(x, 2) for x in h['takes']]} if 'takes' in h else {})) for h in nb]
    def go(name, f):
        t = time.time(); nb = f(); out[name] = dict(nbest=pack(nb), sec=round(time.time() - t, 2)); return nb
    if arm == 'base':
        for i, e in enumerate(E): go(f'one{i}', lambda: rec.decode(e, nbest=40))
    elif arm == 'joint':
        go('joint', lambda: retake.decode(rec, E[:2], nbest=40))
    elif arm == 'scale':
        for s in (1.5, 2.0): go(f'joint_s{s:g}', lambda: retake.decode(rec, E[:2], nbest=10, scale=s))
    elif arm == 'conf':
        c = [g['done'][f'one{i}']['nbest'][0]['conf'] for i in (0, 1)]
        for k in (1, 3): go(f'joint_conf{k}', lambda: retake.decode(rec, E[:2], nbest=10, take_weights=[float(np.exp(k * x)) for x in c]))
    elif arm == 'three':
        if len(E) > 2: go('joint3', lambda: retake.decode(rec, E, nbest=10))
    elif arm == 'align':
        go('align', lambda: rec.decode(tuple(dtw_average(a, b) for a, b in zip(*E[:2])), nbest=10))
    elif arm == 'union':
        t = time.time()
        texts = list(dict.fromkeys(h['text'] for i in (0, 1) for h in g['done'][f'one{i}']['nbest'][:20] if h['text']))
        toks = [tokens(rec, x) for x in texts]
        with torch.no_grad(): sc = [score_all(rec, toks, *e) for e in E[:2]]
        f = [LM * a['lm'] + sum(0.5 * w * (a[k] + b[k]) for k, w in W.items()) for a, b in zip(*sc)]
        o = np.argsort(f)[::-1][:10]
        out['union'] = dict(nbest=[dict(text=texts[i], score=round(f[i], 3), conf=0.0) for i in o], sec=round(time.time() - t, 2))
    elif arm == 'single':
        rec.voting = False
        try:
            go('m1_one0', lambda: retake.decode(rec, [E[0][:1]], nbest=10))
            go('m1_joint', lambda: retake.decode(rec, [e[:1] for e in E[:2]], nbest=10))
        finally:
            rec.voting = True
    elif arm == 'same':
        c = np.load(f"{OUT}/{folder(dataset)}/{g['takes'][0]}.npy")
        c = np.roll(c, (3, -3), (1, 2))[:, :, ::-1].copy()
        e = tuple(x.clone() for x in full.encode(c))
        go('same', lambda: retake.decode(rec, [E[0], e], nbest=10))
        go('same_one', lambda: rec.decode(e, nbest=10))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--part', type=int, default=-1)
    ap.add_argument('--arms', default='base,joint'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--minutes', type=float, default=0)
    ap.add_argument('--half', default='')
    a = ap.parse_args()
    if a.part < 0:
        ps = [subprocess.Popen([sys.executable, *sys.argv, '--part', str(i)]) for i in range(a.procs)]
        sys.exit(max(p.wait() for p in ps))
    torch.set_num_threads(1); t0 = time.time()
    os.makedirs(f'{OUT}/dec', exist_ok=True)
    done = collections.defaultdict(dict)
    for f in glob.glob(f'{OUT}/dec/{a.dataset}.*.jsonl'):
        for l in open(f):
            r = json.loads(l); done[r['id']].update(r['arms']); done[r['id']].setdefault('_', set()).add(r['arm'])
    G = groups(a.dataset)
    if a.half: G = [g for g in G if half(g['person']) == a.half]
    if a.limit: G = G[:a.limit]
    rec, _ = load_decoders(20)
    if a.dataset == 'lombardg': use_grammar(rec)
    full = None
    with open(f'{OUT}/dec/{a.dataset}.{a.part}.jsonl', 'a') as f, torch.no_grad():
        for g in G[a.part::a.procs]:
            cache = {}; g['done'] = done[g['id']]
            for arm in a.arms.split(','):
                if arm in g['done'].get('_', ()): continue
                if arm == 'same' and full is None:
                    from hush.recognizer import Recognizer
                    from hush.ensemble import SECOND_MODEL
                    from eval.selfadapt_lib import _mmap_load
                    _mmap_load(); full = Recognizer(beam=5, second_model=SECOND_MODEL); full.beam_search = None
                r = run(rec, a.dataset, g, arm, cache, full); g['done'].update(r)
                f.write(json.dumps(dict(id=g['id'], person=g['person'], sentence=g['sentence'], ref=g['ref'], arm=arm, arms=r)) + '\n'); f.flush()
            if a.minutes and time.time() - t0 > 60 * a.minutes: break


if __name__ == '__main__':
    main()
