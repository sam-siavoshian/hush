"""Round 7: train and choose the Gaussian HMM on the tuning people (plan: docs/research/r7_opponents.md). Resumable, $R7_OPP/hmm.

  python eval/r7_hmm_run.py search --jobs 4 [--kind pixels]      # 8 trainings, each read with 1, 2, 4, 8, 16 Gaussians per state
  python eval/r7_hmm_run.py report"""
from r7_opponents_run import *
import r7_hmm as H
FIRST = [dict(dim=d, delta=x, units='phones', states=2) for d in (16, 32, 64) for x in (0, 1)]; THEN = [dict(units='words', states=2), dict(units='phones', states=3, rate=2)]     # words: 3 x 2 states; rate 2: 50 frames a second by interpolation
MIX, SCALES = (1, 2, 4, 8, 16), (1, .5, .3, .2, .1, .05)


def label(c): return '_'.join(f'{k}-{v}' for k, v in c.items())


def feats(rec, c, kind):
    out = [(torch.from_numpy(G.feats(r['id'], c['dim'], kind)), r) for r in rec]
    if c.get('rate', 1) > 1: out = [(torch.nn.functional.interpolate(x.T[None], scale_factor=c['rate'], mode='linear', align_corners=False)[0].T, r) for x, r in out]
    return [(H.deltas(x) if c['delta'] else x, r) for x, r in out]


def flat(s): return s - s.flatten(-2).logsumexp(-1)[..., None, None]


@torch.no_grad()
def one(c, folder, kind):
    torch.set_num_threads(1); f = f'{folder}/{label(c)}'
    with claim(f + '.json') as mine:
        if not mine: return
        tr, tu = feats(recordings('train'), c, kind), feats(recordings('tune', 'test'), c, kind); recs = [r for _, r in tu]; h = H.Hmm(c['units'], c['states']); res, t = {}, time.time()

        def readings(M):
            s = torch.stack([h.scores(h.emit(x.double())) for x, _ in tu]); assert not s.isnan().any() and (s.flatten(1).max(1).values > -H.INF).all(), 'a recording without any possible sentence'
            res[M] = dict(params=int(h.mu.numel() * 2 + h.w.numel()), train_s=round(time.time() - t), scale={k: judge(flat(s * k), recs) for k in SCALES}); a = np.array(res[M]['scale'][SCALES[0]], float); print(label(c), 'Gaussians', M, 'words wrong %.1f%%' % (100 * a[:, 1:].mean()), flush=True)

        def seen(M, i, L):
            print(label(c), M, i, round(L, 3), round(time.time() - t), 's', flush=True)
            if i < (4 if M > 1 else 12) - 1: return
            torch.save(dict(c=c, w=h.w, mu=h.mu, var=h.var, stay=h.stay), f'{f}_M{M}.pt'); readings(M)
        fits = [(x, r['text']) for x, r in tr if len(x) >= len(h.path(r['text'])) - 2]; print(label(c), len(tr) - len(fits), 'recordings too short for their sentence, left out', flush=True)
        if all(os.path.exists(f'{f}_M{M}.pt') for M in MIX):                                             # trained before: only read again
            for M in MIX: h = H.Hmm.load(f'{f}_M{M}.pt'); readings(M)
        else: h.fit(fits, MIX, log=seen)
        json.dump(dict(config=c, ids=[r['id'] for r in recs], mix=res), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json')


def table_of(folder):
    """[(words wrong %, nll at the best scale, scale, Gaussians, config, numbers, by slot)], best first."""
    out = []
    for f in glob.glob(f'{folder}/*.json'):
        d = json.load(open(f))
        for M, r in d['mix'].items():
            k = min(r['scale'], key=lambda k: np.mean([v[0] for v in r['scale'][k]])); a = np.array(r['scale'][k], float); out.append((100 * a[:, 1:].mean(), a[:, 0].mean(), k, int(M), d['config'], r['params'], 100 * a[:, 1:].mean(0)))
    return sorted(out, key=lambda x: x[0])


def main(a):
    folder = f'{a.folder}_{a.kind}'; os.makedirs(folder, exist_ok=True)
    if a.what == 'one': return one(json.loads(a.config), folder, a.kind)
    if a.what == 'search':
        def pool(cs):
            cs = [c for c in cs if not os.path.exists(f'{folder}/{label(c)}.json')]; run = []
            while cs or run:
                while cs and len(run) < a.jobs: run.append(subprocess.Popen([sys.executable, __file__, 'one', '--config', json.dumps(cs.pop(0)), '--kind', a.kind, '--folder', a.folder], env=dict(os.environ, OMP_NUM_THREADS='1')))
                run = [p for p in run if p.poll() is None]; time.sleep(1)
        pool(FIRST); best = table_of(folder)[0][4]; pool([dict(best, **x) for x in THEN])
    for w, l, k, M, c, n, s in table_of(folder): print(f'{label(c):<44} Gaussians {M:2d} {n / 1e3:5.0f}k  words {w:5.1f}%  nll {l:6.3f} at scale {k}  by slot ' + ' '.join(f'{x:4.1f}' for x in s))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['search', 'one', 'report']); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--config'); ap.add_argument('--kind', default='net', choices=['net', 'pixels']); ap.add_argument('--folder', default=f'{OUT}/hmm'); main(ap.parse_args())
