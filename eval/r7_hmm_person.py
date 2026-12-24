"""Round 7, T2c for the Gaussian HMM: one affine transform of the features per person, fitted by likelihood (plan: docs/research/r7_opponents.md). TUNING people only.

  python eval/r7_hmm_person.py run --jobs 4 [--kind pixels]     # resumable, $R7_OPP/hmm_c_<kind>
  python eval/r7_hmm_person.py report
Same files as eval/r7_opponents_person.py writes: {method: {number of recordings: judgements}}. With text: K first known sentences; without: N silent recordings; both: K = 2 and N = 50."""
from r7_hmm_run import *
KS, NS, ROUNDS, TOP = (0, 1, 2, 5, 10), (0, 5, 10, 25, 50), 3, 20
FORMS = [(f, t) for f in ('shift', 'diagonal', 'full') for t in (30, 100, 300, 1000)]


def add(a, b): return tuple(x + y for x, y in zip(a, b))


def of_text(h, x, text, y=None):
    """Statistics of recording x for a known text; the alignment may be made on y, the transformed x. None if x is too short for the text."""
    L, g = h.counts(x.double() if y is None else y, text); return H.statistics(h, [x], [g]) if torch.isfinite(L) else None


def guesses(h, y, scale, how):
    """[(text, probability)] from the HMM's own reading: the best sentence, or the likeliest ones up to 99%."""
    s = flat(h.scores(h.emit(y)) * scale).flatten(); v, i = s.topk(1 if how == 'best' else TOP); p = v.exp(); keep = torch.cat([p.new_zeros(1), p.cumsum(0)[:-1]]) < 0.99; p = p[keep] / p[keep].sum()
    return [(words(int(k)), float(q)) for k, q in zip(i[keep], p)]


def words(b):
    i, j = divmod(b, 1000); return [G.WORDS[0][i // 16], G.WORDS[1][i // 4 % 4], G.WORDS[2][i % 4], G.WORDS[3][j // 40], G.WORDS[4][j // 4 % 10], G.WORDS[5][j % 4]]


def of_guesses(h, xs, W, scale, how):
    """Statistics of recordings without text, read with the transform W."""
    tot = None
    for x in xs:
        y = H.apply(W, x); p = h.parts(y); e = p.logsumexp(-1); t, q = zip(*guesses(h, y, scale, how)); g = h.occupied(e, t, q)[..., None] * (p - e[..., None]).exp()
        s = H.statistics(h, [x], [g]); tot = s if tot is None else add(tot, s)
    return tot


def nothing(h): D = h.mu.shape[-1]; return torch.cat([torch.eye(D), torch.zeros(D, 1)], 1).double()


def fit_text(h, data, prior, form, tau, extra=None):
    """Known texts; two rounds, because the alignment improves with the transform. extra: statistics of recordings without text."""
    W = nothing(h)
    for _ in range(2):
        st = [s for s in (of_text(h, x, t, H.apply(W, x)) for x, t in data) if s is not None] + ([extra] if extra else [])
        if not st: return W
        tot = st[0]
        for s in st[1:]: tot = add(tot, s)
        W = H.transform(tot, prior, tau, form)
    return W


def fit_silent(h, xs, prior, form, tau, scale, how, first=None, start=None, known=None):
    """first: statistics of the first round (the same for every setting). known: [(x, text)] added in every round."""
    W = nothing(h) if start is None else start
    for k in range(ROUNDS):
        s = first if k == 0 and first is not None else of_guesses(h, xs, W, scale, how)
        for x, t in known or []: q = of_text(h, x, t, H.apply(W, x)); s = add(s, q) if q is not None else s
        W = H.transform(s, prior, tau, form)
    return W


def best_of(kind, folder): w, l, k, M, c, n, s = table_of(f'{folder}_{kind}')[0]; return dict(c=c, M=M, scale=float(k), file=f'{folder}_{kind}/{label(c)}_M{M}.pt')


def prior_file(b, kind, out):
    """Statistics of the training people with known text: what `tau` frames of "no change" look like."""
    f = f'{out}/prior.pt'
    if not os.path.exists(f):
        h = H.Hmm.load(b['file']); tot = None
        for x, r in feats(recordings('train')[::4], b['c'], kind):
            s = of_text(h, x, r['text'])
            if s is not None: tot = s if tot is None else add(tot, s)
        torch.save(tot, f)
    return torch.load(f)


@torch.no_grad()
def person(j):
    """j['settings']: only these ways of learning (the test people); without it all of them."""
    torch.set_num_threads(1); b, kind, spk, out = j['best'], j['kind'], j['spk'], j['out']
    with claim(out) as mine:
        if not mine: return
        h = H.Hmm.load(b['file']); prior = torch.load(j['prior']); get = lambda part: feats(G.items(spk, part), b['c'], kind); te, silent, known = get('test'), [x for x, _ in get('silent')], [(x, r['text']) for x, r in get('known') if r['cond'] == 'p']
        recs = [r for _, r in te]; R, t = {}, time.time()
        def put(name, n, W): R.setdefault(name, {})[str(n)] = judge(flat(torch.stack([h.scores(h.emit(H.apply(W, x))) for x, _ in te]) * b['scale']), recs)
        want = lambda k: 'settings' not in j or k in j['settings']
        put('none', 0, nothing(h)); I = nothing(h)
        for f, tau in FORMS:
            for n in KS[1:] if want(f'text, {f}, {tau}') else (): put(f'text, {f}, {tau}', n, fit_text(h, known[:n], prior, f, tau))
        for how in ('best', 'all'):
            single = [of_guesses(h, [x], I, b['scale'], how) for x in silent[:NS[-1]]]
            for n in NS[1:]:
                first = None
                for s in single[:n]: first = s if first is None else add(first, s) if s is not None else first
                for f, tau in FORMS:
                    if first is not None and want(f'silent {how}, {f}, {tau}'): put(f'silent {how}, {f}, {tau}', n, fit_silent(h, silent[:n], prior, f, tau, b['scale'], how, first))
            for f, tau in [x for x in FORMS if want(f'both {how}, {x[0]}, {x[1]}')]: put(f'both {how}, {f}, {tau}', 52, fit_silent(h, silent[:50], prior, f, tau, b['scale'], how, start=fit_text(h, known[:2], prior, f, tau), known=known[:2]))
        json.dump(dict(person=spk, seed=0, best=b, ids=[r['id'] for r in recs], read=R, seconds=round(time.time() - t)), open(out + '.tmp', 'w')); os.replace(out + '.tmp', out); print(spk, round(time.time() - t), 's', flush=True)


def main(a):
    if a.what == 'one': return person(json.loads(a.job))
    out = f'{OUT}/hmm_c_{a.kind}'; os.makedirs(out, exist_ok=True)
    if a.what == 'run':
        b = best_of(a.kind, f'{OUT}/hmm'); print('best:', b, flush=True); prior_file(b, a.kind, out)
        js = [dict(spk=s, kind=a.kind, best=b, prior=f'{out}/prior.pt', out=f'{out}/search_{s}_0.json') for s in G.people('tune')]; js = [j for j in js if not os.path.exists(j['out'])]; run = []
        while js or run:
            while js and len(run) < a.jobs: run.append(subprocess.Popen([sys.executable, __file__, 'one', '--job', json.dumps(js.pop(0))], env=dict(os.environ, OMP_NUM_THREADS='1')))
            run = alive(run); time.sleep(1)
    from r7_opponents_person import collect
    print('tuning people, words wrong % (nll)')
    for k, v in sorted(collect(out, 'search').items()): print(f'{k:<28}' + '  '.join(f'{n}: {w:5.1f} ({l:5.2f})' for n, (w, l) in sorted(v.items())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['run', 'one', 'report']); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--kind', default='net', choices=['net', 'pixels']); ap.add_argument('--job'); main(ap.parse_args())
