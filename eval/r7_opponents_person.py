"""Round 7, T2c: the opponents meet a new person (plan: docs/research/r7_opponents.md). TUNING people only; the test people are read once, by a step added after the best are named.

  python eval/r7_opponents_person.py teach --jobs 4     # readers whose training already knows about people: own normalisation, person vector, taught
  python eval/r7_opponents_person.py run --jobs 4       # every method, setting, number of sentences and seed; resumable, $R7_OPP/c
  python eval/r7_opponents_person.py repeat --settings $R7_OPP/c/settings.txt    # with R7_KIND=pixels and another R7_OPP
  python eval/r7_opponents_person.py report
With text: K = 0, 1, 2, 5, 10 first sentences of 'known', plain voice. Without: N = 0, 5, 10, 25, 50 first recordings of 'silent'. Read on 'test', both voices."""
import copy, itertools
from r7_opponents_run import *
KS, NS = (0, 1, 2, 5, 10), (0, 5, 10, 25, 50)
F_ = torch.nn.functional


# ------------------------------------------------------------------ what a set of silent recordings says about a person
def moments(xs):
    x = torch.cat(xs); return x.mean(0), x.std(0).clamp(min=1e-3)


def occupancy(m, xs, gram, goal):
    """The reader's own guess: per frame, how likely each token is being said, summed over all sentences and alignments."""
    out = []
    for i in range(0, len(xs), 32):
        x, n = batch(xs[i:i + 32])
        with torch.no_grad(): z = m(x); z = z.log_softmax(-1) if goal == 'ctc' else z
        z = z.double().requires_grad_()
        with torch.enable_grad(): g, = torch.autograd.grad(gram.scores(z, n).flatten(1).logsumexp(1).sum(), z)
        out += [g[k, :int(l)].float() for k, l in enumerate(n)]
    return out


def word_means(xs, occ, prior=4.0):
    """Mean feature around the frames of each token (5 frames wide), pulled towards the person's mean where a token was hardly seen."""
    mu = torch.cat(xs).mean(0); n = torch.zeros(occ[0].shape[1]); s = torch.zeros(occ[0].shape[1], xs[0].shape[1])
    for x, g in zip(xs, occ): sm = F_.avg_pool1d(x.T[None], 5, 1, 2, count_include_pad=False)[0].T; n += g.sum(0); s += g.T @ (sm - mu)
    return (s / (n + prior)[:, None])[1:], n[1:] / (n[1:] + prior)                    # without the blank


class Told(torch.nn.Module):
    """A reader that is told about the person: `about` numbers, through a small layer, added to its input. No recordings: zeros and a flag."""
    def __init__(self, net, about, d):
        super().__init__(); self.net = net; self.a = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(about + 1, 32), torch.nn.SiLU(), torch.nn.Linear(32, d)); torch.nn.init.zeros_(self.a[-1].weight); torch.nn.init.zeros_(self.a[-1].bias); self.now = None
        net.inp.register_forward_hook(lambda _, __, y: y + self.a(self.now)[:, None] if self.now is not None else y)

    def forward(self, x): return self.net(x)


def about(xs, how, guess=None):
    """[numbers..., 1] or zeros without recordings. how: 'person' (mean and spread) or 'taught' (also what each word looks like)."""
    m, s = moments(xs); v = [m, s.log()]
    if how == 'taught': w, c = word_means(xs, guess); v += [w[:, :8].flatten(), c]    # the 8 strongest directions of the features
    return torch.cat(v + [torch.ones(1)])


def size(how, dim, gram): return 2 * dim + (9 * (gram.n - 1) if how == 'taught' else 0)


def teach(c, how, folder):
    """Readers of the training people that meet every one of them as a stranger with 0 to 50 silent recordings, other than those they are trained to read."""
    torch.set_num_threads(1); f = f'{folder}/{how}_s{c["seed"]}'
    with claim(f + '.json') as mine:
        if not mine: return
        gram = O.Grammar(c['units']); rng = random.Random(c['seed']); by = {s: load([dict(r, person=s) for r in G.items(s)], c['dim']) for s in G.people('train')}; net = build(c, gram); whole = O.Whole(gram); link = natural([r for v in by.values() for _, r in v])
        m = Told(net, size(how, c['dim'], gram), c['d']) if how != 'own' else net; m.train(); lossf = torch.nn.CTCLoss(reduction='none'); t = time.time()
        occ = None
        if how == 'taught':                     # guesses about a training person come from a reader that never saw that person: two readers, each trained on half of the people
            occ, half = {}, sorted(by)
            for k in (0, 1):
                h = f'{folder}/half{k}_s{c["seed"]}.pt'; w = build(c, gram)
                if not os.path.exists(h): torch.save(fit(c, [d for q in half[1 - k::2] for d in by[q]], gram).state_dict(), h)
                w.load_state_dict(torch.load(h)); w.eval(); occ.update({q: occupancy(w, [x for x, _ in by[q]], gram, c['goal']) for q in half[k::2]})
        total = sum(map(len, by.values())); steps = c['epochs'] * math_ceil(total, 32); opt = torch.optim.AdamW(m.parameters(), lr=c['lr'], weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, c['lr'], total_steps=steps, pct_start=0.2)
        for k in range(steps):
            xs, rs, ab = [], [], []
            for s in rng.sample(sorted(by), 8):                                      # 8 people, 4 clips each
                codes = sorted({r['code'] for _, r in by[s]}); rng.shuffle(codes); read = set(codes[:4]); n = rng.choice(NS); i = [j for j, (_, r) in enumerate(by[s]) if r['code'] not in read]; rng.shuffle(i); i = i[:n]
                j = [j for j, (_, r) in enumerate(by[s]) if r['code'] in read]; j = rng.sample(j, min(4, len(j))); seen = [by[s][q][0] for q in i]
                mu, sd = moments(seen) if seen and how == 'own' else (0., 1.)
                xs += [augment((by[s][q][0] - mu) / sd, c['aug'], rng) for q in j]; rs += [by[s][q][1] for q in j]
                if how != 'own': ab += [about(seen, how, [occ[s][q] for q in i] if occ else None) if seen else torch.zeros(size(how, c['dim'], gram) + 1)] * len(j)
            x, n = batch(xs)
            if how != 'own': m.now = torch.stack(ab)
            z = m(x)
            if c['goal'] == 'ctc':
                y = [[t for w in r['text'] for t in gram.spell[w]] for r in rs]; l = lossf(z.log_softmax(-1).transpose(0, 1), torch.tensor(sum(y, [])), n, torch.tensor(list(map(len, y))))
            else:
                l = against_all(gram, whole, z, n, rs, link)
            opt.zero_grad(); l.mean().backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            if k % 500 == 499: print(how, c['seed'], k + 1, 'of', steps, round(float(l.mean()), 2), round(time.time() - t), 's', flush=True)
        torch.save(m.state_dict(), f + '.pt'); json.dump(dict(config=c, params=sum(p.numel() for p in m.parameters()), train_s=round(time.time() - t)), open(f + '.json', 'w'))


# ------------------------------------------------------------------ learning from one person
TEXT = {f'{w}, step {lr:g}, {n} steps': dict(how=w, lr=lr, steps=n) for w in ('norms', 'vector', 'all') for lr in dict(norms=(1e-3, 3e-3, 1e-2), vector=(1e-2, 3e-2, 1e-1), all=(1e-4, 3e-4, 1e-3))[w] for n in (20, 60)}
SILENT = {f'{h}, step {lr:g}, {n} steps': dict(how=h, lr=lr, steps=n) for h in ('confident', 'entropy', 'posterior', 'informed') for lr in (3e-4, 1e-3, 3e-3) for n in (20, 60)}


def adapt(m, how, lr, steps, xs, texts, gram, goal, seed=0):
    """A changed copy of the reader. Dropout off and running means frozen: a few recordings would spoil them. Pull towards the start by the small number of steps only."""
    m = copy.deepcopy(m).eval(); [p.requires_grad_(False) for p in m.parameters()]; rng = random.Random(seed); hook = None
    if how == 'vector': v = torch.zeros(m.inp.out_features, requires_grad=True); hook = m.inp.register_forward_hook(lambda _, __, y: y + v); ps = [v]
    else: ps = [p for q in m.modules() if (how == 'all' and not list(q.children())) or isinstance(q, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.LayerNorm)) for p in q.parameters(recurse=False)]
    [p.requires_grad_(True) for p in ps]; opt = torch.optim.Adam(ps, lr=lr); teacher = None; B = 16

    def table_(i): x, n = batch([xs[j] for j in i]); z = m(x); s = gram.scores(z.log_softmax(-1) if goal == 'ctc' else z, n); return s - s.flatten(1).logsumexp(1)[:, None, None]
    keep = list(range(len(xs)))
    for k in range(steps):
        if texts is None and how in ('confident', 'posterior') and k % 10 == 0:                        # read again with what was learned so far
            with torch.no_grad(): teacher = torch.cat([table_(range(i, min(i + B, len(xs)))) for i in range(0, len(xs), B)])
            if how == 'confident':
                top = teacher.flatten(1).max(1); keep = [j for j, p in enumerate(top.values.exp().tolist()) if p > 0.5]; best = top.indices
                if not keep: continue
        elif how == 'confident' and not keep: continue
        i = rng.sample(keep, min(B, len(keep))); s = table_(i)
        if texts is not None: ij = [O.index(texts[j]) for j in i]; l = -s[range(len(i)), [a for a, _ in ij], [b for _, b in ij]].mean()
        elif how == 'confident': l = -s.flatten(1)[range(len(i)), best[i]].mean()
        elif how == 'posterior': l = -(teacher[i].exp() * s).sum((1, 2)).mean()
        else:
            p = s.exp(); l = -(p * s).sum((1, 2)).mean()
            if how == 'informed':                                                                     # and over all recordings every word of a slot about equally often
                q = O.split(p.mean(0)); l = l + sum((lambda w: (w * w.clamp(min=1e-9).log()).sum())(q.sum([d for d in range(6) if d != a])) for a in range(6))
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
    return m


# ------------------------------------------------------------------ all of it, on the tuning people
def reader(kind, seed, best, gram, folder):
    """'plain': the best of T2a. 'own', 'person', 'taught': see `teach`."""
    c = dict(best, seed=seed); m = build(c, gram)
    if kind == 'plain': m.load_state_dict(torch.load(f'{OUT}/a/{name(c)}.pt')); return m.eval()
    if kind != 'own': m = Told(m, size(kind, c['dim'], gram), c['d'])
    m.load_state_dict(torch.load(f'{folder}/{kind}_s{seed}.pt')); return m.eval()


def person(spk, seed, best, folder, settings, out, both=()):
    """Every setting for one person: {method: {n: [per clip judgements]}}. settings: names in TEXT and SILENT; the methods without steps always.
    both: [(setting with text, setting without or name of a taught reader)]: 2 known sentences, then the 50 silent recordings."""
    torch.set_num_threads(1)
    with claim(out) as mine:
        if not mine: return
        gram, goal, dim = O.Grammar(best['units']), best['goal'], best['dim']; get = lambda part: load(G.items(spk, part), dim); te, silent = get('test'), get('silent'); known = [d for d in get('known') if d[1]['cond'] == 'p']
        X, recs = [x for x, _ in te], [r for _, r in te]; m = reader('plain', seed, best, gram, folder); R = {}; t = time.time()
        put = lambda k, n, q, xs=X: R.setdefault(k, {}).__setitem__(str(n), judge(table(q, xs, gram, goal), recs)); put('none', 0, m)
        for k in settings:
            for n in (KS if k in TEXT else NS)[1:]:
                d = (known if k in TEXT else silent)[:n]; put(k, n, adapt(m, **(TEXT if k in TEXT else SILENT)[k], xs=[x for x, _ in d], texts=[r['text'] for _, r in d] if k in TEXT else None, gram=gram, goal=goal))
        for n in NS:
            xs = [x for x, _ in silent[:n]]; mu, sd = moments(xs) if n else (0., 1.); own = [(x - mu) / sd for x in X]
            put('normalised, reader unchanged', n, m, own)
            if os.path.exists(f'{folder}/own_s{seed}.pt'): put('normalised, reader trained so', n, reader('own', seed, best, gram, folder), own)
            for how in ('person', 'taught'):
                if not os.path.exists(f'{folder}/{how}_s{seed}.pt'): continue
                q = reader(how, seed, best, gram, folder); q.now = (about(xs, how, occupancy(m, xs, gram, goal) if how == 'taught' else None) if n else torch.zeros(size(how, dim, gram) + 1))[None]; put(how, n, q)
        kx, kt, sx = [x for x, _ in known[:2]], [r['text'] for _, r in known[:2]], [x for x, _ in silent[:NS[-1]]]
        for a, b in both:
            learn = lambda q, xs: adapt(q, **TEXT[a], xs=xs, texts=kt, gram=gram, goal=goal); mu, sd = moments(sx); own = lambda xs: [(x - mu) / sd for x in xs]
            if b in SILENT: put(f'both: {b}', 52, adapt(learn(m, kx), **SILENT[b], xs=sx, texts=None, gram=gram, goal=goal))
            elif b == 'own': put('both: normalised, reader trained so', 52, learn(reader('own', seed, best, gram, folder), own(kx)), own(X))
            else: q = reader(b, seed, best, gram, folder); q.now = about(sx, b, occupancy(m, sx, gram, goal) if b == 'taught' else None)[None]; put(f'both: {b}', 52, learn(q, kx))
        json.dump(dict(person=spk, seed=seed, ids=[r['id'] for r in recs], read=R, seconds=round(time.time() - t)), open(out + '.tmp', 'w')); os.replace(out + '.tmp', out); print(os.path.basename(out), round(time.time() - t), 's', flush=True)


def pool(js, n):
    run = []
    while js or run:
        while js and len(run) < n: run.append(subprocess.Popen([sys.executable, __file__, 'one', '--job', json.dumps(js.pop(0))], env=dict(os.environ, OMP_NUM_THREADS='1')))
        run = [p for p in run if p.poll() is None]; time.sleep(1)


def collect(folder, tag):
    """{method: {n: (words wrong %, nll)}}: mean over seeds, then over people."""
    acc = {}
    for f in glob.glob(f'{folder}/{tag}_*.json'):
        d = json.load(open(f))
        for k, v in d['read'].items():
            for n, j in v.items(): a = np.array(j, float); acc.setdefault(k, {}).setdefault(int(n), {}).setdefault(d['person'], []).append((100 * a[:, 1:].mean(), a[:, 0].mean()))
    return {k: {n: tuple(np.mean([np.mean(x, 0) for x in p.values()], 0)) for n, p in v.items()} for k, v in acc.items()}


def chosen(folder):
    """For every way of learning and number of recordings, the setting with the fewest words wrong (then the lowest nll; one seed). -> settings to repeat with all seeds."""
    T = collect(folder, 'search'); out = set()
    for D in (TEXT, SILENT):
        for h in {v['how'] for v in D.values()}:
            ks = [k for k in D if D[k]['how'] == h and k in T]
            for n in (KS if D is TEXT else NS)[1:]: out.add(min(ks, key=lambda k: T[k][n]))
    return sorted(out)


def together(folder):
    """The best setting for 2 known sentences with the best setting of every way without text at 50, and with the readers whose training knows about people."""
    T = collect(folder, 'search'); t = min((k for k in TEXT if k in T), key=lambda k: T[k][2]); return [(t, min((k for k in SILENT if SILENT[k]['how'] == h and k in T), key=lambda k: T[k][50])) for h in ('confident', 'entropy', 'posterior', 'informed')] + [(t, h) for h in ('own', 'person', 'taught')]


def main(a):
    os.makedirs(a.folder, exist_ok=True); best = json.load(open(f'{OUT}/a/best.txt'))
    if a.what == 'one':
        j = json.loads(a.job); return teach(dict(best, seed=j['seed']), j['teach'], a.folder) if 'teach' in j else person(j['spk'], j['seed'], best, a.folder, j['settings'], j['out'], j.get('both', ()))
    if a.what == 'teach': return pool([dict(teach=h, seed=s) for s in range(3) for h in ('own', 'person', 'taught') if not os.path.exists(f'{a.folder}/{h}_s{s}.json')], a.jobs)
    if a.what == 'repeat':                                                                      # with the settings chosen on the other features
        k = json.load(open(a.settings)); pool([dict(spk=s, seed=seed, **k, out=f) for seed in range(3) for s in G.people('tune') if not os.path.exists(f := f'{a.folder}/best_{s}_{seed}.json')], a.jobs)
    if a.what == 'run':
        job = lambda tag, s, seed, k: dict(spk=s, seed=seed, settings=k, out=f'{a.folder}/{tag}_{s}_{seed}.json'); left = lambda js: [j for j in js if not os.path.exists(j['out'])]
        pool(left([job('search', s, 0, list(TEXT) + list(SILENT)) for s in G.people('tune')]), a.jobs); k = chosen(a.folder); b = together(a.folder); json.dump(dict(settings=k, both=b), open(f'{a.folder}/settings.txt', 'w')); pool(left([dict(job('best', s, seed, k), both=b) for seed in range(3) for s in G.people('tune')]), a.jobs)
    for tag in ('search', 'best'):
        print(f'\n{tag}: tuning people, words wrong % (nll)')
        for k, v in sorted(collect(a.folder, tag).items()): print(f'{k:<38}' + '  '.join(f'{n}: {w:5.1f} ({l:5.2f})' for n, (w, l) in sorted(v.items())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['teach', 'run', 'repeat', 'report', 'one']); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--job'); ap.add_argument('--settings'); ap.add_argument('--folder', default=f'{OUT}/c'); main(ap.parse_args())
