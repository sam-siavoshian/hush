"""Round 7, T2a: train the opponents and choose the best on the tuning people, stage by stage as in docs/research/r7_opponents.md. Resumable.

  python eval/r7_opponents_run.py search --jobs 4    # stages one after another; one JSON (and weights) per run in $R7_OPP/a
  python eval/r7_opponents_run.py report             # every variant, tuning people
  R7_KIND=pixels R7_OPP=... python eval/r7_opponents_run.py repeat --best FILE   # the chosen reader, 3 seeds, on features that never saw text; the other scripts follow the same two variables
  python eval/r7_opponents_run.py eye --best FILE    # it starts from the pixels itself, two sizes (then 3 seeds of the better one)
Numbers per sentence: nll = -log p(sentence | video) in nats among the 64,000 (uniform: 11.07), words wrong of six, and per word slot."""
import argparse, glob, hashlib, json, os, random, subprocess, sys, time
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch
import r7_opponents as O
from r7_opponents import G
from r6_subspace_lib import claim
OUT = os.environ.get('R7_OPP', '/home/user/data/r7opp'); KIND = os.environ.get('R7_KIND', 'net'); STEP = os.environ.get('R7_STEP', ''); RAW = 48 * 48        # dim RAW: the crop itself
BASE = dict(kind='conv', dim=64, units='words', d=128, layers=4, k=9, drop=0.2, aug='mask', goal='ctc', epochs=30, lr=2e-3, seed=0)
# Order and rule of choice changed on 24 December, 05:35 UTC, after six variants (plan: "What was changed"): words wrong decide, not nll.
STAGES = [('network', [dict(kind=k) for k in ('conv', 'gru', 'conformer')]),
          ('input and units', [dict(dim=a, units=u) for a in (64, 512) for u in ('words', 'phones')]),
          ('goal', [dict(), dict(goal='all'), dict(goal='all', units='words')]),
          ('network again', [dict(kind=k) for k in ('conv', 'gru', 'conformer')]),
          ('size and dropout', [dict(d=d, drop=p) for d in (96, 128, 160) for p in (0.2, 0.4)]),
          ('changes to the input', [dict(aug=a) for a in ('none', 'mask', 'mask speed', 'mask speed noise')]),
          ('passes', [dict(epochs=e) for e in (30, 60)])]


def natural(recs):
    """{3: log p(letter | first word)} counted on the chosen training recordings, one more of each: the one link between words that the corpus itself has (0.33 bits; found by r6/activity).
    The model is trained as evidence x this, so it is not rewarded for the link; it can be read with it or without."""
    n = torch.ones(4, 25).double()
    for w, l in {(r['person'], r['code']): (list(G.SLOTS[0]).index(r['code'][0]), list(G.SLOTS[3]).index(r['code'][3])) for r in recs}.values(): n[w, l] += 1
    return {3: (n / n.sum(1, keepdim=True)).log()}


def against_all(gram, whole, z, n, recs, prior):
    """-log p(sentence | video) with the prior inside: right sentence against all 64,000."""
    y = [[t for w in r['text'] for t in gram.spell[w]] for r in recs]; free = z.logsumexp(-1); ok = torch.arange(z.shape[1])[None] < n[:, None]
    right = -torch.nn.functional.ctc_loss((z - free[..., None]).transpose(0, 1), torch.tensor(sum(y, [])), n, torch.tensor([len(v) for v in y]), reduction='none') + (free * ok).sum(1)
    pr = torch.tensor([O.weight_of(prior, r['text']) for r in recs]); return whole.total(z, n, prior) - right - pr


def name(c): return '_'.join(f'{k}-{str(v).replace(" ", "+")}' for k, v in c.items() if v != BASE.get(k)) or 'base'


def numbers(id, dim, kind=KIND):
    """Features of one recording. R7_STEP=pxclip, pxwhite or pxmotion: the pixel numbers with one of the steps of eval/r7_pixels.py."""
    if kind == 'pixels' and STEP: import r7_pixels; return r7_pixels.feats(id, dim, STEP)
    return G.feats(id, dim, kind)


def load(items, dim):
    if dim == RAW: return [(torch.from_numpy(G.small(r['id'])).half(), r) for r in items]
    return [(torch.from_numpy(numbers(r['id'], None if dim == 512 else dim)), r) for r in items]


def recordings(group, part='all'): return [dict(r, person=s) for s in G.people(group) for r in G.items(s, part)]


def augment(x, how, rng):
    raw = x.shape[1] == RAW
    if raw: x = torch.roll(x.float().view(-1, 48, 48), (rng.randint(-3, 3), rng.randint(-3, 3)), (1, 2)).reshape(-1, RAW)                     # the mouth may sit a little elsewhere
    if 'speed' in how:
        n = max(20, round(len(x) * rng.uniform(0.85, 1.18))); x = torch.nn.functional.interpolate(x.T[None], size=n, mode='linear', align_corners=True)[0].T
    x = x.clone()
    if 'noise' in how: x += 0.2 * x.std() * torch.randn_like(x)
    if 'mask' in how:
        for _ in range(2):
            n = rng.randint(0, 6); i = rng.randint(0, len(x) - n); x[i:i + n] = 0
            if raw: continue
            n = rng.randint(0, x.shape[1] // 8); i = rng.randint(0, x.shape[1] - n); x[:, i:i + n] = 0
    return x


def batch(xs):
    return torch.nn.utils.rnn.pad_sequence(xs, batch_first=True).float(), torch.tensor([len(x) for x in xs])


class Seeing(torch.nn.Module):
    """A small convolutional network looks at every picture, the reader reads what it says."""
    def __init__(self, net, e, dim):
        super().__init__(); N = torch.nn; self.net = net; layer = lambda a, b: [N.Conv2d(a, b, 3, 2, 1, bias=False), N.BatchNorm2d(b), N.SiLU()]
        self.eye = N.Sequential(*layer(1, e), *layer(e, 2 * e), *layer(2 * e, 2 * e), *layer(2 * e, 2 * e), N.Flatten(), N.Linear(18 * e, dim), N.LayerNorm(dim))

    @property
    def inp(self): return self.net.inp

    def forward(self, x): B, T, _ = x.shape; return self.net(self.eye(x.reshape(B * T, 1, 48, 48)).view(B, T, -1))


def build(c, gram):
    torch.manual_seed(c['seed'])
    if c.get('eye'): return Seeing(O.Reader(gram.n, 64, c['kind'], c['d'], c['layers'], c['k'], c['drop']), c['eye'], 64)
    return O.Reader(gram.n, c['dim'], c['kind'], c['d'], c['layers'], c['k'], c['drop'])


def fit(c, data, gram, weight=None, prior=None, log=lambda *_: None):
    """weight: {id: factor} for balanced batches. prior: {slot: table}, for goal 'all'; default: the natural link of the data."""
    m = build(c, gram).train(); rng = random.Random(c['seed']); B = 32; steps = c['epochs'] * math_ceil(len(data), B)
    opt = torch.optim.AdamW(m.parameters(), lr=c['lr'], weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, c['lr'], total_steps=steps, pct_start=0.2)
    lossf = torch.nn.CTCLoss(reduction='none'); whole = O.Whole(gram); prior = natural([r for _, r in data]) if prior is None and 'person' in data[0][1] else prior or {}
    for e in range(c['epochs']):
        o = list(range(len(data))); rng.shuffle(o); tot = 0
        for i in range(0, len(o), B):
            b = [data[j] for j in o[i:i + B]]; x, n = batch([augment(x, c['aug'], rng) for x, _ in b]); z = m(x)
            if c['goal'] == 'ctc':
                y = [[t for w in r['text'] for t in gram.spell[w]] for _, r in b]
                l = lossf(z.float().log_softmax(-1).transpose(0, 1), torch.tensor(sum(y, [])), n, torch.tensor([len(v) for v in y]))
            else:
                l = against_all(gram, whole, z, n, [r for _, r in b], prior)
            if weight is not None: l = l * torch.tensor([weight[r['id']] for _, r in b])
            opt.zero_grad(); l.mean().backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); tot += float(l.detach().sum())
        if e % 5 == 4: log(f'pass {e + 1}: {tot / len(o):.2f}')
    return m.eval()


def math_ceil(a, b): return -(-a // b)


@torch.no_grad()
def table(m, xs, gram, goal, B=32):
    """(clips, 64, 1000) log weights, normalised over all sentences."""
    out = []
    for i in range(0, len(xs), B):
        x, n = batch(xs[i:i + B]); z = m(x); s = gram.scores(z.log_softmax(-1) if goal == 'ctc' else z, n); out.append((s - s.flatten(1).logsumexp(1)[:, None, None]).float())
    return torch.cat(out)


def judge(s, recs):
    """Per clip: [nll, wrong yes/no for each of the six words]."""
    best = s.flatten(1).argmax(1); out = []
    for k, (b, r) in enumerate(zip(best.tolist(), recs)):
        i, j = divmod(b, 1000); got = [G.WORDS[0][i // 16], G.WORDS[1][i // 4 % 4], G.WORDS[2][i % 4], G.WORDS[3][j // 40], G.WORDS[4][j // 4 % 10], G.WORDS[5][j % 4]]
        out.append([round(-float(s[(k, *O.index(r['text']))]), 4)] + [int(a != b) for a, b in zip(got, r['text'])])
    return out


def one(c, folder):
    torch.set_num_threads(1); f = f'{folder}/{name(c)}.json'
    with claim(f) as mine:
        if not mine: return
        gram = O.Grammar(c['units']); tr, tu = load(recordings('train'), c['dim']), load(recordings('tune', 'test'), c['dim']); t = time.time()
        m = fit(c, tr, gram, log=lambda s: print(name(c), s, flush=True)); sec = round(time.time() - t); recs = [r for _, r in tu]
        S = table(m, [x for x, _ in tu], gram, c['goal']).double(); J = judge(S, recs); P = O.spread(natural([r for _, r in tr])); torch.save(m.state_dict(), f[:-5] + '.pt')
        norm = lambda s: s - s.flatten(1).logsumexp(1)[:, None, None]; ids = [r['id'] for r in recs]
        json.dump(dict(config=c, params=sum(p.numel() for p in m.parameters()), train_s=sec, clips=dict(zip(ids, J)), natural=dict(zip(ids, judge(norm(S + P), recs))),
                       divided=dict(zip(ids, judge(norm(S - P), recs))), scaled={k: float(np.mean([v[0] for v in judge(norm(S * k), recs)])) for k in (1, .5, .3, .2, .1)}), open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
        a = np.array(J, float); print(name(c), sec, 's; nll %.3f, words wrong %.1f%%' % (a[:, 0].mean(), 100 * a[:, 1:].mean()), flush=True)


def value(f): a = np.array(list(json.load(open(f))['clips'].values()), float); return a[:, 0].mean(), 100 * a[:, 1:].mean(), 100 * a[:, 1:].mean(0)


def alive(run):
    """The processes still at work; stops everything if one died, so that nothing is ever chosen from half of the results. Finished work is kept: start again."""
    if any(p.poll() not in (None, 0) for p in run): [p.kill() for p in run if p.poll() is None]; sys.exit('a job died')
    return [p for p in run if p.poll() is None]


def many(cs, folder, jobs):
    """At most `jobs` runs at once, each its own process."""
    os.makedirs(folder, exist_ok=True); cs = [c for c in cs if not os.path.exists(f'{folder}/{name(c)}.json')]; run = []
    while cs or run:
        while cs and len(run) < jobs: run.append(subprocess.Popen([sys.executable, __file__, 'one', '--config', json.dumps(cs.pop(0)), '--folder', folder], env=dict(os.environ, OMP_NUM_THREADS='1')))
        run = alive(run); time.sleep(1)


def search(jobs, folder):
    best = dict(BASE)
    for title, changes in STAGES:
        cs = [dict(best, **x) for x in changes]; many(cs, folder, jobs)
        best = min(cs, key=lambda c: value(f'{folder}/{name(c)}.json')[1]); print('chosen for', title + ':', name(best), flush=True)
    many([dict(best, seed=s) for s in (1, 2)], folder, jobs); json.dump(best, open(f'{folder}/best.txt', 'w'))


def again(a):
    best = json.load(open(a.best))
    if a.what == 'repeat': assert KIND != 'net' and best['dim'] == 64; many([dict(best, seed=s) for s in range(3)], a.folder, a.jobs)
    else:
        cs = [dict(best, dim=RAW, eye=e) for e in (8, 16)]; many(cs, a.folder, a.jobs); best = min(cs, key=lambda c: value(f'{a.folder}/{name(c)}.json')[1]); many([dict(best, seed=s) for s in (1, 2)], a.folder, a.jobs)
    json.dump(best, open(f'{a.folder}/best.txt', 'w')); report(a.folder)


def report(folder):
    for f in sorted(glob.glob(f'{folder}/*.json'), key=lambda f: value(f)[1]):
        r = json.load(open(f)); a, w, s = value(f); print(f'{os.path.basename(f)[:-5]:<72}{r["params"] / 1e3:5.0f}k {r["train_s"]:5d} s  nll {a:6.3f}  words {w:5.1f}%  by slot ' + ' '.join(f'{x:4.1f}' for x in s))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['search', 'one', 'report', 'repeat', 'eye']); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--config'); ap.add_argument('--best'); ap.add_argument('--folder', default=f'{OUT}/a'); a = ap.parse_args()
    dict(search=lambda: search(a.jobs, a.folder), one=lambda: one(json.loads(a.config), a.folder), report=lambda: report(a.folder), repeat=lambda: again(a), eye=lambda: again(a))[a.what]()
