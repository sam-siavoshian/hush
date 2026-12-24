"""Train and read the generative reader of r7_generative.py on Lombard Grid (plan: docs/research/r7_generative.md).
  python eval/r7_generative_train.py --name base --set window=5 hidden=128 dim=64 epochs=30 [--seed 0] [--rule none|0:1.0] [--threads 1]
One JSON (settings, curve, word errors per person; no texts) and one weight file per run in $R7_GRID/gen; a finished run is skipped.
--rule turn:q takes the planted training sentences of eval/r7_shortcut.py (test b), 'control:turn' its control."""
import sys, os, json, time, argparse
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch
import r7_grid as G, r7_generative as R, r7_pixels as P

OUT = os.path.join(G.OUT, 'gen')
CFG = dict(dim=64, hidden=128, emb=64, window=5, mix=1, z=16, full=0, sub=2, drop=0.1, lr=2e-3, epochs=30, batch=32, wd=1e-4, far=-1, kind='net')
_MEM = {}


def x_of(r, dim):
    if (r['id'], dim) not in _MEM: _MEM[r['id'], dim] = torch.from_numpy((P if CFG['kind'] in P.KINDS else G).feats(r['id'], dim, CFG['kind']))
    return _MEM[r['id'], dim]


def pad(rs, dim):
    x = [x_of(r, dim) for r in rs]; return torch.nn.utils.rnn.pad_sequence(x, batch_first=True), torch.tensor([len(v) for v in x])


def batches(rs, size, rng):
    """Clips of like length together, in random order."""
    k = np.array([len(x_of(r, CFG['dim'])) for r in rs]) * rng.uniform(.95, 1.05, len(rs)); o = np.argsort(k); b = [o[i:i + size] for i in range(0, len(o), size)]
    return [[rs[i] for i in b[j]] for j in rng.permutation(len(b))]


def build(c):
    return R.Reader(R.Graph(G.WORDS, sub=c['sub']), dim=c['dim'], hidden=c['hidden'], emb=c['emb'], window=c['window'], mix=c['mix'], z=c['z'], full=bool(c['full']), drop=c['drop'], far=None if c['far'] < 0 else c['far'])


def train(model, rs, c, seed, log=print, watch=None, keep=None):
    """Maximise log p(video | text, z) with z ~ q(person), minus its distance to the prior (the usual lower bound).
    keep: file that holds everything after each epoch; a run that was cut goes on from it and ends with the same numbers."""
    who = {s: i for i, s in enumerate(sorted({r['id'].split('_')[0] for r in rs}))}; frames = sum(len(x_of(r, c['dim'])) for r in rs)
    mu, ls = torch.nn.Parameter(torch.zeros(len(who), c['z'])), torch.nn.Parameter(torch.full((len(who), c['z']), -1.))
    opt = torch.optim.AdamW([dict(params=model.parameters(), weight_decay=c['wd']), dict(params=[mu, ls], weight_decay=0., lr=c['lr'] * 5)], lr=c['lr']); rng = np.random.default_rng(seed)
    n = c['epochs'] * int(np.ceil(len(rs) / c['batch'])); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[c['lr'], c['lr'] * 5], total_steps=n, pct_start=.1); curve = []
    if keep and os.path.exists(keep):
        k = torch.load(keep, weights_only=False); model.load_state_dict(k['model']); opt.load_state_dict(k['opt']); sched.load_state_dict(k['sched']); rng.bit_generator.state = k['rng']; torch.set_rng_state(k['torch']); curve = k['curve']
        with torch.no_grad(): mu.copy_(k['mu']); ls.copy_(k['ls'])
    for ep in range(len(curve), c['epochs']):
        model.train(); tot, t0 = 0., time.time()
        for b in batches(rs, c['batch'], rng):
            x, T = pad(b, c['dim']); i = torch.tensor([who[r['id'].split('_')[0]] for r in b]); z = mu[i] + torch.exp(ls[i]) * torch.randn(len(b), c['z'])
            ll = model.loglik(x, T, [r['text'] for r in b], z).sum(); kl = 0.5 * (mu ** 2 + torch.exp(2 * ls) - 2 * ls - 1).sum()
            loss = -ll / T.sum() + kl / frames
            if not torch.isfinite(loss): raise RuntimeError('diverged')
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step(); sched.step(); tot += float(ll.detach())
        curve.append(dict(epoch=ep + 1, train=round(tot / frames, 3), s=round(time.time() - t0, 1), **(watch(ep + 1) if watch else {}))); log(curve[-1], flush=True)
        if keep: torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state, torch=torch.get_rng_state(), mu=mu.detach(), ls=ls.detach(), curve=curve), keep + '.new'); os.replace(keep + '.new', keep)
    return dict(curve=curve, z=mu.detach())


@torch.no_grad()
def score(model, rs, dim, z=None):
    """Nats a frame of the true text, on clips of new people (z = 0 unless given)."""
    model.eval(); tot = n = 0
    for i in range(0, len(rs), 32):
        x, T = pad(rs[i:i + 32], dim); tot += float(model.loglik(x, T, [r['text'] for r in rs[i:i + 32]], (torch.zeros(1, model.nz) if z is None else z).expand(len(x), -1)).sum()); n += int(T.sum())
    return tot / n


def read(model, rs, dim, z=None, pair=None, size=16):
    """[(id, [wrong per slot], log p of the reading's words)]"""
    model.eval(); out = {}; o = sorted(rs, key=lambda r: len(x_of(r, dim)))
    for i in range(0, len(o), size):
        b = o[i:i + size]; x, T = pad(b, dim); hs, ps = model.read(x, T, torch.zeros(1, model.nz) if z is None else z, pair)
        for r, h, p in zip(b, hs, ps): out[r['id']] = (r['id'], [int(a != b) for a, b in zip(h, r['text'])], round(float(sum(torch.log(p[model.g.slot_of == i].max() + 1e-30) for i in range(6))), 3))
    return [out[r['id']] for r in rs]


def natural(sentences):
    """The corpus' own tie of the letter to the first word, for the second reading: log p(letter | first word) - log p(uniform letter); sentences: {(person, code)}, each once,
    plus 1 in every cell (agreed with r6/subspace)."""
    A, B = list(G.SLOTS[0]), list(G.SLOTS[3]); n = torch.ones(len(A), len(B), dtype=torch.float64)
    for _, c in sentences: n[A.index(c[0]), B.index(c[3])] += 1
    return (0, 3, torch.log(n / n.sum(1, keepdim=True)) + np.log(len(B)))


def wer(rows):
    return round(100 * float(np.mean([r[1] for r in rows])), 2)


def parse(kv):
    c = dict(CFG)
    for s in kv or []: k, v = s.split('='); assert k in c, k; c[k] = type(c[k])(v)
    return c


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--set', nargs='*'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--rule', default='none')
    ap.add_argument('--threads', type=int, default=1); ap.add_argument('--clips', type=int, default=0); a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(OUT, exist_ok=True); f = f'{OUT}/{a.name}_s{a.seed}'
    if os.path.exists(f + '.json'): sys.exit()
    c = parse(a.set); CFG.update(dim=c['dim'], kind=c['kind']); rs = [r for s in G.people('train') for r in G.items(s)]; tune = {s: G.items(s, 'test') for s in G.people('tune')}; allt = [r for v in tune.values() for r in v]
    if a.clips: rs = rs[::max(1, len(rs) // a.clips)][:a.clips]
    m = build(c); n = sum(p.numel() for p in m.parameters()); print(a.name, c, n, 'numbers;', len(rs), 'clips', flush=True); t = time.time()
    fit = train(m, rs, c, a.seed, keep=f + '.half', watch=lambda ep: dict(tune=round(score(m, allt, c['dim']), 3)) if ep % 3 == 0 or ep == c['epochs'] else {})
    rows = {s: read(m, v, c['dim']) for s, v in tune.items()}; slots = 100 * np.mean(np.concatenate([[r[1] for r in v] for v in rows.values()]), 0)
    res = dict(name=a.name, seed=a.seed, cfg=c, numbers=n, clips=len(rs), minutes=round((time.time() - t) / 60, 1), curve=fit['curve'], tune_wer=round(float(np.mean([wer(v) for v in rows.values()])), 2), slots=[round(float(x), 1) for x in slots], people={s: wer(v) for s, v in rows.items()}, rows=rows)
    torch.save(dict(model=m.state_dict(), cfg=c, z=fit['z']), f + '.pt'); json.dump(res, open(f + '.json', 'w')); os.path.exists(f + '.half') and os.remove(f + '.half'); print('WORDS WRONG', res['tune_wer'], 'per slot', res['slots'], res['people'], res['minutes'], 'min', flush=True)
