"""Test c: a new person for the generative reader, from K known sentences and N clips without text (plan: docs/research/r7_generative.md).
  python eval/r7_generative_adapt.py --run base_s0 --group tune --how z --plan 0:0,5:0,0:50,2:50 [--steps 30] [--part 0/4]
how: z       the person vector
     zb      z, and a shift and a scale for every feature
     affine  a full matrix and a shift, no z (constrained MLLR; with a window-0 model the method of the 1990s)
All raise the model's own likelihood: of the known sentences with their text, of the silent clips summed over the whole grammar. Never sees a test clip."""
import sys, os, json, time, argparse
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch
import r7_grid as G, r7_generative_train as TR


class Person:
    def __init__(self, dim, nz, how):
        self.how = how; self.z = torch.zeros(1, nz, requires_grad=how != 'affine'); self.b = torch.zeros(dim, requires_grad=how != 'z'); self.s = torch.zeros(dim, requires_grad=how == 'zb')
        self.M = torch.zeros(dim, dim, requires_grad=how == 'affine')

    def moving(self):
        return [p for p in (self.z, self.b, self.s, self.M) if p.requires_grad]

    def map(self, x):
        """Features as this person's -> (features for the model, log of the change of volume per frame)."""
        if self.how == 'z': return x, 0.
        if self.how == 'zb': return x * torch.exp(self.s) + self.b, self.s.sum()
        A = torch.eye(len(self.b)) + self.M; return x @ A.T + self.b, torch.linalg.slogdet(A)[1]

    def far(self, pull):
        """Minus log prior: z as in training; the transform is pulled to doing nothing."""
        return 0.5 * (self.z ** 2).sum() + 0.5 * pull * sum((p ** 2).sum() for p in (self.b, self.s, self.M))


def known_set(person, k):
    return [r for r in G.items(person, 'known') if r['cond'] == 'p'][:k]


def objective(model, me, known, silent, dim, size=16, grad=True):
    """log p(known | texts) + log p(silent), summed; its derivative is left on `me`."""
    tot = 0.
    for part, text in ((known, True), (silent, False)):
        for i in range(0, len(part), size):
            rs = part[i:i + size]; x, T = TR.pad(rs, dim); y, jac = me.map(x); z = me.z.expand(len(rs), -1)
            ll = (model.loglik(y, T, [r['text'] for r in rs], z) if text else model.total(y, T, z)).sum() + jac * T.sum()
            if grad: (-ll).backward()
            tot += float(ll.detach())
    return tot


def adapt(model, known, silent, dim, how='z', steps=30, lr=.1, pull=10., log=None):
    """-> Person. Rprop-like steps on the whole set: no batches, no noise, the same result every time."""
    model.eval(); [p.requires_grad_(False) for p in model.parameters()]; me = Person(dim, model.nz, how)
    if not known and not silent: return me, []
    opt = torch.optim.Adam(me.moving(), lr=lr if how == 'z' else lr / 5); curve = []
    for k in range(steps):
        for g in opt.param_groups: g['lr'] = (lr if how == 'z' else lr / 5) * (1 - k / steps)
        opt.zero_grad(); ll = objective(model, me, known, silent, dim); f = me.far(pull); f.backward(); opt.step(); curve.append(round(ll - float(f.detach()), 2))
        if log: log(k, curve[-1])
    return me, curve


def read(model, me, rs, dim):
    out = []
    for r in rs:
        with torch.no_grad(): y, _ = me.map(TR.x_of(r, dim)[None])
        h, _ = model.read(y, torch.tensor([y.shape[1]]), me.z.detach()); out.append((r['id'], [int(a != b) for a, b in zip(h[0], r['text'])]))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--group', default='tune'); ap.add_argument('--how', default='z'); ap.add_argument('--plan', default='0:0,5:0,0:50')
    ap.add_argument('--steps', type=int, default=30); ap.add_argument('--lr', type=float, default=.1); ap.add_argument('--pull', type=float, default=10.); ap.add_argument('--part', default='0/1'); a = ap.parse_args(); torch.set_num_threads(1)
    if a.group == 'test' and not os.path.exists(f'{TR.OUT}/FROZEN'): sys.exit('test people are read once, after the freeze')
    d = torch.load(f'{TR.OUT}/{a.run}.pt', weights_only=False); c = d['cfg']; TR.CFG.update(dim=c['dim'], kind=c['kind']); m = TR.build(c); m.load_state_dict(d['model']); i, n = map(int, a.part.split('/'))
    for s in G.people(a.group)[i::n]:
        for p in a.plan.split(','):
            K, N = map(int, p.split(':')); f = f'{TR.OUT}/c_{a.run}_{a.how}_st{a.steps}_lr{a.lr}_p{a.pull}_{s}_{K}_{N}.json'
            if os.path.exists(f): continue
            t = time.time(); me, curve = adapt(m, known_set(s, K), G.items(s, 'silent')[:N], c['dim'], a.how, a.steps, a.lr, a.pull); mins = (time.time() - t) / 60; rows = read(m, me, G.items(s, 'test'), c['dim'])
            json.dump(dict(run=a.run, how=a.how, person=s, K=K, N=N, wer=TR.wer(rows), rows=rows, curve=curve, minutes=round(mins, 2), z=float(me.z.detach().norm())), open(f, 'w')); print(s, a.how, p, TR.wer(rows), curve[:1], curve[-1:], round(mins, 1), 'min', flush=True)
