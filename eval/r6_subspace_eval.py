"""Personal training from N clips, by starting point and method; reads each person's test sentences. Resumable.

  python eval/r6_subspace_eval.py --set cremad --people 1001,1002 --methods base,ord,mean --n 0,2,5,10,20 --out pilot

Methods (START comes from --start, a file made by r6_subspace_dirs.py: mean 'm' (P,), directions 'U' (K,P) orthonormal,
'std' (K,) spread of people along each):
  base   the original weights                         ord    today's recipe from the original weights
  mean   today's recipe from START's mean             sub    only the K coefficients (gradient steps with a Gaussian prior)
  subfree  sub, then today's recipe from that point
  ord1     today's recipe with another seed           avg2   average of the weights of ord and ord1 (twice the training)
  tail   average of the weights after passes 3, 4, 5   long   ten passes (the fair control for avg2: same training time)
  With --l2sp X, ord/mean/subfree are pulled back toward the point they start from (the spectrum of differences is nearly
  flat, so one strength for every direction stands in for a prior per direction); give such runs their own --tag.
Rows go to $HUSH_DATA/subspace/eval/<out>.jsonl, one per test sentence.
"""
from r6_subspace_lib import *
TRAIN = {'IEO', 'TIE', 'IOM', 'IWW', 'TAI', 'MTI'}   # CREMA-D: these six sentences train, the other six test


def split(dset, spk, n_test=36):
    """-> training clips in the order they are used, [((crops, text), name)] to test on."""
    if dset == 'cohort':   # eval/cohort.py: test clips come from other recordings, no shared text
        from eval import cohort
        return (cohort.pairs(spk, 'rec20') + cohort.pairs(spk, 'train'))[:50], [((c, t), k) for k, c, t in cohort.load(spk, 'test')][:n_test]
    clips, names = load(dset, spk)
    if dset == 'cremad':
        tr = [c for c, k in zip(clips, names) if k.split('_')[1] in TRAIN]; te = [(c, k) for c, k in zip(clips, names) if k.split('_')[1] not in TRAIN]
    else:
        raise SystemExit(f'no split for {dset}')
    random.Random(7).shuffle(te); random.Random(7).shuffle(tr); by = {}
    for c in tr:
        by.setdefault(c[1], []).append(c)
    tr = [v[i] for i in range(max(map(len, by.values()))) for v in by.values() if i < len(v)]   # new sentences first
    return tr, te[:n_test]


def fit_sub(P, st, clips, k, epochs=5, lr=0.3, prior=1.0, seed=0, min_steps=30):
    """Coefficients z (in units of how much people vary) by Adam, from the mean, with the prior z ~ N(0, 1)."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed); U, sd = st['U'][:k].float(), st['std'][:k].float(); m = st['m'].float()
    z = torch.zeros(len(sd)); opt = torch.optim.Adam([z], lr=lr); data = P.pairs(clips); steps = max(min_steps, epochs * len(data))
    for p in P.model.parameters(): p.requires_grad = False
    for p in P.params: p.requires_grad = True
    P.model.train(); A._freeze_bn(P.model)
    for i in range(steps):
        for g in opt.param_groups: g['lr'] = lr * (1 - i / steps)
        P.set(m + (z * sd) @ U); c, ys = data[int(rng.integers(len(data)))]
        A.loss_fn(P.model, A.time_mask(A.to_input(A.augment(c, rng, False), rng), rng), ys).backward()
        g = torch.cat([p.grad.flatten() for p in P.params]); P.model.zero_grad(set_to_none=True)
        z.grad = sd * (U @ g) + prior * z / max(1, len(data)); opt.step()   # the loss is a sum over a clip, a step sees one clip
    P.model.eval(); P.set(m + (z * sd) @ U); return z


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', default='cremad'); ap.add_argument('--people', default='')
    ap.add_argument('--methods', default='base,ord,mean'); ap.add_argument('--n', default='2,5,10,20'); ap.add_argument('--start', default='')
    ap.add_argument('--k', type=int, default=16); ap.add_argument('--out', default='pilot'); ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--beam', type=int, default=10); ap.add_argument('--test', type=int, default=36); ap.add_argument('--tag', default=''); ap.add_argument('--l2sp', type=float, default=0.0)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    from hush.recognizer import Recognizer
    P = Personal(); rec = Recognizer(beam=a.beam); rec.model.load_state_dict(P.model.state_dict()); P.model = rec.model
    q = dict(rec.model.named_parameters()); P.params = [q[n] for n in P.names]
    st = torch.load(f'{S}/{a.start}.pt') if a.start else None
    runs = {}
    def run(spk, use, seed, epochs):
        k = (spk, len(use), seed, epochs)
        if k not in runs:
            for old in [x for x in runs if x[:2] != k[:2]]: del runs[old]
            each = []; P.set(None); P.fit(use, seed=seed, epochs=epochs, each=each); runs[k] = each
        return runs[k]
    for spk in a.people.split(',') if a.people else speakers(a.set):
        tr = None; ns = [int(x) for x in a.n.split(',')]; ms = a.methods.split(',')
        for n, meth in [(0, m) for m in ms if m in ('base', 'mean0')] + [(n, m) for n in ns for m in ms if m not in ('base', 'mean0')]:
            tag = meth + a.tag; cell = f'{S}/eval/{a.out}/{spk}_{tag}_{n}.json'
            with claim(cell) as mine:
                if not mine:
                    continue
                if tr is None: tr, te = split(a.set, spk, a.test)
                t = time.time(); P.set(None); use = tr[:n]; z = None
                if meth in ('mean', 'mean0'): P.set(st['m'])
                sub = f'{S}/eval/{a.out}/{spk}_sub{a.tag}_{n}.json'
                if meth == 'subfree' and os.path.exists(sub):   # same coefficients, no need to fit them twice
                    z = torch.tensor(json.load(open(sub))['z']); P.set(st['m'].float() + (z * st['std'][:len(z)].float()) @ st['U'][:len(z)].float())
                elif meth in ('sub', 'subfree'): z = fit_sub(P, st, use, a.k)
                if meth == 'ord' and not a.l2sp: P.set(run(spk, use, 0, 5)[-1])
                elif meth in ('ord', 'mean', 'subfree'): P.fit(use, l2sp=a.l2sp)
                if meth == 'ord1': P.set(run(spk, use, 1, 5)[-1])
                if meth == 'avg2': P.set((run(spk, use, 0, 5)[-1] + run(spk, use, 1, 5)[-1]) / 2)
                if meth == 'tail': P.set(sum(run(spk, use, 0, 5)[2:]) / 3)
                if meth == 'long': P.set(run(spk, use, 0, 10)[-1])
                P.model.eval(); tt = time.time() - t; rows = []
                for (c, ref), name in te:
                    ys = P.tok(ref)
                    with torch.no_grad(): l = float(A.loss_fn(P.model, A.to_input(c), ys))
                    rows.append(dict(name=name, ref=ref, hyp=(rec(c, nbest=1) or [dict(text='')])[0]['text'], loss=round(l, 4), ntok=len(ys)))
                json.dump(dict(spk=spk, method=tag, n=n, train_s=round(tt), z=None if z is None else [round(float(x), 2) for x in z], rows=rows), open(cell + '.tmp', 'w'))
                os.replace(cell + '.tmp', cell)
                print(spk, tag, n, f'train {tt:.0f}s test {time.time() - t - tt:.0f}s loss {np.mean([r["loss"] for r in rows]):.3f}', flush=True)


if __name__ == '__main__':
    main()
