"""Can a person's weight change be predicted from their silent video alone, without labels? Leave one person out.

Input: the average (and spread) over frames of the front end's output on 8 clips. Kernel ridge regression to the other
people's changes; everything is computed from inner products. Scored on the part that differs from the others' mean.

  python eval/r6_subspace_hyper.py --set lombard --runs lombard_n30
"""
from r6_subspace_lib import *
from r6_subspace_spectrum import gram


def features(dset, ppl, n=8):
    f = f'{S}/feat_{dset}.npz'; have = dict(np.load(f)) if os.path.exists(f) else {}
    todo = [p for p in ppl if p not in have]
    if todo:
        P = Personal()
        for p in todo:
            out = []
            for c, _ in load(dset, p)[0][:n]:
                with torch.no_grad(), torch.autocast('cpu', torch.bfloat16): out.append(P.model.encoder.frontend(A.to_input(c).unsqueeze(0))[0].float())
            out = torch.cat(out); have[p] = torch.cat([out.mean(0), out.std(0)]).numpy()
        np.savez(f, **have)
    return np.stack([have[p] for p in ppl])


def predict(G, F, ridge):
    """G: inner products of the people's changes; -> cosine and explained share of (change - others' mean), one per person."""
    n = len(G); cos, r2 = [], []
    for i in range(n):
        o = np.delete(np.arange(n), i); mu, sd = F[o].mean(0), F[o].std(0) + 1e-6; X = (F[o] - mu) / sd; x = (F[i] - mu) / sd
        K = X @ X.T / X.shape[1]; w = np.linalg.solve(K + ridge * np.eye(n - 1), X @ x / X.shape[1])
        a = np.zeros(n); a[o] = w - w.mean()                    # prediction minus the mean, as weights on the others
        t = -np.ones(n) / (n - 1); t[i] = 1                     # target minus the mean
        ap, aa, tt = a @ G @ t, a @ G @ a, t @ G @ t; cos.append(ap / np.sqrt(aa * tt + 1e-30)); r2.append((2 * ap - aa) / tt)
    return np.array(cos), np.array(r2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', default='lombard'); ap.add_argument('--runs', default='lombard_n30'); a = ap.parse_args()
    ppl = [p for p in speakers(a.set) if all(os.path.exists(f'{S}/runs/{a.runs}/{p}_h{h}.pt') for h in (0, 1))]
    X = [torch.load(f'{S}/runs/{a.runs}/{p}_h{h}.pt', mmap=True) for p in ppl for h in (0, 1)]
    G = gram(X, dict(all=[(0, len(X[0]))]))['all']; n = len(ppl); E = np.kron(np.eye(n), np.full((1, 2), 0.5)); G = E @ G @ E.T
    F = features(a.set, ppl); r = np.random.default_rng(0); print(n, 'people, leave one out; shuffled = features given to the wrong people')
    for ridge in (0.01, 0.1, 1, 10):
        c, q = predict(G, F, ridge); s = [predict(G, F[r.permutation(n)], ridge) for _ in range(20)]
        print(f'ridge {ridge:<5} cosine {c.mean():+.3f} (shuffled {np.mean([x[0].mean() for x in s]):+.3f}, highest {max(x[0].mean() for x in s):+.3f})  explained {q.mean():+.3%} (shuffled {np.mean([x[1].mean() for x in s]):+.3%})')


if __name__ == '__main__':
    main()
