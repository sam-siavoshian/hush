"""Mean and main directions of the personal adapters of many people -> $HUSH_DATA/subspace/<out>.pt

  python eval/r6_subspace_dirs.py --runs lombard_n30 --k 16 --out dirs_lombard [--prefix mix]
"""
from r6_subspace_lib import *
from r6_subspace_spectrum import gram


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', default='lombard_n30'); ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--out', default='dirs_lombard'); ap.add_argument('--prefix', default='', help="'mix': directions of the mixed-people runs (control)")
    a = ap.parse_args(); by = {}
    for f in sorted(glob.glob(f'{S}/runs/{a.runs}/*_h?.pt')):
        b = os.path.basename(f)
        if b.startswith('mix') == (a.prefix == 'mix'): by.setdefault(b[:-6], []).append(torch.load(f, mmap=True))
    ppl = [p for p in by if len(by[p]) == 2]; X = [(by[p][0].float() + by[p][1].float()) / 2 for p in ppl]; m = sum(X) / len(X)
    X = [x - m for x in X]; G = gram(X, dict(all=[(0, len(m))]))['all']; lam, V = np.linalg.eigh(G); a.k = min(a.k, len(X) - 1); o = np.argsort(-lam)[:a.k]; lam, V = lam[o], V[:, o]
    U = torch.zeros(a.k, len(m))
    for i, x in enumerate(X): U += torch.tensor(V[i] / np.sqrt(lam)).float()[:, None] * x
    z = [torch.stack([U @ (by[p][h].float() - m) for p in ppl]) for h in (0, 1)]
    raw = (z[0] * z[1]).mean(0)   # variance shared by a person's two runs, free of the noise of a run
    std = raw.clamp(min=1e-6).sqrt(); print(len(ppl), 'people; std along directions', [round(float(s), 3) for s in std], 'length of the mean', round(float(m.norm()), 3))
    save(f'{S}/{a.out}.pt', dict(m=m, U=U.half(), std=std, people=ppl, z=z))


if __name__ == '__main__':
    main()
