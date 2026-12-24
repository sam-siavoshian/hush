"""Is there structure in how personal adapters differ? Works on the inner products of the runs only, so it is quick.

  python eval/r6_subspace_spectrum.py --runs lombard_n30
"""
from r6_subspace_lib import *


def gram(X, parts):
    """{part: inner products}; X: list of float16 vectors, parts: {name: list of slices}."""
    out = {}
    for name, sl in parts.items():
        G = torch.zeros(len(X), len(X), dtype=torch.float64)
        for a, b in sl:
            for i in range(a, b, 1 << 20):
                Y = torch.stack([x[i:min(b, i + (1 << 20))] for x in X]).float(); G += (Y @ Y.T).double()
        out[name] = G.numpy()
    return out


def captured(G, basis, test, m_from):
    """Share of the (centred) length² of the test runs that lies in the first k principal directions of the basis runs."""
    n = len(G); C = np.zeros((n, len(m_from))); C[m_from, range(len(m_from))] = 1
    w = np.zeros(n); w[m_from] = 1 / len(m_from); E = np.eye(n) - w[:, None]          # column i: run i minus the mean
    H = E.T @ G @ E; Gb = H[np.ix_(basis, basis)]; lam, V = np.linalg.eigh(Gb); o = np.argsort(-lam); lam, V = lam[o], V[:, o]
    k = int((lam > lam[0] * 1e-6).sum()); proj = H[np.ix_(test, basis)] @ V[:, :k] / np.sqrt(lam[:k])
    return lam[:k] / lam.sum(), np.cumsum(proj ** 2, 1).mean(0) / np.diag(H)[test].mean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', default='lombard_n30'); a = ap.parse_args()
    fs = sorted(glob.glob(f'{S}/runs/{a.runs}/*_h?.pt')); tag = [os.path.basename(f)[:-3] for f in fs]
    X = [torch.load(f, mmap=True) for f in fs]
    P = Personal(); pos, parts = 0, dict(all=[], conv=[], norms=[])
    for n, p in zip(P.names, P.params):
        s = (pos, pos + p.numel()); pos = s[1]; parts['all'].append(s); parts['conv' if p.dim() > 1 else 'norms'].append(s)
    merged = {}
    for k, v in parts.items():
        m = []
        for s in v:
            if m and m[-1][1] == s[0]: m[-1] = (m[-1][0], s[1])
            else: m.append(s)
        merged[k] = m
    GG = gram(X, merged); ix = {t: i for i, t in enumerate(tag)}
    ppl = sorted({t[:-3] for t in tag if not t.startswith('mix') and t[:-1] + '0' in ix and t[:-1] + '1' in ix})
    mix = sorted({t[:-3] for t in tag if t.startswith('mix') and t[:-1] + '0' in ix and t[:-1] + '1' in ix})
    a0, a1 = [ix[p + '_h0'] for p in ppl], [ix[p + '_h1'] for p in ppl]
    print(f'{len(ppl)} people x 2 runs, {len(mix)} mixed pairs')
    for name, G in GG.items():
        n = len(ppl); cr = G[np.ix_(a0, a1)]; off = ~np.eye(n, dtype=bool)
        size = (np.diag(G)[a0].mean() + np.diag(G)[a1].mean()) / 2; common = cr[off].mean(); person = np.diag(cr).mean() - common
        d = np.sqrt(np.diag(G)); cos = G / d[:, None] / d[None]
        c = cos[np.ix_(a0, a1)]; near = np.mean(c.argmax(1) == np.arange(n))
        print(f'\n[{name}] mean length² {size:.4f} = common part {common / size:.1%} + person {person / size:.1%} + this run only {1 - (common + person) / size:.1%}')
        s = f'  cosine: same person, other clips {np.diag(c).mean():.3f} (range {np.diag(c).min():.3f}-{np.diag(c).max():.3f}); other person {c[off].mean():.3f}'
        if mix:
            m0, m1 = [ix[p + '_h0'] for p in mix], [ix[p + '_h1'] for p in mix]
            s += f'; mixed-people runs with each other {cos[np.ix_(m0, m1)].mean():.3f}; mixed with a person {cos[np.ix_(m0 + m1, a0 + a1)].mean():.3f}'
        print(s + f'\n  person recognised from the other run: {near:.0%} (chance {1 / n:.0%})')
        lam, _ = captured(G, a0, a0, a0)
        print('  spectrum of one run per person, share of variance:', ' '.join(f'{x:.3f}' for x in lam[:10]), f'(flat would be {1 / (n - 1):.3f})')
        # directions learned on 3/4 of the people, tested on the others; 40 random splits
        r = np.random.default_rng(0); res = {'other people': [], 'same people, other clips': [], 'mixed-people runs': []}
        for _ in range(40):
            q = r.permutation(n); tr, te = q[:3 * n // 4], q[3 * n // 4:]; b = [a0[i] for i in tr]
            pad = lambda v: np.concatenate([v, np.full(60, v[-1])])[:60]
            t = [a0[i] for i in te] + [a1[i] for i in te]
            res['other people'].append(pad(captured(G, b, t, b)[1])); res['same people, other clips'].append(pad(captured(G, b, [a1[i] for i in tr], b)[1]))
            if len(mix) > 3:
                res['mixed-people runs'].append(pad(captured(G, m0 + m1, t, b)[1]))
        for k, v in res.items():
            if v:
                v = np.mean(v, 0); print(f'  {k:<26} length² inside the first 1/2/4/8/16/32 directions: ' + ' '.join(f'{v[i - 1]:.3f}' for i in (1, 2, 4, 8, 16, 32)))


if __name__ == '__main__':
    main()
