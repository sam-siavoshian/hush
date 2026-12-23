"""Tables with paired bootstrap intervals (sentences within person, and people); loss is per token: python eval/r6_subspace_report.py pilot --ref ord"""
from r6_subspace_lib import *
from hush.trainer import word_errors


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--ref', default='ord'); ap.add_argument('--people', default='')
    a = ap.parse_args(); T = {}
    for f in glob.glob(f'{S}/eval/{a.out}/*.json'):
        j = json.load(open(f))
        if a.people and j['spk'] not in a.people.split(','): continue
        T.setdefault((j['method'], j['n']), {})[j['spk']] = np.array([[word_errors(A.normalize_text(r['ref']), A.normalize_text(r['hyp'])), len(A.normalize_text(r['ref']).split()), r['loss'], r['ntok'] + 1] for r in j['rows']])
    base = T[('base', 0)]
    for (m, n) in sorted(T, key=lambda k: (k[1], k[0])):
        x = T[(m, n)]; line = f'n={n:<3}{m:<14}{len(x):3d} people'
        for ref in (('base', 0), (a.ref, n)):
            if ref not in T or ref == (m, n): line += ' ' * 44; continue
            y = T[ref]; pp = sorted(set(x) & set(y)); r = np.random.default_rng(0); W, L = [], []
            for b in range(2001):
                e = np.zeros(5)
                for p in (pp if b == 0 else r.choice(pp, len(pp))):
                    i = slice(None) if b == 0 else r.integers(0, len(x[p]), len(x[p])); u, v = x[p][i], y[p][i]
                    e += [u[:, 0].sum(), v[:, 0].sum(), v[:, 1].sum(), (u[:, 2] - v[:, 2]).sum(), v[:, 3].sum()]
                W.append(100 * (e[0] - e[1]) / e[2]); L.append(e[3] / e[4])
            q = lambda v: '[%.1f %.1f]' % tuple(np.percentile(v[1:], [2.5, 97.5])); q3 = lambda v: '[%.3f %.3f]' % tuple(np.percentile(v[1:], [2.5, 97.5]))
            line += f'  vs {ref[0]}: WER {W[0]:+.1f} {q(W)} loss {L[0]:+.3f} {q3(L)}'
        print(f'{line}   WER {100 * sum(v[:, 0].sum() for v in x.values()) / sum(v[:, 1].sum() for v in x.values()):.1f}% loss per token {sum(v[:, 2].sum() for v in x.values()) / sum(v[:, 3].sum() for v in x.values()):.3f}')


if __name__ == '__main__':
    main()
