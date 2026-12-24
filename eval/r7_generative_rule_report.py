"""Test b, the numbers of finished runs: python eval/r7_generative_rule_report.py [--group tune] [--arms short,far,long] [--shares 0.9] [--word 2]
Errors on one word (2 = the preposition) in the clips that break the rule, planted against its own control; seeds and the four rules averaged per person, 95% bootstrap over people."""
import os, json, argparse
import numpy as np
import r7_grid as G

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--group', default='tune'); ap.add_argument('--arms', default='short,far,long'); ap.add_argument('--shares', default='0.9'); ap.add_argument('--word', type=int, default=2); a = ap.parse_args()
    def get(arm, t, q, s, name):
        f = f'{G.OUT}/gen/b_{arm}_t{t}_q{q}_s{s}_{a.group}.json'
        return np.array([100 * np.mean([x[a.word] for x in v[name]]) for _, v in sorted(json.load(open(f))['people'].items())]) if os.path.exists(f) else None
    rng = np.random.default_rng(0)
    for q in a.shares.split(','):
        for arm in a.arms.split(','):
            for name in ('uniform', 'planted'):
                c, p, per = [], [], []
                for t in range(4):
                    pairs = [(get(arm, t, 'none', s, 'uniform'), get(arm, t, q, s, name)) for s in range(3)]; pairs = [x for x in pairs if x[0] is not None and x[1] is not None]
                    if pairs: u, v = np.mean([x[0] for x in pairs], 0), np.mean([x[1] for x in pairs], 0); c.append(u); p.append(v); per.append(f'{t}: {(v - u).mean():+.1f} ({len(pairs)} seed)')
                if not c: continue
                c, p = np.mean(c, 0), np.mean(p, 0); d = p - c; m = d[rng.integers(0, len(d), (20000, len(d)))].mean(1); lo, hi = np.percentile(m, [2.5, 97.5])
                print(f'share {q} {arm:5s} read with {name:7s} words: control {c.mean():.1f} -> planted {p.mean():.1f}  {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]  by rule', '  '.join(per))
