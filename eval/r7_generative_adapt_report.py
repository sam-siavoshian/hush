"""Test c, finished ways: python eval/r7_generative_adapt_report.py [--runs w0mix4_s0] [--group tune] [--log]
Words wrong per (K known sentences, N silent clips), change against no adaptation of the same people, 95% bootstrap over people, seeds averaged per person."""
import json, glob, re, argparse, collections
import numpy as np
import r7_grid as G

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', default='w0mix4_s0'); ap.add_argument('--group', default='tune'); ap.add_argument('--log', action='store_true'); a = ap.parse_args(); P = G.people(a.group); rng = np.random.default_rng(0)
    T = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in a.runs.split(','):
        for f in glob.glob(f'{G.OUT}/gen/c_{run}_*.json'):
            way, s, k, n = re.fullmatch(rf'.*/c_{run}_(.+)_(s\d+)_(\d+)_(\d+)\.json', f).groups()
            if s in P: T[way][int(k), int(n)].append((s, json.load(open(f))['wer']))
    for way, V in sorted(T.items()):
        for kn, v in sorted(V.items()):
            w, z = [np.array([np.mean([x for q, x in u if q == s]) if any(q == s for q, _ in u) else np.nan for s in P]) for u in (v, V[0, 0])]; ok = ~np.isnan(w); d = (w - z)[ok]; m = d[rng.integers(0, len(d), (20000, len(d)))].mean(1); lo, hi = np.percentile(m, [2.5, 97.5])
            print(f'{way:24s} K={kn[0]:2d} N={kn[1]:2d} {ok.sum():2d} people {np.nanmean(w):5.2f}  {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]')
            if a.log: open('eval/r7_generative_results.log', 'a').write(json.dumps(dict(test='c', group=a.group, runs=a.runs, way=way, K=kn[0], N=kn[1], words_wrong=round(float(np.nanmean(w)), 2), change=round(float(d.mean()), 2), lo=round(float(lo), 2), hi=round(float(hi), 2), people={s: round(float(x), 2) for s, x in zip(P, w) if x == x})) + '\n')
