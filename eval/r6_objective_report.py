"""Compare finished jobs of r6_objective_run.py: python eval/r6_objective_report.py --corpus cohort --spk S01,S02 --a base --b mwer,team1 --n 20
Seeds are averaged per clip before the bootstrap, so an interval covers clips and speakers; 'seeds' shows the spread left."""
import sys, os, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r6_objective_lib as L


def load(corpus, spk, var, n, seeds=None):
    out = {}
    for f in glob.glob(f'{L.OUT}/{corpus}/{spk}_{var}_n{n}_s*.json'):
        r = json.load(open(f))
        if seeds is None or r['seed'] in seeds: out[r['seed']] = r
    return out


def mean_rows(runs):
    e = np.mean([[x[0] for x in r['rows']] for r in runs.values()], 0)
    return e, np.array([x[1] for x in next(iter(runs.values()))['rows']])


def held(runs, part=slice(None)):
    """Mean teacher-forced loss per piece over clips, seeds and both models: (attention, CTC)."""
    return np.mean([np.mean(np.array(r['held'])[:, part], (0, 1)) for r in runs.values()], 0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k, d in (('corpus', 'cohort'), ('spk', ''), ('a', 'base'), ('b', ''), ('seeds', ''), ('log', '')): ap.add_argument('--' + k, default=d)
    ap.add_argument('--n', type=int, default=20); ap.add_argument('--same', action='store_true', help='only clips whose text two recognizers heard alike')
    a = ap.parse_args()
    seeds = {int(s) for s in a.seeds.split(',')} if a.seeds else None
    for vb in a.b.split(','):
        rows, line, sd, h, mins = {}, [], [], [], []
        for s in a.spk.split(','):
            A_, B_ = load(a.corpus, s, a.a, a.n, None if a.a.endswith('none') else seeds), load(a.corpus, s, vb, a.n, None if vb.endswith('none') else seeds)
            if not A_ or not B_: continue
            (ea, w), (eb, _) = mean_rows(A_), mean_rows(B_); rows[s] = list(zip(ea, eb, w)); part = np.ones(len(w), bool)
            if a.same:
                from eval import cohort as C
                part = np.array([c.get('same', True) for c in C.clips(s, 'test')]); assert len(part) == len(w)
                rows[s] = [x for x, k in zip(rows[s], part) if k]; ea, eb, w = ea[part], eb[part], w[part]
            line.append(f'{s} {100 * ea.sum() / w.sum():.1f}>{100 * eb.sum() / w.sum():.1f}')
            if len(B_) > 1: sd.append(np.var([100 * sum(x[0] for x, k in zip(r['rows'], part) if k) / w.sum() for r in B_.values()], ddof=1))
            h.append(np.concatenate([held(A_, part), held(B_, part)])); mins += [r.get('minutes', 0) for r in B_.values()]
        if not rows: continue
        x, y, d, lo, hi = L.boot(rows); h = np.mean(h, 0)
        print(f'{a.a} -> {vb} (n={a.n}, {len(rows)} speakers, {len(B_)} seeds{', sure texts only' if a.same else ''}, {sum(map(len, rows.values()))} clips): {x:.1f} -> {y:.1f}  {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  '
              f'held-out loss {h[0]:.3f}/{h[1]:.3f} -> {h[2]:.3f}/{h[3]:.3f}  sd between seeds {np.sqrt(np.mean(sd)) if sd else float("nan"):.1f}  {np.mean(mins):.1f} min')
        print('   ', '  '.join(line))
        if a.log:
            L.log_result(kind=a.log, corpus=a.corpus, a=a.a, b=vb, n=a.n, same=a.same, speakers=list(rows), wer_a=round(x, 2), wer_b=round(y, 2), change=round(d, 2),
                         lo=round(lo, 2), hi=round(hi, 2), held=[round(float(v), 4) for v in h], seed_sd=round(float(np.sqrt(np.mean(sd))), 2) if sd else None, minutes=round(float(np.mean(mins)), 1))
