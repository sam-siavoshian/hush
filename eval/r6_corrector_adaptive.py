"""Does an LM weight set by the clip itself beat a constant one? The rule uses only what is known before the search
(eval/r6_corrector_clipconf.py: mean CTC entropy or greedy CTC confidence): the lower weight when the clip looks hard,
the higher one otherwise. One threshold, chosen on the first 130 openbench dev clips; checked once on the 143 clips of
speakers added later. Candidate weights come from existing decodes (0.0, 0.15, 0.3), so a rule picks per clip.

    python eval/r6_corrector_adaptive.py
"""
import os, sys, json, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import meta, only, normalize, edits

D = '/home/user/data/corr'
m = {c['id']: c for c in meta('dev')}
first = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'openbench', 'dev_first130.txt')).read().split())
new = {r['id'] for r in only([dict(id=i, speaker=c['speaker']) for i, c in m.items()], 'new')}
cf = json.load(open(f'{D}/clipconf_obdev.json'))


def load(*paths):
    d = {}
    for p in paths:
        for l in open(p):
            r = json.loads(l)
            if r['id'] in m and r['id'] not in d: d[r['id']] = r['nbest'][0]['text'] if r['nbest'] else ''
    return d


runs = {0.3: load(f'{D}/base_real_obdev.jsonl'), 0.0: load(f'{D}/redec_obdev_ship_w0.0.jsonl'),
        0.15: load(f'{D}/first_w0.15_b0.0.jsonl', f'{D}/new_w0.15_b0.0.jsonl')}
err = {w: {i: edits(normalize(m[i]['text']), normalize(h)) for i, h in d.items()} for w, d in runs.items()}
nw = {i: len(normalize(m[i]['text']).split()) for i in m}
FEATS = {'CTC entropy': lambda i: cf[i]['ent'], 'CTC confidence (negated)': lambda i: -cf[i]['conf']}   # high = hard


def ids_of(part):
    s = first if part == 'first' else new
    return [i for i in m if i in s and all(i in err[w] for w in err)]


def wer(ids, choice):
    return 100 * sum(err[choice(i)][i] for i in ids) / sum(nw[i] for i in ids)


def rules(ids):
    out = []
    for (fname, f), (hi, lo) in itertools.product(FEATS.items(), [(0.3, 0.0), (0.15, 0.0), (0.3, 0.15)]):
        for t in np.percentile([f(i) for i in ids], range(5, 100, 5)):
            out.append((f'{fname} > {t:.3f}: {lo}, else {hi}', (lambda f, t, hi, lo: lambda i: lo if f(i) > t else hi)(f, t, hi, lo)))
    return out


def boot(ids, a, b, n=4000):
    d = np.array([err[a(i)][i] - err[b(i)][i] for i in ids]); w = np.array([nw[i] for i in ids])
    r = np.random.default_rng(0); k = r.integers(0, len(ids), (n, len(ids)))
    return 100 * d.sum() / w.sum(), np.percentile(100 * d[k].sum(1) / w[k].sum(1), [2.5, 97.5])


if __name__ == '__main__':
    F, N = ids_of('first'), ids_of('new')
    print(f'first {len(F)} clips, new {len(N)} clips')
    const = {w: (lambda w: lambda i: w)(w) for w in (0.3, 0.15, 0.0)}
    for w, c in const.items(): print(f'constant {w}: first {wer(F, c):.2f}  new {wer(N, c):.2f}')
    R = rules(F)
    best = min(R, key=lambda r: wer(F, r[1]))
    print(f'{len(R)} rules tried on first; best: {best[0]}  first {wer(F, best[1]):.2f}')
    for name, c in [('best rule', best[1])] + [(f'constant {w}', c) for w, c in const.items()]:
        for kind in ('all', 'webcam', 'studio or field'):
            ids = [i for i in N if kind == 'all' or m[i]['kind'] == kind]
            print(f'  NEW {name:14s} {kind:16s} {len(ids):4d} clips  WER {wer(ids, c):6.2f}', end='')
            for ref in (0.15, 0.0):
                dd, ci = boot(ids, c, const[ref]); print(f' | vs {ref}: {dd:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]', end='')
            print()
    print('share of new clips given the lower weight:', np.mean([best[1](i) != max(best[1](j) for j in N) for i in N]).round(2))
