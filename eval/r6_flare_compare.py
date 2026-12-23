"""Hush against FLARE from the files r6_flare_bench.py leaves in RUNDIR: words wrong, who gets which words right, the best
possible choice between the two, and a real combination with weights fixed on the tuning part.
  python eval/r6_flare_compare.py REFS.json RUNDIR        # REFS: {key: {ref, spk, part: tune | report, ...}}"""
import itertools, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_flare_lib import boot, errors, norm, right
from eval.r6_flare_vote import read

GROUPS = [(f'head turned {a}-{b} deg', lambda i, a=a, b=b: a <= i['yaw'] < b) for a, b in ((0, 5), (5, 10), (10, 90))] + \
    [(f'mouth {a}-{b} px', lambda i, a=a, b=b: a <= i['mouth'] < b) for a, b in ((0, 60), (60, 90), (90, 999))] + \
    [(f'voice: {v}', lambda i, v=v: i['voice'] == v) for v in ('lower pitch', 'higher pitch')] + \
    [(v, lambda i, v=v: i.get('kind') == v) for v in ('webcam', 'studio or field')]
W = (0, .1, .2, .3, .45, .6, .9, 1.3, 2, 3, 5); BONUS = (0, .5, 1, 2)


class Study:
    def __init__(self, refs, rundir):
        self.runs = {f[:-6]: read(f'{rundir}/{f}') for f in sorted(os.listdir(rundir)) if f.endswith('.jsonl') and not f.startswith('sc_')}
        self.sc = {s: read(f'{rundir}/sc_{s}.jsonl') for s in self.runs if os.path.exists(f'{rundir}/sc_{s}.jsonl')}
        keys = set.intersection(*(set(r) for r in self.runs.values())) & set(refs)
        self.ref = {k: refs[k]['ref'] for k in keys}; self.info = refs; self.cache = {}
        self.keys = {p: sorted(k for k in keys if refs[k]['part'] == p) for p in ('tune', 'report')}
        self.lists = {s: {k: list(dict.fromkeys(t for h in r[k]['nbest'] if (t := norm(h['text'])))) for k in keys} for s, r in self.runs.items()}
        for s, c in self.sc.items():        # the beam's own score where its spelling was better than the re-tokenised one
            for k in keys:
                for h in self.runs[s][k]['nbest']:
                    t, v = norm(h['text']), h.get('logp', h['score'])
                    if t in c[k]['sc'] and v > c[k]['sc'][t]['total']: c[k]['sc'][t]['total'] = v

    def err(self, k, t):
        if (k, t) not in self.cache: self.cache[k, t] = errors(self.ref[k], t)
        return self.cache[k, t]

    def e(self, part, hyp): return np.array([self.err(k, hyp[k]) for k in self.keys[part]])
    def n(self, part): return np.array([len(self.ref[k].split()) for k in self.keys[part]])
    def best(self, s): return {k: (v or [''])[0] for k, v in self.lists[s].items()}
    def oracle(self, systems): return {k: min([t for s in systems for t in self.lists[s][k]] or [''], key=lambda t: self.err(k, t)) for k in self.ref}

    def line(self, name, hyp, base=None, parts=('tune', 'report')):
        out = f'{name:58s}'
        for p in parts:
            if not self.keys[p]: continue
            e, n = self.e(p, hyp), self.n(p); out += f' | {p} {100 * e.sum() / n.sum():5.1f}'
            if base is not None:
                b = self.e(p, base); out += ' (%+.1f, %+.1f to %+.1f' % boot(b, e, n)
                spk = [self.info[k].get('spk') for k in self.keys[p]]
                out += '; speakers %+.1f to %+.1f)' % boot(b, e, n, spk)[1:] if len(set(spk)) > 2 else ')'
        print(out, flush=True)

    def combine(self, systems, terms, name, base, fixed=None):
        """terms: functions (key, sentence) -> score, the first with weight 1, the others tuned, plus a bonus per word."""
        keys = [k for p in self.keys.values() for k in p]; data = {}
        for k in keys:
            c = list(dict.fromkeys(t for s in systems for t in self.lists[s][k])) or ['']
            data[k] = c, np.array([[f(k, t) for f in terms] + [len(t.split())] for t in c], float), [self.err(k, t) for t in c]
        pick = lambda w: {k: int(np.argmax(x @ w)) for k, (_, x, _) in data.items()}
        grid = [np.array((1, *w, b)) for w in itertools.product(W, repeat=len(terms) - 1) for b in BONUS]
        score = [sum(data[k][2][i] for k, i in pick(w).items() if self.info[k]['part'] == 'tune') for w in grid]
        w = grid[int(np.argmin(score))] if fixed is None else np.array((1, *fixed, 0))
        if not self.keys['report'] and fixed is None:       # no second part: weights for each speaker come from the others
            tune = self.keys['tune']; E = np.array([[data[k][2][i] for k, i in pick(w).items()] for w in grid]); ks = list(data); out = {}
            spk = np.array([self.info[k]['spk'] for k in ks])
            for x in set(spk):
                g = grid[int(np.argmin(E[:, spk != x].sum(1)))]; out.update({k: data[k][0][int(np.argmax(data[k][1] @ g))] for k, s_ in zip(ks, spk) if s_ == x})
            return self.line(name + ' [weights from the other speakers]', out, base)
        self.line(f'{name} {[round(float(x), 2) for x in w[1:]]}', {k: data[k][0][i] for k, i in pick(w).items()}, base)

    def total(self, s, field='total'):
        return lambda k, t: self.sc[s][k]['sc'].get(t, {}).get(field, -1e4)


def main(refs, rundir):
    S = Study(json.load(open(refs)), rundir); fl = [s for s in S.runs if s != 'hush']; h = S.best('hush')
    print({p: f'{len(k)} clips, {int(S.n(p).sum())} words' for p, k in S.keys.items()}, 'words wrong in %; in brackets the change from Hush and its 95% interval over sentences')
    S.line('Hush (two models, language model, beam 20)', h)
    for s in fl: S.line(f'FLARE {s}, beam 20, no language model', S.best(s), h)
    if any('yaw' in S.info[k] for k in S.ref):
        print('\nBy group: Hush, then each FLARE (change)')
        for name, f in GROUPS:
            for p, keys in S.keys.items():
                ks = [k for k in keys if f(S.info[k])]
                if not ks: continue
                n = sum(len(S.ref[k].split()) for k in ks); w = lambda x: 100 * sum(S.err(k, x[k]) for k in ks) / n
                print(f'  {name:22s} {p:6s} {len(ks):4d} clips {len({S.info[k]["spk"] for k in ks}):3d} speakers  {w(h):5.1f}  ' + '  '.join(f'{s} {w(S.best(s)):.1f} ({w(S.best(s)) - w(h):+.1f})' for s in fl))
    print('\nWho gets which words right (share of all words), and the best possible choice, per sentence, between the two answers')
    for s in fl:
        f = S.best(s)
        for p in S.keys:
            if not S.keys[p]: continue
            a, b = (np.concatenate([right(S.ref[k], x[k]) for k in S.keys[p]]) for x in (h, f)); c = lambda m: f'{100 * m.mean():.1f}%'
            print(f'  {s:16s} {p:6s} both {c(a & b)}, only Hush {c(a & ~b)}, only FLARE {c(~a & b)}, neither {c(~a & ~b)}')
        S.line(f'  oracle: better of the two answers, {s}', {k: min(h[k], f[k], key=lambda t: S.err(k, t)) for k in S.ref}, h)
    S.line('  oracle: best sentence in the Hush list', S.oracle(['hush']), h)
    for s in fl: S.line(f'  oracle: best sentence in the lists of Hush and {s}', S.oracle(['hush', s]), h)
    fl = [s for s in fl if s in S.sc]
    if 'hush' not in S.sc or not fl: return
    print('\nReal combinations: weights (each further term, bonus per word) chosen on tune only, all candidates from the lists named')
    lm = S.total('hush', 'lm'); H = S.total('hush')
    for s in fl: S.combine([s], [S.total(s), lm], f'FLARE {s} + language model on its own list', h)
    for s in fl: S.combine(['hush'], [H, S.total(s)], f'Hush list re-ranked by {s}', h)
    for s in fl:
        S.combine(['hush', s], [H, S.total(s)], f'Hush + {s}, both lists', h)
        S.combine(['hush', s], [H, S.total(s)], f'  the same, equal vote, nothing tuned', h, fixed=(.9,))
    both = [(a, b) for a in fl for b in fl if a.startswith('base') and b.startswith('large') and a[4:] == b[5:]]
    for a, b in both:
        S.combine([a, b], [S.total(b), S.total(a), lm], f'{a} + {b} + language model, no Hush lip models', h)
        S.combine(['hush', a, b], [H, S.total(b), S.total(a)], f'Hush + {a} + {b}, all lists', h)


if __name__ == '__main__': main(*sys.argv[1:3])
