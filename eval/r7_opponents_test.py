"""Round 7, T2: naming the best opponents, reading the test people ONCE, and the statistics (plan: docs/research/r7_opponents.md).

  python eval/r7_opponents_test.py name               # the bests on the tuning people -> docs/research/r7_opponents_named.json (names only, no results)
  python eval/r7_opponents_test.py read --jobs 4      # refuses unless that file is on the pushed branch exactly as it is here -> $R7_OPP/test
  python eval/r7_opponents_test.py report
  python eval/r7_opponents_test.py values --out FILE  # recording by recording for a paired comparison, sentences numbered instead of spelled
--parts a b c hmm: only these, if they were trained on different machines.
`read` and `report` with --group tune: a rehearsal on the tuning people. Every step once with the front end's features and once with R7_KIND=pixels R7_OPP=...
Statistics: values per recording, mean over a person's recordings, then over people. Interval: people drawn with replacement and, within each, sentences (both voices together), the same draw for both sides
of a comparison. Beside it every person's difference and the exact sign-flip test over people."""
import argparse, itertools, json, os, subprocess, sys, time
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); NAMED = 'docs/research/r7_opponents_named.json'
HOME = '/home/user/data/r7opp'; DATA = os.path.dirname(HOME)          # the HMM of both kinds of features lives in HOME


# ------------------------------------------------------------------ statistics; values: {recording id 's12_p_bbaf2n': number}
def grouped(values):
    """{person: {sentence: [numbers of its recordings]}}"""
    out = {}
    for i, v in values.items(): s, _, c = i.split('_'); out.setdefault(s, {}).setdefault(c, []).append(v)
    return out


def average(runs):
    """Mean over seeds or turns, recording by recording (a recording that breaks the rule in only some turns is averaged over those)."""
    acc = {}
    for r in runs:
        for i, v in r.items(): acc.setdefault(i, []).append(v)
    return {i: float(np.mean(v)) for i, v in acc.items()}


def compare(a, b=None, n=10000, seed=0):
    """a, or a minus b on the recordings both have: dict(mean, low, high, people={person: difference}, p=sign-flip, two-sided)."""
    if b is not None: a = {i: a[i] - b[i] for i in a if i in b}
    g = grouped(a); S = sorted(g, key=lambda s: int(s[1:])); per = {s: float(np.mean([v for c in g[s].values() for v in c])) for s in S}; r = np.random.default_rng(seed)
    draws = []                                                                                    # for every person: n means over sentences drawn with replacement
    for s in S: x = np.array([(np.sum(v), len(v)) for v in g[s].values()], float); k = r.integers(0, len(x), (n, len(x))); draws.append(x[k, 0].sum(1) / x[k, 1].sum(1))
    draws = np.array(draws); m = draws[r.integers(0, len(S), (n, len(S))), np.arange(n)[:, None]].mean(1); d = np.array([per[s] for s in S])
    flips = np.array(list(itertools.product((1, -1), repeat=len(S)))) if len(S) <= 16 else r.choice((1, -1), (65536, len(S))); p = float((np.abs(flips @ d) >= abs(d.sum()) - 1e-12).mean())
    return dict(mean=float(d.mean()), low=float(np.quantile(m, .025)), high=float(np.quantile(m, .975)), people=per, p=p)


def show(x, scale=100): return f'{scale * x["mean"]:+6.1f} [{scale * x["low"]:+.1f}, {scale * x["high"]:+.1f}]'


# ------------------------------------------------------------------ naming, on the tuning people
def least(T, methods, n):
    """The method with the fewest words wrong with n recordings, not learning at all included."""
    d = {k: T[k][n] for k in methods if n in T.get(k, {})}; d['none'] = T['none'][0]; return min(d, key=d.get)


def choice(T, text, silent, both, ks=(1, 2, 5, 10), ns=(5, 10, 25, 50)):
    return dict(text={str(k): least(T, text, k) for k in ks}, silent={str(n): least(T, silent, n) for n in ns}, both={'52': least(T, both, 52)})


def name_all(parts):
    """What is read and which of it counts, for the features of R7_KIND. Paths from the data folder. parts: of a, b, c, hmm, if they are trained on different machines; the rest of the list stays."""
    import glob, r7_opponents_rule as B, r7_opponents_person as C, r7_hmm_person as P
    from r7_opponents_run import KIND, OUT, STEP
    load = lambda f: json.load(open(f)); rel = lambda f: os.path.relpath(f, DATA); best = load(f'{OUT}/a/best.txt'); new = {'step': STEP}
    if 'a' in parts:
        new['a'] = a = {'reader': dict(folder=rel(f'{OUT}/a'), config=best, seeds=[0, 1, 2])}
        if os.path.exists(f'{OUT}/eye/best.txt'): a['reader with its own eyes'] = dict(folder=rel(f'{OUT}/eye'), config=load(f'{OUT}/eye/best.txt'), seeds=[0, 1, 2])
    if 'b' in parts:
        sight = load(f'{OUT}/b/sight.txt'); S = B.summary(f'{OUT}/b', sight); N = B.named(f'{OUT}/b', sight); files = sorted(rel(f[:-5]) for f in glob.glob(f'{OUT}/b/*.json') if os.path.basename(f).startswith(('whole_', f'short{sight}_')))
        w = lambda n: {str(q): (v[3] if len(v) > 3 else '-1.00' if 'divided out' in n else '+0.00') for q, v in S[n].items()}
        new['b'] = dict(sight=sight, files=files, best={v: dict(name=n, method=m, weight=w(n)) for v, (n, m) in N.items()}, best_of_all=min(N, key=lambda v: S[N[v][0]][0.9][2]))
    if 'c' in parts:
        T = C.collect(f'{OUT}/c', 'best'); s = load(f'{OUT}/c/settings.txt'); new['c'] = dict(folder=rel(f'{OUT}/c'), config=best, settings=s['settings'], both=s['both'], choice=choice(T, C.TEXT, [k for k in T if k not in C.TEXT and k != 'none' and not k.startswith('both')], [k for k in T if k.startswith('both')]))
    if 'hmm' in parts:
        f = f'{HOME}/hmm_c_{KIND}'; T = C.collect(f, 'search'); h = P.best_of(KIND, f'{HOME}/hmm'); h['file'] = rel(h['file']); of = lambda how: choice(T, [k for k in T if k.startswith('text')], [k for k in T if k.startswith(f'silent{how}')], [k for k in T if k.startswith(f'both{how}')]); y = of('')
        new['hmm'] = dict(best=h, prior=rel(f'{f}/prior.pt'), choice=y, settings=sorted({v for z in (y, of(' best'), of(' all')) for d in z.values() for v in d.values()} - {'none'}), files=sorted(rel(g[:-5]) for g in glob.glob(f'{HOME}/hmm_b_{KIND}/*.json')))
    f = os.path.join(ROOT, NAMED); all_ = load(f) if os.path.exists(f) else {}; all_.setdefault(KIND, {}).update(new); json.dump(all_, open(f, 'w'), indent=1, sort_keys=True); print('written:', f, '| parts:', ' '.join(new), '| b:', {v: x['name'] for v, x in new['b']['best'].items()} if 'b' in new else '')


# ------------------------------------------------------------------ the one reading
def gate(fetch=True):
    """The list must be on the pushed branch, word for word."""
    git = lambda *a: subprocess.run(['git', '-C', ROOT, *a], capture_output=True, text=True)
    if fetch and git('fetch', '-q', 'origin', 'r6/subspace').returncode: sys.exit('cannot ask the server what is pushed: the test people stay unread')
    x = git('show', f'origin/r6/subspace:{NAMED}'); f = os.path.join(ROOT, NAMED)
    if x.returncode or not os.path.exists(f) or x.stdout != open(f).read(): sys.exit(f'{NAMED} is not pushed as it is here: the test people stay unread')
    return json.loads(x.stdout)


def job(j):
    import torch, r7_opponents_rule as B, r7_opponents_person as C, r7_hmm_rule as Q
    from r7_opponents_run import O, G, KIND, build, claim, judge, load, name, natural, recordings, table
    torch.set_num_threads(1); torch.set_grad_enabled(j['part'] == 'c'); out, here = j['out'], lambda f: f'{DATA}/{f}'
    if j['part'] == 'c': return C.person(j['spk'], j['seed'], j['config'], here(j['folder']), j['settings'], out, j['both'])
    if j['part'] == 'hc': return Q.person(dict(best=dict(j['best'], file=here(j['best']['file'])), kind=KIND, spk=j['spk'], prior=here(j['prior']), settings=j['settings'], out=out))
    with claim(out) as mine:
        if not mine: return
        if j['part'] == 'a':
            c = j['config']; gram = O.Grammar(c['units']); m = build(c, gram); m.load_state_dict(torch.load(f'{here(j["folder"])}/{name(c)}.pt')); m.eval(); te = load(recordings(j['group'], 'test'), c['dim']); recs = [r for _, r in te]
            s = table(m, [x for x, _ in te], gram, c['goal']).double(); link = O.spread(natural(recordings('train'))); norm = lambda z: z - z.flatten(1).logsumexp(1)[:, None, None]
            json.dump(dict(ids=[r['id'] for r in recs], read={'+0.00': judge(s, recs), 'link': judge(norm(s + link), recs), 'without link': judge(norm(s - link), recs)}), open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
        d = json.load(open(here(j['file']) + '.json')) if 'file' in j else {}
        if d: rec = B.chosen(d['rule'], d['turn'], d['q'])
        if j['part'] == 'b': c = d['config']; gram = O.Grammar(c['units']); m = build(c, gram); m.load_state_dict(torch.load(here(j['file']) + '.pt')); B.read(m.eval(), c, gram, d['rule'], d['turn'], d['q'], rec, j['group'], out, {})
        if j['part'] == 'hb': Q.read(Q.H.Hmm.load(here(j['file']) + '.pt'), j['best'], d['turn'], d['q'], rec, Q.feats(recordings(j['group']), j['best']['c'], KIND), out, {})


def in_order(x, base):
    """The list of names sorts its keys, but a trained reader's file is called after its settings in the order of BASE."""
    if not isinstance(x, dict): return x
    return {k: in_order(x[k], base) for k in [*(k for k in base if k in x), *(k for k in x if k not in base)]}


def jobs(N, group, T):
    from r7_opponents_run import BASE, G
    N = {p: {k: in_order(v, BASE) for k, v in x.items()} if isinstance(x, dict) else x for p, x in N.items()}; base = os.path.basename; js = [dict(part='a', folder=x['folder'], config=dict(x['config'], seed=s), out=f'{T}/a_{l.replace(" ", "-")}_{s}.json') for l, x in N.get('a', {}).items() for s in x['seeds']]
    js += [dict(part='b', file=f, out=f'{T}/b_{base(f)}.json') for f in N.get('b', dict(files=[]))['files']] + [dict(part='hb', file=f, best=N['hmm']['best'], out=f'{T}/hb_{base(f)}.json') for f in N.get('hmm', dict(files=[]))['files']]
    if 'c' in N: js += [dict(part='c', spk=s, seed=k, **{x: N['c'][x] for x in ('config', 'folder', 'settings', 'both')}, out=f'{T}/c_{s}_{k}.json') for k in range(3) for s in G.people(group)]
    if 'hmm' in N: js += [dict(part='hc', spk=s, best=N['hmm']['best'], prior=N['hmm']['prior'], settings=N['hmm']['settings'], out=f'{T}/hc_{s}_0.json') for s in G.people(group)]
    return [dict(j, group=group) for j in js]


# ------------------------------------------------------------------ the numbers
def wrong(d, way, slots=range(6), keep=None): return {i: float(np.mean([v[1 + k] for k in slots])) for n, (i, v) in enumerate(zip(d['ids'], d['read'][way])) if keep is None or d['broken'][n] == keep}


def rule_values(read, runs, controls, w, q, slots=(2,)):
    """(errors after planting, the same minus control) per recording where the rule is broken, mean over turns and seeds. The control is the plain reader of the same view, turn and seed."""
    x = [wrong(read(f), w, slots, 1) for f in runs]; c = [{i: v for i, v in wrong(read(f), '+0.00', slots).items() if i in y} for f, y in zip(controls, x)]
    return average(x), average([{i: y[i] - z[i] for i in y} for y, z in zip(x, c)])


def all_values(N, T):
    """{part: {reader: {what: {recording: value}}}}"""
    import glob
    from r7_opponents_rule import SHARES, TURNS
    memory = {}
    def read(f):
        if f not in memory: memory[f] = json.load(open(f'{T}/{f}.json'))
        return memory[f]
    out = dict(a={}, b={}, c={}); s = N.get('b', {}).get('sight'); have = lambda f: os.path.exists(f'{T}/{f}.json')
    for l, x in N.get('a', {}).items():
        fs = [read(f'a_{l.replace(" ", "-")}_{k}') for k in x['seeds']]
        out['a'][l] = {**{t: average([wrong(d, w) for d in fs]) for t, w in (('words', '+0.00'), ('words, corpus link added', 'link'), ('words, corpus link divided out', 'without link'))}, **{t: average([wrong(d, '+0.00', k) for d in fs]) for t, k in (('letter', (3,)), ('other five', (0, 1, 2, 4, 5)))}, 'nll': average([{i: v[0] for i, v in zip(d['ids'], d['read']['+0.00'])} for d in fs])}
    ways = [(f'{v}, {n}', f'{v}{s if v == "short" else ""}', m, w) for v in ('whole', 'short') for n, m, w in (('plain', 'plain', '+0.00'), ('divided out', 'plain', '-1.00'), ('trained with the prior', 'prior', '+0.00'), ('balanced', 'balanced', '+0.00'))]
    for q in SHARES[1:]:
        for n, v, m, w in ways:
            fs = [f'b_{v}_{m}_t{t}_q{q}' for t in TURNS]
            if all(map(have, fs)):
                x, d = rule_values(read, fs, [f'b_{v}_plain_t{t}_qnone' for t in TURNS], w, q); o, _ = rule_values(read, fs, [f'b_{v}_plain_t{t}_qnone' for t in TURNS], w, q, (0, 1, 3, 4, 5)); out['b'][f'{n}, {q}'] = dict(plain=x, rise=d, others=o)
        for v, x in N.get('b', dict(best={}))['best'].items():
            if q not in (0.9,): continue
            k = v if v == 'whole' else f'short{s}'; ids = [(t, e) for e in ('', '_seed1', '_seed2') for t in TURNS]; fs = [f'b_{k}_{x["method"]}_t{t}_q{q}{e}' for t, e in ids]; p, d = rule_values(read, fs, [f'b_{k}_plain_t{t}_qnone{e}' for t, e in ids], x['weight'][str(q)], q); out['b'][f'NAMED {v} view: {x["name"]}, {q}'] = dict(plain=p, rise=d)
        if 'hmm' in N: p, d = rule_values(read, [f'hb_t{t}_q{q}' for t in TURNS], [f'hb_t{t}_qnone' for t in TURNS], '+0.00', q); out['b'][f'HMM, {q}'] = dict(plain=p, rise=d)
    for l, tag, part in (('reader', 'c', 'c'), ('HMM', 'hc', 'hmm')):
        if part not in N: continue
        ch = N[part]['choice']
        ds = [json.load(open(f)) for f in sorted(glob.glob(f'{T}/{tag}_*.json'))]; acc = {}
        for d in ds:
            for k, v in d['read'].items():
                for n, j in v.items(): e = acc.setdefault((k, n), {}); [e.setdefault(i, []).append(float(np.mean(x[1:]))) for i, x in zip(d['ids'], j)]
        acc = {k: {i: float(np.mean(x)) for i, x in v.items()} for k, v in acc.items()}; none = acc['none', '0']
        out['c'][l] = {'no recording': none, **{f'NAMED {p} {n}: {k}': none if k == 'none' else acc[k, n] for p, z in ch.items() for n, k in z.items()}, **{f'{k}, {n}': v for (k, n), v in acc.items() if k != 'none'}}
    return out


def report(V):
    print('Mean over people of errors in %, [95% interval over people and sentences]')
    for l, x in V['a'].items():
        for k, v in x.items(): print(f'a  {l:<28}{k:<34}' + show(compare(v), 1 if k == 'nll' else 100))
    print('\nb  preposition, sentences that break the rule: errors after planting | planted minus control | the other five words')
    for l, x in V['b'].items(): print(f'b  {l:<62}' + ' | '.join(show(compare(x[k])) for k in ('plain', 'rise', 'others') if k in x))
    for l, x in V['c'].items():
        print()
        for k, v in x.items(): d = compare(v, x['no recording']); print(f'c  {l:<8}{k:<72}' + show(compare(v)) + ('' if v is x['no recording'] else f'   against no recording {show(d)} p {d["p"]:.3f}, better for {sum(y < 0 for y in d["people"].values())}'))


def numbered(V):
    """Sentences by number within the person instead of their code, so that no text leaves this machine; the same numbers on both sides, as long as both read the same recordings."""
    from r7_opponents_run import G
    codes = {}
    def new(i):
        s, v, c = i.split('_')
        if s not in codes: codes[s] = {k: n for n, k in enumerate(sorted({r['code'] for r in G.items(s)}))}
        return f'{s}_{v}_{codes[s][c]:03d}'
    walk = lambda x: {new(k) if isinstance(v, float) else k: v if isinstance(v, float) else walk(v) for k, v in x.items()}; return walk(V)


def main(a):
    if a.what == 'one': return job(json.loads(a.job))
    if a.what == 'name': return name_all(a.parts)
    from r7_opponents_run import KIND, OUT, STEP, alive
    T = f'{OUT}/{"test" if a.group == "test" else "rehearsal"}'; N = (gate() if a.group == 'test' else json.load(open(os.path.join(ROOT, NAMED))))[KIND]
    if N['step'] != STEP: sys.exit(f'named with R7_STEP={N["step"]}')
    N = {k: v for k, v in N.items() if k in a.parts}
    if a.what == 'read':
        os.makedirs(T, exist_ok=True); js = [j for j in jobs(N, a.group, T) if not os.path.exists(j['out'])]; run = []
        while js or run:
            while js and len(run) < a.jobs: run.append(subprocess.Popen([sys.executable, __file__, 'one', '--job', json.dumps(js.pop(0))], env=dict(os.environ, OMP_NUM_THREADS='1')))
            run = alive(run); time.sleep(1)
    missing = [j['out'] for j in jobs(N, a.group, T) if not os.path.exists(j['out'])]
    if missing: sys.exit(f'{len(missing)} readings are missing')
    V = all_values(N, T)
    if a.what == 'values': json.dump(numbered(V), open(a.out, 'w'))
    else: report(V)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['name', 'read', 'report', 'values', 'one']); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--group', default='test', choices=['test', 'tune']); ap.add_argument('--parts', nargs='+', default=['a', 'b', 'c', 'hmm']); ap.add_argument('--out'); ap.add_argument('--job'); main(ap.parse_args())
