"""Round 7, T2: the test people, read ONCE, and the statistics (plan: docs/research/r7_opponents.md).

  python eval/r7_opponents_test.py read --jobs 4      # refuses unless docs/research/r7_opponents_named.json is on the pushed branch exactly as it is here. -> $R7_OPP/test
  (the report is written after the bests are named)
named.json: {"a": [[label, folder, config, seeds]], "b": [file of every reader without ending], "c": {best, folder, settings, both}}; the HMM is added with its own part
Statistics: values per recording, mean over a person's recordings, then over people. Interval: people drawn with replacement and, within each, sentences (both voices together), the same draw for both sides
of a comparison. Beside it every person's difference and the exact sign-flip test over people."""
import argparse, itertools, json, os, subprocess, sys
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); NAMED = 'docs/research/r7_opponents_named.json'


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


# ------------------------------------------------------------------ the one reading
def gate(fetch=True):
    """The list must be on the pushed branch, word for word."""
    git = lambda *a: subprocess.run(['git', '-C', ROOT, *a], capture_output=True, text=True)
    if fetch: git('fetch', '-q', 'origin', 'r6/subspace')
    x = git('show', f'origin/r6/subspace:{NAMED}'); f = os.path.join(ROOT, NAMED)
    if x.returncode or not os.path.exists(f) or x.stdout != open(f).read(): sys.exit(f'{NAMED} is not pushed as it is here: the test people stay unread')
    return json.loads(x.stdout)


def job(j):
    import torch, r7_opponents_rule as B, r7_opponents_person as C
    from r7_opponents_run import O, G, KIND, build, claim, judge, load, name, natural, recordings, table
    torch.set_num_threads(1); out = j['out']
    if j['part'] == 'a':
        with claim(out) as mine:
            if not mine: return
            c = j['config']; gram = O.Grammar(c['units']); m = build(c, gram); m.load_state_dict(torch.load(f'{j["folder"]}/{name(c)}.pt')); m.eval(); te = load(recordings('test', 'test'), c['dim']); recs = [r for _, r in te]
            s = table(m, [x for x, _ in te], gram, c['goal']).double(); link = O.spread(natural(recordings('train'))); norm = lambda z: z - z.flatten(1).logsumexp(1)[:, None, None]
            json.dump(dict(ids=[r['id'] for r in recs], read={'none': {'0': judge(s, recs)}, 'link': {'0': judge(norm(s + link), recs)}, 'without link': {'0': judge(norm(s - link), recs)}}), open(out, 'w'))
    if j['part'] == 'b':
        with claim(out) as mine:
            if not mine: return
            d = json.load(open(j['file'] + '.json')); c = d['config']; gram = O.Grammar(c['units']); m = build(c, gram); m.load_state_dict(torch.load(j['file'] + '.pt')); B.read(m.eval(), c, gram, d['rule'], d['turn'], d['q'], B.chosen(d['rule'], d['turn'], d['q']), 'test', out, {})
    if j['part'] == 'c': C.person(j['spk'], j['seed'], j['best'], j['folder'], j['settings'], out, j['both'])


def main(a):
    if a.what == 'one': return job(json.loads(a.job))
    from r7_opponents_run import G, OUT, name
    T = f'{OUT}/test'
    if a.what == 'read':
        N = gate(); os.makedirs(T, exist_ok=True); js = []
        for label, folder, c, seeds in N['a']: js += [dict(part='a', folder=folder, config=dict(c, seed=s), out=f'{T}/a_{label}_{s}.json') for s in seeds]
        for f in N['b']: js.append(dict(part='b', file=f, out=f'{T}/b_{os.path.basename(f)}.json'))
        js += [dict(part='c', spk=s, seed=k, best=N['c']['best'], folder=N['c']['folder'], settings=N['c']['settings'], both=N['c']['both'], out=f'{T}/c_{s}_{k}.json') for k in range(3) for s in G.people('test')]
        js = [j for j in js if not os.path.exists(j['out'])]; run = []
        while js or run:
            while js and len(run) < a.jobs: run.append(subprocess.Popen([sys.executable, __file__, 'one', '--job', json.dumps(js.pop(0))], env=dict(os.environ, OMP_NUM_THREADS='1')))
            run = [p for p in run if p.poll() is None]
            import time; time.sleep(1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['read', 'one']); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--job'); main(ap.parse_args())
