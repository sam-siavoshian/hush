"""Round 7, T2: the generative reader's side of the one reading of the test people (plan and outcomes: docs/research/r7_generative.md).
  python eval/r7_generative_test.py plan   [--group test]            # the commands that read, one a line; they refuse the test people before gen/FROZEN exists
  python eval/r7_generative_test.py name                             # the freeze: what is read, with check sums -> docs/research/r7_generative_named.json
  python eval/r7_generative_test.py values --out FILE [--group tune] # recording by recording, sentences numbered instead of spelled, as eval/r7_opponents_test.py writes them
  python eval/r7_generative_test.py compare --mine FILE --theirs FILE --rival NAME [--share 0.9]   # test b: D, R and the outcome fixed before any opponent's number was seen; without --rival: test c
Values: 1 = wrong. b: the preposition of the clips that break the rule, mean over the rules the clip breaks and the seeds; c: mean over the six words, mean over seeds."""
import os, sys, json, hashlib, argparse
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np

NAMED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs/research/r7_generative_named.json')
ARMS = dict(net=dict(far='window=0 mix=4 far=0', short='window=0 mix=4'), pixels=dict(pxfar='window=0 mix=4 far=0 kind=pxmotion'))
RUNS = dict(net='w0mix4', pixels='pxmotion'); WAY = 'zb_st30_lr0.1_p10.0'
PLAN = ['0:0', '1:0', '2:0', '5:0', '10:0', '0:5', '0:10', '0:25', '0:50', '2:50']


def commands(group):
    py = '.venv/bin/python eval/'
    return [f'{py}r7_generative_rule.py --arm {a} --set {s} --shares 0.9,none --seed {k} --group {group}' for x in ARMS.values() for a, s in x.items() for k in range(3)] + \
           [f'{py}r7_generative_adapt.py --how zb --run {r}_s{k} --plan {",".join(PLAN)} --group {group}' for r in RUNS.values() for k in range(3)]


def named(folder):
    """What is read on the test people, with the check sums of the trained files; names only, no results."""
    sha = lambda n: hashlib.sha256(open(f'{folder}/{n}.pt', 'rb').read()).hexdigest(); out = {}
    for kind in ARMS:
        runs = [f'{RUNS[kind]}_s{k}' for k in range(3)]; rules = [f'b_{a}_t{t}_q{q}_s{k}' for a in ARMS[kind] for q in (0.9, 'none') for t in range(4) for k in range(3)]
        out[kind] = dict(a=dict(reader=RUNS[kind], read='test c without any recording, person vector 0'), b={a: dict(settings=s, share=0.9, control='none', prior='uniform; letter link beside it') for a, s in ARMS[kind].items()},
                         c=dict(reader=RUNS[kind], way=WAY, known_and_silent=PLAN, main=['5:0', '0:50']), files={n: sha(n) for n in runs + rules})
    out['net']['b_main'], out['net']['b_best_of_all'], out['pixels']['b_main'] = 'far', 'far', 'pxfar'; return out


def average(runs):
    acc = {}
    for r in runs:
        for i, v in r.items(): acc.setdefault(i, []).append(v)
    return {i: float(np.mean(v)) for i, v in acc.items()}


def rule(folder, arm, group, share, ids, slots=(2,), read='uniform'):
    """(errors after planting, that minus the control). ids(person, turn): the recordings that break the rule, in the order they were read."""
    def get(t, q, s, name):
        d = json.load(open(f'{folder}/b_{arm}_t{t}_q{q}_s{s}_{group}.json'))['people']; out = {}
        for p, v in d.items():
            k = ids(p, t); assert len(k) == len(v[name]), (arm, t, q, s, p)
            out.update({i: float(np.mean([r[w] for w in slots])) for i, r in zip(k, v[name])})
        return out
    x = [(get(t, share, s, read), get(t, 'none', s, 'uniform')) for t in range(4) for s in range(3)]
    return average([p for p, _ in x]), average([{i: p[i] - c[i] for i in p} for p, c in x])


def person(folder, run, people, cell):
    K, N = cell.split(':'); x = [json.load(open(f'{folder}/c_{run}_s{s}_{WAY}_{p}_{K}_{N}.json'))['rows'] for s in range(3) for p in people]
    return average([{i: float(np.mean(e)) for i, e in rows} for rows in x])


def by_person(v):
    g = {}
    for i, x in v.items(): g.setdefault(i.split('_')[0], []).append(x)
    return {s: float(np.mean(x)) for s, x in sorted(g.items())}


def interval(d, n=20000, seed=0):
    d = np.asarray(d, float); m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1); return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a, b):
    """a minus b on the recordings both have, 95% bootstrap over people."""
    d = by_person({i: a[i] - b[i] for i in a if i in b}); return interval(list(d.values()))


def outcome(D, R, plain):
    """D = (mean, low, high) of the rise of far minus the opponent's rise; R = the opponent's rise; plain = far's error after planting minus the opponent's (means)."""
    m, lo, hi = D
    if R <= 0: return 'not shown'                                  # an opponent that does not rise gives nothing to win
    if hi < 0: return 'yes' if plain <= 0 else 'not shown'
    return 'not there' if lo > -R / 2 else 'not shown'


def outcome_c(G, plain):
    """G = (mean, low, high) of my change from no recording minus the opponent's (below zero: I gain more); plain = my error minus theirs with the same recordings."""
    if G[2] < 0 and plain <= 0: return 'yes'
    return 'no, they gain more' if G[1] > 0 else 'not shown'


def compare_c(mine, theirs):
    """[(opponent, cell, G, plain, outcome)] for the two main cells and every opponent; 'yes' for a cell needs 'yes' against all of them."""
    out = []
    for l, y in theirs.items():
        for cell, name in (('5:0', 'NAMED text 5: '), ('0:50', 'NAMED silent 50: ')):
            v = [x for k, x in y.items() if k.startswith(name)]; assert len(v) == 1, (l, name); m, zero = mine[cell], mine['0:0']; assert set(m) == set(v[0]), 'not the same recordings'
            g = paired({i: m[i] - zero[i] for i in m}, {i: v[0][i] - y['no recording'][i] for i in m}); p = paired(m, v[0]); out.append((l, cell, g, p, outcome_c(g, p[0])))
    return out


def immune(rise):
    return 'refuted' if rise[1] > 0 else 'not decided'


def numbers(G):
    """'s12_p_code' -> 's12_p_007': place among the person's sentences, so that no text leaves this machine."""
    at = {}
    def new(i):
        s, v, c = i.split('_')
        if s not in at: at[s] = {k: n for n, k in enumerate(sorted({r['code'] for r in G.items(s)}))}
        return f'{s}_{v}_{at[s][c]:03d}'
    return new


def values(group):
    import r7_grid as G, r7_shortcut as S
    F = f'{G.OUT}/gen'; new = numbers(G); ids = lambda p, t: [r['id'] for r in G.items(p) if not S.holds4(r['code'], t)]; out = {}
    for kind in ARMS:
        o = out[kind] = dict(b={}, c={})
        for arm in ARMS[kind]:
            p, d = rule(F, arm, group, 0.9, ids); q, _ = rule(F, arm, group, 0.9, ids, (0, 1, 3, 4, 5)); l, e = rule(F, arm, group, 0.9, ids, read='letter')
            o['b'][f'{arm}, 0.9'] = {k: {new(i): x for i, x in v.items()} for k, v in dict(plain=p, rise=d, others=q, **{'plain, letter link': l}).items()}
        for cell in PLAN: o['c'][cell] = {new(i): x for i, x in person(F, RUNS[kind], G.people(group), cell).items()}
    return out


def show(x): return f'{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]'


def report(V):
    for kind, o in V.items():
        for a, v in o['b'].items(): r = interval(list(by_person(v['rise']).values())); print(kind, 'b', a, 'after planting', show(interval(list(by_person(v['plain']).values()))), '| rise', show(r), '| other five', show(interval(list(by_person(v['others']).values()))), '| immune by construction:', immune(r))
        for c, v in o['c'].items(): print(kind, 'c', c, show(interval(list(by_person(v).values()))), '| against no recording', show(paired(v, o['c']['0:0'])))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['plan', 'name', 'values', 'compare']); ap.add_argument('--group', default='tune'); ap.add_argument('--out'); ap.add_argument('--mine'); ap.add_argument('--theirs'); ap.add_argument('--rival'); ap.add_argument('--kind', default='net'); a = ap.parse_args()
    if a.what == 'plan': print('\n'.join(commands(a.group)))
    if a.what == 'name':
        import r7_grid as G
        json.dump(named(f'{G.OUT}/gen'), open(NAMED, 'w'), indent=1, sort_keys=True); print('written', NAMED)
    if a.what == 'values': V = values(a.group); report(V); a.out and json.dump(V, open(a.out, 'w'))
    if a.what == 'compare' and not a.rival:
        for l, cell, g, q, o in compare_c(json.load(open(a.mine))[a.kind]['c'], json.load(open(a.theirs))['c']): print(a.kind, '| c', cell, 'against', l, '| my change minus theirs', show(g), '| error, mine minus theirs', show(q), '|', o)
    elif a.what == 'compare':
        x = json.load(open(a.mine))[a.kind]['b'][{'net': 'far, 0.9', 'pixels': 'pxfar, 0.9'}[a.kind]]; y = json.load(open(a.theirs))['b'][a.rival]; missing = set(x['rise']) ^ set(y['rise'])
        if missing: sys.exit(f'{len(missing)} recordings are only on one side')
        D, R = paired(x['rise'], y['rise']), interval(list(by_person(y['rise']).values())); P = paired(x['plain'], y['plain'])
        print(a.kind, '| my rise', show(interval(list(by_person(x['rise']).values()))), '| theirs', show(R), '| D', show(D), '| plain error, mine minus theirs', show(P), '| OUTCOME:', outcome(D, R[0], P[0]), '| largest advantage still allowed', f'{-100 * D[1]:.1f}')
