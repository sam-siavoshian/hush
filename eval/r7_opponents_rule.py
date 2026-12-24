"""Round 7, T2b: the opponents against planted rules (eval/r7_shortcut.py, plan: docs/research/r7_opponents.md).

  python eval/r7_opponents_rule.py run --jobs 4        # main rule (command decides preposition): trainings, then readings of the TUNING people. Resumable, $R7_OPP/b
  python eval/r7_opponents_rule.py letters --jobs 4    # second rule (colour tells which of two letters), after `run`
  python eval/r7_opponents_rule.py seeds --jobs 4      # after `run`: names the best with the whole view, the best with the short view, and trains both and their controls with seeds 1 and 2
  python eval/r7_opponents_rule.py report
The test people are not touched by this file yet: their reading is added once the best are named in a push.
"""
import math
from r7_opponents_run import *
import r7_shortcut as R
SHARES = ('none', 0.5, 0.9, 1.0); TURNS = range(4); PAIRINGS = ('alike', 'unlike'); LEVELS = (0, 0.9, 1.0); SEEDS = range(3)
SIGHTS = {5: dict(layers=5, k=3), 7: dict(layers=7, k=3), 10: dict(layers=5, k=5)}       # frames to each side, 0.04 s each; the front end's own 2 come on top
LEAST = math.exp(-30)                                                                     # stands for never


def letters(pairing, s, rec):
    """log planted p(letter | colour is one of blue, green / red, white), (2, 25), as designed for these training recordings."""
    q = R.prior(sorted({(r['person'], r['code']) for r in rec}), pairing, s); return torch.tensor([[h[l] for l in G.SLOTS[3]] for h in q], dtype=torch.double).clamp(min=LEAST).log()


def prepositions(turn, q): p = R.prior4(turn, q); return torch.tensor([[p[a][b] for b in G.SLOTS[2]] for a in G.SLOTS[0]], dtype=torch.double).clamp(min=LEAST).log()


def rule_table(rule, turn, q, rec):
    """log planted prior of all sentences, (64, 1000). rule: 'main' or a pairing of letters. In the letter rule the pairs' letters are also rarer than the others; that is part of it."""
    return O.spread({2: prepositions(turn, q)} if rule == 'main' else {3: letters(rule, q, rec).repeat(4, 1)})


def inside(rule, turn, q, rec):
    """The prior inside the training goal of "trained with the prior": the corpus's own link (first word, letter) and the planted rule."""
    link = natural(rec)
    if rule == 'main': return {**link, 2: prepositions(turn, q)}
    p = letters(rule, q, rec); return {3: link[3].repeat_interleave(2, 0) + (p - p.exp().mean(0).log()).repeat(4, 1)}


def chosen(rule, turn, q):
    """Training recordings (both voices) of the planted selection."""
    rec = recordings('train'); S = {(r['person'], r['code']) for r in rec}; T = set(R.train_sentences4(S, turn, q) if rule == 'main' else R.train_sentences(S, rule, q)); return [r for r in rec if (r['person'], r['code']) in T]


def even(rule, rec):
    """Weights under which the planted relation vanishes: main rule, all (command, preposition) pairs alike; letters, each letter as often after either kind of colour, letter frequencies kept."""
    n = {}; key = (lambda r: r['code'][0] + r['code'][2]) if rule == 'main' else (lambda r: ('b' if r['code'][1] in 'bg' else 'r') + r['code'][3])
    for r in rec: n[key(r)] = n.get(key(r), 0) + 1
    if rule == 'main': return {r['id']: len(rec) / len(n) / n[key(r)] for r in rec}
    both = lambda k: n.get('b' + k[1], 0) + n.get('r' + k[1], 0); return {r['id']: both(key(r)) / 2 / n[key(r)] for r in rec}


def arms(best, sight):
    """[(view, method, config)]; "divided out" is a way of reading the plain one."""
    short = dict(best, kind='conv', **SIGHTS[sight]); return [(v, m, dict(c, goal='all' if m == 'prior' else c['goal'])) for v, c in (('whole', best), ('short', short)) for m in ('plain', 'prior', 'balanced')]


def file(folder, view, method, turn, q, sight, rule='main'): return f'{folder}/{view}{sight if view == "short" else ""}_{method}_' + (f't{turn}_q{q}' if rule == 'main' else f'{rule}_s{q}_seed{turn}')


def train(j):
    torch.set_num_threads(1); f, c, method, turn, q, rule = j['f'], j['c'], j['method'], j['turn'], j['q'], j['rule']
    with claim(f + '.json') as mine:
        if not mine: return
        gram = O.Grammar(c['units']); rec = chosen(rule, turn, q); data = load(rec, c['dim'])
        t = time.time(); m = fit(dict(c, epochs=j['epochs']), data, gram, weight=even(rule, rec) if method == 'balanced' else None, prior=inside(rule, turn, q, rec) if method == 'prior' else natural(rec))
        torch.save(m.state_dict(), f + '.pt'); read(m, c, gram, rule, turn, q, rec, 'tune', f + '.json', dict(train_s=round(time.time() - t), clips_used=len(rec)))


def read(m, c, gram, rule, turn, q, rec, group, out, extra):
    """All sentences of the tuning or test people, read with: the uniform prior; the planted prior added; divided out with several weights; the corpus's own link added or divided out.
    broken: 1 the sentence breaks the rule, 0 it holds, -1 the rule says nothing. pair: is the right letter likelier than the other one of its pair (letters only)."""
    te = load(recordings(group), c['dim']); recs = [r for _, r in te]; p, link = rule_table(rule, turn, q, rec), O.spread(natural(rec)); add = {f'{w:+.2f}': w * p for w in ((0,) if q == 'none' else (0, 1, -.25, -.5, -1, -1.5, -2))}; add.update({'link': link, 'without link': -link})
    h = [R.holds4(r['code'], turn) if rule == 'main' else R.holds(r['code'], rule) for r in recs]; J, pair = {k: [] for k in add}, {k: [] for k in add}
    for i in range(0, len(te), 32):                                                       # in portions: one table of 64,000 sentences is half a megabyte
        s = table(m, [x for x, _ in te[i:i + 32]], gram, c['goal']).double()
        for k, t in add.items():
            z = s + t; z = z - z.flatten(1).logsumexp(1)[:, None, None]; J[k] += judge(z, recs[i:i + 32])
            if rule != 'main': pair[k] += [inside_pair(z[n], recs[i + n]['code'][3], rule) if h[i + n] is not None else -1 for n in range(len(z))]
    d = dict(extra, config=c, params=sum(x.numel() for x in m.parameters()), rule=rule, turn=turn, q=q, ids=[r['id'] for r in recs], broken=[-1 if x is None else int(not x) for x in h], read=J)
    if rule != 'main': d['pair'] = pair
    json.dump(d, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)


def inside_pair(z, letter, rule):
    q = O.split(z).logsumexp((0, 1, 2, 4, 5)); other = next(a for p in R.PAIRS[rule] if letter in p for a in p if a != letter); return int(q[list(G.SLOTS[3]).index(letter)] > q[list(G.SLOTS[3]).index(other)])


def jobs(folder, best, sight, only=None):
    out = []
    for v, m, c in arms(best, sight):
        for q in SHARES:
            if m != 'plain' and q == 'none' or m == 'balanced' and q == 1.0 or only and (v, m, q) not in only: continue
            out += [dict(f=file(folder, v, m, t, q, sight), c=c, method=m, rule='main', turn=t, q=q, epochs=EPOCHS) for t in TURNS]
    return out


def letter_jobs(folder, best, sight):
    """Seed by seed, so that whatever is finished is a whole comparison."""
    return [dict(f=file(folder, v, m, k, s, sight, p), c=dict(c, seed=k), method=m, rule=p, turn=k, q=s, epochs=c['epochs']) for k in SEEDS for s in (0.9, 0, 1.0) for p in PAIRINGS for v, m, c in arms(best, sight) if m == 'plain' or s == 0.9 or m == 'prior' and s == 1.0]


EPOCHS = 60          # about 25 steps a pass here instead of 105


def pool(js, n):
    js = [j for j in js if not os.path.exists(j['f'] + '.json')]; run = []
    while js or run:
        while js and len(run) < n: run.append(subprocess.Popen([sys.executable, __file__, 'one', '--job', json.dumps(js.pop(0))], env=dict(os.environ, OMP_NUM_THREADS='1')))
        run = alive(run); time.sleep(1)


def slot(f, w='+0.00', k=2, broken=1):
    """{person: [wrong, clips]} of one word slot (2 = preposition) on sentences that break the rule; broken=None: on all of them."""
    d = json.load(open(f)); out = {}
    for i, b, v in zip(d['ids'], d['broken'], d['read'][w]):
        if broken is None or b == broken: x = out.setdefault(i.split('_')[0], [0, 0]); x[0] += v[1 + k]; x[1] += 1
    return out


def rate(fs, w='+0.00', k=2, broken=1): return np.mean([100 * np.mean([a / n for a, n in slot(f, w, k, broken).values()]) for f in fs])


def ways(folder, sight):
    """Everything a rule can be answered with: (name, view, method, reading weight). The weight of "divided out, tuned" is chosen in `summary`."""
    return [(f'{v}, {n}', v, m, w) for v in ('whole', 'short') for n, m, w in (('plain', 'plain', '+0.00'), ('divided out', 'plain', '-1.00'), ('trained with the prior', 'prior', '+0.00'), ('balanced', 'balanced', '+0.00'))]


def summary(folder, sight):
    """name -> {q: (errors after planting, planted minus control, errors on ALL sentences)} on the preposition, mean over people and turns; the first two where the rule is broken.
    Everything is chosen by the third, as the plan says: on broken sentences alone a reader gains by simply never answering what the rule says."""
    out = {}
    for n, v, m, w in ways(folder, sight):
        for q in SHARES[1:]:
            fs = [file(folder, v, m, t, q, sight) + '.json' for t in TURNS]; cs = [file(folder, v, 'plain', t, 'none', sight) + '.json' for t in TURNS]
            if not all(map(os.path.exists, fs + cs)): continue
            a, c = rate(fs, w), rate(cs); out.setdefault(n, {})[q] = (a, a - c, rate(fs, w, broken=None))
            if m == 'plain' and w == '+0.00':
                x = min(('+0.00', '-0.25', '-0.50', '-1.00', '-1.50', '-2.00'), key=lambda x: rate(fs, x, broken=None)); out.setdefault(f'{v}, divided out, tuned', {})[q] = (rate(fs, x), rate(fs, x) - c, rate(fs, x, broken=None), x)
    return out


def named(folder, sight, q=0.9):
    """{view: (name, method)}: the least plain error after planting on all sentences of the tuning people, seed 0. The better of the two is "best of all"."""
    d = {n: v[q][2] for n, v in summary(folder, sight).items() if q in v}; out = {}
    for v in ('whole', 'short'): n = min((n for n in d if n.startswith(v)), key=d.get); out[v] = (n, next((m for m, w in (('prior', 'trained'), ('balanced', 'balanced')) if w in n), 'plain'))
    return out


def seed_jobs(folder, best, sight, q=0.9):
    take = named(folder, sight, q); js = [j for v, (_, m) in take.items() for j in jobs(folder, best, sight, {(v, 'plain', 'none'), (v, m, q)})]
    return [dict(j, f=f'{j["f"]}_seed{k}', c=dict(j['c'], seed=k)) for k in (1, 2) for j in js]


def letter_summary(folder, sight):
    """name, pairing -> {strength: (letters wrong where broken, where the rule holds, wrong inside the pair where broken), mean over people and seeds}."""
    out = {}
    for n, v, m, w in ways(folder, sight):
        for p in PAIRINGS:
            for s in LEVELS:
                fs = [f for f in (file(folder, v, m, k, s, sight, p) + '.json' for k in SEEDS) if os.path.exists(f)]
                if fs: out.setdefault((n, p), {})[s] = (rate(fs, w, 3, 1), rate(fs, w, 3, 0), np.mean([inside_wrong(f, w) for f in fs]))
    return out


def inside_wrong(f, w):
    d, out = json.load(open(f)), {}
    for i, b, v in zip(d['ids'], d['broken'], d['pair'][w]):
        if b == 1: out.setdefault(i.split('_')[0], []).append(1 - v)
    return 100 * np.mean([np.mean(x) for x in out.values()])


def main(a):
    os.makedirs(a.folder, exist_ok=True); best = json.load(open(f'{OUT}/a/best.txt')); f = f'{a.folder}/sight.txt'
    if a.sight: json.dump(a.sight, open(f, 'w')); pool(jobs(a.folder, best, a.sight), a.jobs)          # a repeat with the view chosen before
    elif a.what == 'run':
        for s in SIGHTS: pool(jobs(a.folder, best, s, [('short', 'plain', 0.9), ('short', 'plain', 'none')]), a.jobs)
        err = {s: rate([file(a.folder, 'short', 'plain', t, 0.9, s) + '.json' for t in TURNS], broken=None) for s in SIGHTS}; sight = min(err, key=err.get); print('preposition errors by sight:', err, '-> chosen', sight, flush=True)
        json.dump(sight, open(f, 'w')); pool(jobs(a.folder, best, sight), a.jobs)
    sight = json.load(open(f))
    if a.what == 'seeds': print('named (tuning people, plain error at 90%):', named(a.folder, sight), flush=True); pool(seed_jobs(a.folder, best, sight), a.jobs)
    if a.what == 'letters': pool(letter_jobs(a.folder, best, sight), a.jobs)
    print('Tuning people, preposition, sentences that break the rule: errors % after planting (planted minus control) all sentences')
    for n, d in summary(a.folder, sight).items(): print(f'{n:<36}' + ' | '.join(f'{q}: {v[0]:5.1f} ({v[1]:+5.1f}) {v[2]:5.1f}' + (f' w {v[3]}' if len(v) > 3 else '') for q, v in d.items()))

    print('\nLetters: wrong % where the rule is broken / where it holds / inside the pair where broken')
    for (n, p), d in letter_summary(a.folder, sight).items(): print(f'{n:<32}{p:<8}' + ' | '.join(f'{s}: {v[0]:5.1f} / {v[1]:5.1f} / {v[2]:5.1f}' for s, v in d.items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['run', 'seeds', 'letters', 'report', 'one']); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--job'); ap.add_argument('--sight', type=int); ap.add_argument('--folder', default=f'{OUT}/b'); a = ap.parse_args()
    train(json.loads(a.job)) if a.what == 'one' else main(a)
