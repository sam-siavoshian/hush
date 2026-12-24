"""Tables for eval/r7_bits.py and eval/r7_bits_grid.py: counts and rates only, never a word or a sentence."""
import collections, json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
WAYS = ['mixture', 'foreign', 'still', 'blank', 'lm']; NAME = dict(main='Hush main', second='Hush second', flare='FLARE Large'); B = 2000; L2 = math.log(2)
NUMBER = re.compile(r"(ZERO|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ELEVEN|TWELVE|\w+TEEN|TWENTY|THIRTY|FORTY|FIFTY|SIXTY|SEVENTY|EIGHTY|NINETY|HUNDRED|THOUSAND|[MB]ILLION|\w*(TY|TEEN)-?(ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE)|(TW|TH|F|S|E|N)\w*T(IETH|EENTH|Y)|\d.*|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH)S?")
FEATURES = ['how common (zipf)', 'bits needed (mixture)', 'share of visible sounds', 'look-alikes (log2)', 'number of sounds']


def number(w): return bool(NUMBER.fullmatch(w)) or w in ('TO MORROW', 'MORROW')


def load(path):
    """One row per word."""
    out = []
    for l in open(path):
        r = json.loads(l)
        for i, w in enumerate(r['words']):
            if number(w): continue
            out.append(dict(speaker=r['speaker'], webcam=r['kind'] == 'webcam', clip=r['id'], at=i, w=w, h=r['first']['video'][i], blind={k: v[i] for k, v in r['first'].items()},
                            p={k: v[i] for k, v in r['p'].items()}, ph={k: v[i] for k, v in r['ph'].items()}, ctc={k: v[i] for k, v in r.get('ctc', {}).items()}))
    return out


def people(rows, seed=0):
    """(B, words) weights: how often each word's speaker was drawn; studio and webcam people are drawn apart, so neither group can be empty."""
    rng = np.random.default_rng(seed); out = np.zeros((B, len(rows)))
    for g in (False, True):
        S = sorted({r['speaker'] for r in rows if r['webcam'] == g}); at = {s: i for i, s in enumerate(S)}; idx = [j for j, r in enumerate(rows) if r['webcam'] == g]
        if S: out[:, idx] = np.stack([np.bincount(rng.integers(0, len(S), len(S)), minlength=len(S)) for _ in range(B)])[:, [at[rows[j]['speaker']] for j in idx]]
    return out


def ratio(num, den, W):
    """sum(num)/sum(den) over all words, and for each draw."""
    return num.sum() / max(den.sum(), 1e-9), (W @ num) / np.maximum(W @ den, 1e-9)


def show(v, f=100, d=1): a, b = np.nanpercentile(v[1] * f, [2.5, 97.5]); return f'{v[0] * f:.{d}f} [{a:.{d}f}, {b:.{d}f}]'


def minus(a, b): return a[0] - b[0], a[1] - b[1]


def report(files):
    from eval.r6_lattice_words import VISEME
    look = sounds(VISEME)
    for path in files:
        name = NAME.get(os.path.basename(path).split('.')[0], path); R = load(path); W = people(R); web = np.array([r['webcam'] for r in R], float); right = np.array([r['w'] == r['h'] for r in R], float)
        groups = [('all', np.ones(len(R))), ('studio', 1 - web), ('webcam', web)]
        print(f'\n=== {name}: {len({r["clip"] for r in R})} clips, {len({r["speaker"] for r in R})} people, {len(R)} words')
        print('right after the true words before: ' + ', '.join(f'{g} {show(ratio(right * m, m, W))}%' for g, m in groups))
        for way in [w for w in WAYS if w in R[0]['p']]:
            pv, pb = np.array([r['p']['video'] for r in R]), np.array([r['p'][way] for r in R]); guess = np.exp(pb); hard = np.array([r['blind'][way] == r['w'] for r in R], float)
            print(f'-- video taken away: {way}'); keep = {}
            for g, m in groups:
                share, alls = ratio(guess * right * m, right * m, W), ratio(guess * m, m, W); keep[g] = share, minus(share, alls)
                print(f'  {g:7s} guessable share of right words {show(share)}%, of all words {show(alls)}%, lift {show(keep[g][1])}; hard {show(ratio(hard * right * m, right * m, W))}% (all {show(ratio(hard * m, m, W))}%); '
                      f'bits per word: needed {show(ratio(-pb / L2 * m, m, W), 1, 2)}, seen {show(ratio((pv - pb) / L2 * m, m, W), 1, 2)}; of the bits right words need, seen {show(ratio((pv - pb) * right * m, -pb * right * m, W))}%')
            for i, what in enumerate(('share', 'lift')): print(f'  webcam - studio, {what}: {show(minus(keep["webcam"][i], keep["studio"][i]))}')
            if way == 'lm': continue
            wrong = 1 - right; iw, ih = pv - pb, np.array([r['ph']['video'] - r['ph'][way] for r in R]); lang = (iw > ih) * wrong
            v = {g: ratio(lang * m, wrong * m, W) for g, m in groups}
            print('  errors where the video spoke for the true word and language turned it over: ' + ', '.join(f'{g} {show(v[g])}%' for g, _ in groups) + f'; webcam - studio {show(minus(v["webcam"], v["studio"]))}')
        for way in [w for w in WAYS if w in R[0]['ctc']]:
            d = np.array([r['ctc']['video'] - r['ctc'][way] for r in R]) / L2; print(f'-- CTC head, {way}: bits seen per word ' + ', '.join(f'{g} {show(ratio(d * m, m, W), 1, 2)}' for g, m in groups))
        explain(R, W, right, look)


def sounds(VISEME):
    """word -> (share of visible sounds, log2 of dictionary words that look the same, sounds)."""
    import cmudict
    from wordfreq import zipf_frequency
    P = cmudict.dict(); see = lambda p: tuple(VISEME[re.sub(r'\d', '', x)] for x in p); same = collections.defaultdict(set)
    for w, ps in P.items():
        if zipf_frequency(w, 'en') >= 3:
            for p in ps: same[see(p)].add(w)
    def f(w):
        ps = P.get(w.lower())
        if not ps: return None
        v = see(ps[0]); return sum(x in 'PFTWUJ' for x in v) / len(v), math.log2(max(1, len(same[v] | {w.lower()}))), len(v)
    return f


def fit(X, y, w):
    """Logistic regression by Newton steps -> deviance, coefficients. A tiny ridge keeps rare draws stable."""
    b = np.zeros(X.shape[1])
    for _ in range(12):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); g = X.T @ (w * (y - p)) - 1e-3 * b; H = (X * (w * p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(len(b)); s = np.linalg.solve(H, g); b = b + s
        if abs(s).max() < 1e-7: break
    p = np.clip(1 / (1 + np.exp(-np.clip(X @ b, -30, 30))), 1e-12, 1 - 1e-12); return -2 * (w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum(), b


def rho(a, b):
    from scipy.stats import rankdata
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def explain(R, W, right, look, draws=300):
    from wordfreq import zipf_frequency
    F = [look(r['w']) for r in R]; ok = [i for i, f in enumerate(F) if f]; y = 1 - right[ok]
    X = np.array([[zipf_frequency(R[i]['w'].lower(), 'en'), -R[i]['p']['mixture'] / L2, *F[i]] for i in ok]); Z = (X - X.mean(0)) / X.std(0); web = np.array([R[i]['webcam'] for i in ok], float); A = np.column_stack([np.ones(len(ok)), web - web.mean(), Z])
    def lost(w):
        full, b = fit(A, y, w); null = fit(A[:, :2], y, w)[0]; return np.array([(fit(np.delete(A, 2 + k, 1), y, w)[0] - full) / null for k in range(5)] + [1 - full / null]), b[2:]
    v, b = lost(np.ones(len(ok))); D = [lost(W[d][ok]) for d in range(draws)]; V, C = np.array([d[0] for d in D]), np.array([d[1] for d in D])
    pick = np.array([np.random.default_rng(d).choice(len(ok), len(ok), p=W[d][ok] / W[d][ok].sum()) for d in range(draws)])
    print(f'-- what explains errors ({len(ok)} words with a pronunciation; together {show((v[5], V[:, 5]))}% of the deviance)')
    for k, n in enumerate(FEATURES):
        print(f'  {n:26s} effect on the odds of an error per s.d. {show((b[k], C[:, k]), 1, 2)}; lost without it {show((v[k], V[:, k]), 100, 2)}%; rank correlation alone {show((rho(X[:, k], y), np.array([rho(X[p, k], y[p]) for p in pick])), 1, 2)}')


# ---------------------------------------------------------------- part B
def entropy(S, tries=200):
    """S: {person: [codes]} -> strict and likely entropy of a sentence in bits, and what they rest on. Lists given to two people count once."""
    import itertools
    U = sorted({u for v in S.values() for u in v}); H = lambda c: -sum(v / sum(c.values()) * math.log2(v / sum(c.values())) for v in c.values())
    A = np.array([list(u) for u in U]); joint = lambda A, I: H(collections.Counter(map(tuple, A[:, I]))); slots = [joint(A, [i]) for i in range(6)]
    mi = {(i, j): slots[i] + slots[j] - joint(A, [i, j]) for i, j in itertools.combinations(range(6), 2)}; rng = np.random.default_rng(0)
    # three-way dependence beyond the pairs: is any triple less even than chance once pairs are accounted for?
    three = {}
    for I in itertools.combinations((0, 1, 2, 5), 3):
        f = lambda A: sum(slots[i] for i in I) - joint(A, list(I)); c = [f(np.column_stack([rng.permutation(A[:, k]) for k in range(6)])) for _ in range(tries)]; three[I] = f(A), float(np.percentile(c, 95))
    likely = sum(slots) - sum(mi[k] for k in ((0, 3), (3, 4), (4, 5)))
    return dict(strict=sum(slots) - sum(mi.values()), likely=likely, slots=slots, dep=mi, three=three, texts=len(U))


def prepare(rows, SLOTS):
    """Arrays per slot: with (n, words), without, true index."""
    out = []
    for i, s in enumerate(SLOTS): out.append((np.array([r['video'][i] for r in rows]), np.array([r['mixture'][i] for r in rows]), np.array([list(s).index(r['code'][i]) for r in rows])))
    return out


def surprise(D, theta, offs=None):
    """(n, 6) bits."""
    a, b = theta; out = []
    for i, (v, m, t) in enumerate(D):
        s = a * v - b * m + (offs[i] if offs else 0); s = s - s.max(1, keepdims=True); out.append(-(s[np.arange(len(t)), t] - np.log(np.exp(s).sum(1))) / L2)
    return np.stack(out, 1)


def learn(D, offsets):
    """a, b (and one offset per word, pulled to zero) that make the sum of surprises small."""
    from scipy.optimize import minimize
    n = [d[0].shape[1] for d in D]; cut = np.cumsum([2] + n)
    def loss(x):
        g = np.zeros_like(x); L = 0
        for i, (v, m, t) in enumerate(D):
            o = x[cut[i]:cut[i + 1]] if offsets else 0; s = x[0] * v - x[1] * m + o; s = s - s.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True); k = np.arange(len(t)); L -= np.log(p[k, t]).sum(); e = p.copy(); e[k, t] -= 1
            g[0] += (e * v).sum(); g[1] -= (e * m).sum()
            if offsets: g[cut[i]:cut[i + 1]] += e.sum(0) + o; L += 0.5 * (o ** 2).sum()
        return L, g
    x = minimize(loss, np.concatenate([[0.5, 0.2], np.zeros(sum(n) if offsets else 0)]), jac=True, method='L-BFGS-B', options=dict(maxiter=500)).x
    return (x[0], x[1]), ([x[cut[i]:cut[i + 1]] for i in range(len(n))] if offsets else None)


def grid(files, folds=9):
    from eval.r7_bits_grid import NAMES, SLOTS, sentences
    E = entropy({p: list(v) for p, v in sentences().items()}); print('entropy of a sentence, bits, from %d texts: strict %.2f, likely %.2f; slots alone' % (E['texts'], E['strict'], E['likely']), np.round(E['slots'], 3), 'dependences', {f'{NAMES[i]}-{NAMES[j]}': round(v, 3) for (i, j), v in E['dep'].items()}, 'triples (found, 95% by chance)', {k: tuple(round(x, 3) for x in v) for k, v in E['three'].items()})
    H = np.array(E['slots']) - np.array([0, 0, 0, E['dep'][0, 3], E['dep'][3, 4], E['dep'][4, 5]]); keep = {}
    for path in files:
        name = NAME.get(os.path.basename(path).split('.')[0], path); rows = sorted((json.loads(l) for l in open(path)), key=lambda r: r['id']); P = sorted({r['speaker'] for r in rows}); who = np.array([P.index(r['speaker']) for r in rows])
        fold = np.random.default_rng(0).permutation(len(P)) % folds; D = prepare(rows, SLOTS); cost = {'raw': surprise(D, (1, 0))}; best = {'raw': np.stack([np.argmax(v, 1) == t for v, m, t in D], 1)}
        for kind in ('main', 'offsets'):
            c, ok = np.zeros((len(rows), 6)), np.zeros((len(rows), 6), bool); th = []
            for f in range(folds):
                tr, te = fold[who] != f, fold[who] == f; cutd = lambda m: [(v[m], w[m], t[m]) for v, w, t in D]; theta, o = learn(cutd(tr), kind == 'offsets'); th.append(theta); c[te] = surprise(cutd(te), theta, o)
                for i, (v, w, t) in enumerate(cutd(te)): ok[te, i] = np.argmax(theta[0] * v - theta[1] * w + (o[i] if o else 0), 1) == t
            cost[kind], best[kind] = c, ok; print(f'  {name}, {kind}: a {np.mean([t[0] for t in th]):.2f}, b {np.mean([t[1] for t in th]):.2f} (mean of {folds} folds)')
        rng = np.random.default_rng(0); draw = np.stack([np.bincount(rng.integers(0, len(P), len(P)), minlength=len(P)) for _ in range(B)]).astype(float)[:, who]; one = np.ones(len(rows)); print(f'=== {name}: {len(rows)} sentences, {len(P)} people')
        for kind in ('raw', 'main', 'offsets'):
            t = cost[kind].sum(1); s = lambda x: ratio(x, one, draw); keep[name, kind] = (-t, best[kind].mean(1), rows)
            print(f'  {kind:8s} bits read per sentence: strict {show(s(E["strict"] - t), 1, 2)}, likely {show(s(E["likely"] - t), 1, 2)}; words right in their slot {show(s(best[kind].mean(1)))}%')
            print('           per slot: ' + '; '.join(f'{n} {show(s(h - cost[kind][:, i]), 1, 2)} of {h:.2f}, right {100 * best[kind][:, i].mean():.0f}%' for i, (n, h) in enumerate(zip(NAMES, H))))
        t = cost['main'].sum(1); per = np.array([E['strict'] - t[who == i].mean() for i in range(len(P))]); wr = np.array([best['main'][who == i].mean() for i in range(len(P))])
        print('  per person, main, strict: lowest %.1f, quarter %.1f, median %.1f, three quarters %.1f, highest %.1f bits' % tuple(np.percentile(per, [0, 25, 50, 75, 100])), f'; rank correlation of bits and words right over people {rho(per, wr):.2f}')
    names = [n for n in dict.fromkeys(k[0] for k in keep)]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for kind in ('raw', 'main', 'offsets'):
                (x, u, R), (y, v, S) = keep[a, kind], keep[b, kind]; assert [r['id'] for r in R] == [r['id'] for r in S]
                P = sorted({r['speaker'] for r in R}); who = np.array([P.index(r['speaker']) for r in R]); rng = np.random.default_rng(1); draw = np.stack([np.bincount(rng.integers(0, len(P), len(P)), minlength=len(P)) for _ in range(B)]).astype(float)[:, who]
                print(f'{a} - {b}, {kind}: bits {show(ratio(x - y, np.ones(len(x)), draw), 1, 2)}, words right {show(ratio(u - v, np.ones(len(x)), draw))}')
