"""The counts of docs/research/r7_long.md, parts 1 and 2. No text is printed.   python eval/r7_long_table.py [DIR with labels.json and key.json of r7_long_look.py]"""
import hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.append('/home/user/data/r7sig/wf')
import numpy as np
from eval.openbench import meta, normalize
from eval.r6_wildvsr import spelled
from eval.r7_long_force import places, right
from eval.r7_long_look import pieces
from eval.r7_long_measure import FILES, LONG, audio
from eval.r7_signal_worth import sounds
from wordfreq import zipf_frequency
M = {c['id']: c for c in meta('dev')}; who = {i: c['speaker'] for i, c in M.items()}; half = lambda i: int(hashlib.md5(who[i].encode()).hexdigest(), 16) % 2       # 0 = A, 1 = B
D = {n: json.load(open(f'{FILES}/{n}.json')) for n in ('vote', 'flare', 'hush')}; REF = {i: r['ref'].split() for i, r in D['vote'].items()}; rng = np.random.default_rng(0)
pct = lambda v: 100 * np.asarray(v, float)


# ---------------------------------------------------------------- 1. where they sit
def mask(n):
    out = {i: np.zeros(len(REF[i]), bool) for i in REF}
    for i, s, e, long_, _ in pieces(n):
        if long_: out[i][s:e] = True
    return out


def overlap(a, b, runs=2000):
    A, B = mask(a), mask(b); ids = sorted(A); tot = sum(A[i].sum() for i in ids); real = sum((A[i] & B[i]).sum() for i in ids) / tot; L = [(i, s, e) for i, s, e, l, _ in pieces(b) if l and e > s]; size = np.array([len(REF[i]) for i in ids], float)
    def put(same):
        h = 0; B2 = {}
        for i, s, e in L:
            n = e - s
            if not same:
                p = np.maximum(size - n + 1, 0); i = ids[rng.choice(len(ids), p=p / p.sum())]
            k = rng.integers(0, len(REF[i]) - n + 1); B2.setdefault(i, np.zeros(len(REF[i]), bool))[k:k + n] = True
        return sum((A[i] & m).sum() for i, m in B2.items()) / tot
    return real, np.mean([put(False) for _ in range(runs // 4)]), np.mean([put(True) for _ in range(runs // 4)])


P = pieces(); L = [p for p in P if p[3]]; C = [p for p in P if not p[3]]
print(f'LONG STRETCHES {len(L)}: {sum(p[4] for p in L)} errors, {sum(p[2] - p[1] for p in L)} true words, {len({p[0] for p in L})} clips, {len({who[p[0]] for p in L})} people of {len(set(who.values()))}; half B: {sum(half(p[0]) for p in L)} stretches, {sum(p[4] * half(p[0]) for p in L)} errors')
print(f'controls: {len(C)} windows of five in {len({p[0] for p in C})} clips; clips with both: {len({p[0] for p in L} & {p[0] for p in C})}')
e = {}
for p in L: e[who[p[0]]] = e.get(who[p[0]], 0) + p[4]
v = sorted(e.values(), reverse=True); print('errors in long stretches by person, largest first:', v, f'; the first five hold {100 * sum(v[:5]) / sum(v):.0f}%')
for a, b in (('flare', 'hush'), ('hush', 'flare'), ('vote', 'flare'), ('vote', 'hush')): print('  %s words in long stretches that are in one of %s too: %.0f%%; by chance %.0f%%; by chance inside the same clips %.0f%%' % (a, b, *pct(overlap(a, b))))
R = {n: {i: right(REF[i], D[n][i]['hyp'].split()) for i in REF} for n in D}; w = [(R['flare'][i][k], R['hush'][i][k]) for i, m in mask('vote').items() for k in np.flatnonzero(m)]
print(f'  true words in the vote\'s long stretches: right in FLARE alone {100 * np.mean([x for x, _ in w]):.0f}%, in Hush alone {100 * np.mean([y for _, y in w]):.0f}%, in neither {100 * np.mean([not x and not y for x, y in w]):.0f}%')


# ---------------------------------------------------------------- 2. measures
S = json.load(open(LONG + '/surprise.json')); SND = {i: json.load(open(f'{LONG}/sound_{i}.json')) for i in REF}; WH = {i: spelled(json.load(open(f'{LONG}/whisper_{i}.json'))).split() for i in REF}; FR = {i: np.load(f'{LONG}/frames_{i}.npz')['m'] for i in REF}


def odd(i):
    """names and codes: a capital inside a sentence, or capitals and digits mixed, in the written form"""
    out = np.zeros(len(REF[i]), bool); k = 0; start = True
    for t in M[i]['written'].split():
        q = spelled(t).split(); c = re.sub(r'[^A-Za-z0-9]', '', t); hit = (len(c) > 1 and not c[1:].islower() and not c[1:].isdigit() and "'" not in t) or (c[:1].isupper() and not start and not re.match(r"^I('|$|\W)", t))
        for x in q:
            if k < len(out) and REF[i][k] == x: out[k] = hit; k += 1
            elif x in REF[i][k:k + 3]: k += REF[i][k:k + 3].index(x); out[k] = hit; k += 1
        start = t[-1:] in '.?!'
    return out


def lag(i):
    m = FR[i][:, 2]; ok = np.isfinite(m); x = audio(i); n = min(len(m), len(x) // 640)
    if n < 60 or ok[:n].mean() < .9: return 0., 0.
    a = np.interp(np.arange(n), np.flatnonzero(ok[:n]), m[:n][ok[:n]]); b = np.log(np.array([np.mean(x[k * 640:k * 640 + 640] ** 2) for k in range(n)]) + 1e-7); f = lambda q: (q - q.mean()) / (q.std() + 1e-9); a, b = f(a), f(b); W = 25
    c = np.array([np.mean(a[max(0, -d):n - max(0, d)] * b[max(0, d):n - max(0, -d)]) for d in range(-W, W + 1)]); k = int(c.argmax()); far = np.abs(np.arange(len(c)) - k) > 8; return (k - W) / 25, (c[k] - c[far].mean()) / (c[far].std() + 1e-9)


def heard(i):
    """per true word: 0 both or one recognizer hear it, 1 both differ but not alike, 2 both hear the same other thing"""
    a, b = WH[i], spelled(SND[i]['heard']).split(); r = REF[i]; out = np.zeros(len(r), int); f = lambda h: {k: tuple(h[x:y]) for (s, e), (x, y) in places(r, h) for k in range(s, e)}; x, y = f(a), f(b)
    for k in set(x) & set(y): out[k] = 2 if ''.join(x[k]) == ''.join(y[k]) else 1
    return out


ODD = {i: odd(i) for i in REF}; HE = {i: heard(i) for i in REF}; LAG = {i: lag(i) for i in REF}; EYE = {}
if len(sys.argv) > 1: EYE = {tuple(k): v for k, v in zip(json.load(open(sys.argv[1] + '/key.json')), json.load(open(sys.argv[1] + '/labels.json')))}
G = dict(picture=[('mouth width px', -1), ('head turn', 1), ('sharpness', -1), ('light', -1), ('jump', 1), ('repeated pictures', 1), ('no face', 1)], movement=[('opening range', -1), ('opening speed', -1)], speed=[('words/s', 1), ('sounds/s', 1)], words=[('surprise bits', 1), ('rare words', 1), ('names, codes', 1)])


def measure(p):
    i, s, e = p[:3]; n = len(REF[i]); e2 = max(e, s + 1) if s < n else n; s = min(s, n - 1); W = SND[i]['words']; t0, t1 = W[s][0], W[e2 - 1][1]; m = FR[i][max(0, int(t0 * 25)):max(int(t0 * 25) + 3, int(np.ceil(t1 * 25)))]
    if not len(m): m = FR[i][-3:]
    o = m[:, 2][np.isfinite(m[:, 2])]; o = o if len(o) > 2 else np.zeros(3); q = [min((len(z) for z in sounds([x])), default=len(x) * .8) for x in REF[i][s:e2]]; d = max(.2, t1 - t0); av = lambda c: float(np.nanmean(m[:, c])) if np.isfinite(m[:, c]).any() else 0.
    return {'mouth width px': av(0), 'head turn': av(1), 'sharpness': av(4), 'light': av(5), 'jump': float(m[:, 6].max()), 'repeated pictures': av(7), 'no face': av(8), 'opening range': float(np.ptp(np.quantile(o, [.1, .9]))), 'opening speed': float(np.abs(np.diff(o)).mean() * 25),
            'words/s': (e2 - s) / d, 'sounds/s': sum(q) / d, 'surprise bits': float(np.mean(S[i][s:e2])), 'rare words': float(np.mean([zipf_frequency(x.lower(), 'en') < 4 - 1 for x in REF[i][s:e2]])), 'names, codes': float(ODD[i][s:e2].mean()), 'label wrong': int((HE[i][s:e2] == 2).sum()), 'label doubtful': int((HE[i][s:e2] == 1).sum()),
            'out of step': abs(LAG[i][0]) > .2 and LAG[i][1] > 5, 'eye': EYE.get((i, *p[1:4]), 0)}


ML, MC = [measure(p) for p in L], [measure(p) for p in C]; hl, hc = np.array([half(p[0]) for p in L]), np.array([half(p[0]) for p in C]); wl = np.array([who[p[0]] for p in L]); wc = np.array([who[p[0]] for p in C]); E = np.array([p[4] for p in L], float); people = sorted(set(who.values()))
def draws(n=2000): return rng.integers(0, len(people), (n, len(people)))
Q = draws(); cnt = np.stack([np.bincount(q, minlength=len(people)) for q in Q]); ix = {x: k for k, x in enumerate(people)}; cl, cc = cnt[:, [ix[x] for x in wl]], cnt[:, [ix[x] for x in wc]]
print('\nEACH MEASURE: median in long stretches | in controls | share of long-stretch words (by errors) in the worst tenth of the controls (95%, people) | same clip: difference in spreads of the controls (95%, people)')
both = sorted({p[0] for p in L} & {p[0] for p in C})
for g, fs in G.items():
    for f, sg in fs:
        a, b = np.array([m[f] for m in ML]), np.array([m[f] for m in MC]); q = np.quantile(sg * b[hc == 0], .9); fl = sg * a > q; sh = (cl * E * fl).sum(1) / (cl * E).sum(1); d = np.array([np.mean([x for x, p in zip(a, L) if p[0] == i]) - np.mean([x for x, p in zip(b, C) if p[0] == i]) for i in both]) / (b.std() + 1e-9)
        dw = cnt[:, [ix[who[i]] for i in both]]; dd = (dw * d).sum(1) / np.maximum(1, dw.sum(1)); print(f'  {g:9s}{f:18s}{np.median(a):7.2f} |{np.median(b):7.2f} | {100 * (E * fl).sum() / E.sum():3.0f}% ({100 * np.quantile(sh, .025):.0f} to {100 * np.quantile(sh, .975):.0f}), controls {100 * np.mean(sg * b > q):.0f}% | {d.mean():+.2f} ({np.quantile(dd, .025):+.2f} to {np.quantile(dd, .975):+.2f})')


def flags(Ms):
    F = {}
    for g, fs in G.items():
        B = np.array([[sg * m[f] for f, sg in fs] for m, h in zip(MC, hc) if h == 0]); X = np.array([[sg * m[f] for f, sg in fs] for m in Ms]); t = next((q for q in np.arange(.9, 1.0001, .001) if (B > np.quantile(B, q, axis=0)).any(1).mean() <= .10), 1.); F[g] = (X > np.quantile(B, t, axis=0)).any(1)
    F['picture'] |= np.array([bool(m['eye']) for m in Ms]); F['labels'] = np.array([m['label wrong'] + m['label doubtful'] >= 3 or m['out of step'] for m in Ms]); return F


FL, FC = flags(ML), flags(MC)
def show(sel, cs, t):
    e_, tot = E * sel, (E * sel).sum(); print(f'\n{t}: {int(tot)} errors in {int(sel.sum())} long stretches; {int(cs.sum())} controls'); K = list(G) + ['labels']; N = np.zeros(len(E), int); NC = np.zeros(len(MC), int)
    for g in K:
        x, y = (e_ * FL[g]).sum(), FC[g][cs].mean(); N += FL[g]; NC += FC[g]; b = (cl * e_ * FL[g]).sum(1) / np.maximum(1, (cl * e_).sum(1)); print(f'  {g:9s}{int(x):5d} errors {100 * x / tot:4.0f}% ({100 * np.nanquantile(b, .025):.0f} to {100 * np.nanquantile(b, .975):.0f}) | controls {100 * y:3.0f}% | beyond the controls {100 * (x / tot - y) / (1 - y):4.0f}%')
    for t_, f in (('one alone', lambda n: n == 1), ('two or more', lambda n: n > 1), ('none', lambda n: n == 0)): print(f'  {t_:12s}{int((e_ * f(N)).sum()):5d} errors {100 * (e_ * f(N)).sum() / tot:4.0f}% | controls {100 * f(NC)[cs].mean():3.0f}%')
    print('  overlap, errors flagged by both:'); print('           ' + ''.join(f'{g:>10s}' for g in K))
    for g in K: print(f'  {g:9s}' + ''.join(f'{int((e_ * (FL[g] & FL[h])).sum()):10d}' for h in K))


show(np.ones(len(E), bool), np.ones(len(MC), bool), 'ALL'); show(hl == 1, hc == 1, 'HALF B, cut-offs from half A')
tw = [(HE[p[0]][p[1]:p[2]], 1) for p in L]; h = np.concatenate([x for x, _ in tw]); hc_ = np.concatenate([HE[p[0]][p[1]:p[2]] for p in C]); print(f'\nLABELS, true words: both recognizers hear the same other thing: long stretches {int((h == 2).sum())} of {len(h)}, controls {int((hc_ == 2).sum())} of {len(hc_)}; both differ, not alike: {int((h == 1).sum())}, {int((hc_ == 1).sum())}; out of step (clips): {len({p[0] for p, m in zip(L, ML) if m["out of step"]})} of {len({p[0] for p in L})}, {len({p[0] for p, m in zip(C, MC) if m["out of step"]})} of {len({p[0] for p in C})}')
if EYE: print('BY EYE, something before the mouth: long', sum(bool(m['eye']) for m in ML), 'of', len(ML), '; looked-at controls', sum(bool(v) for k, v in EYE.items() if not k[3]), 'of', sum(not k[3] for k in EYE))

# ---------------------------------------------------------------- afterwards (not in the plan): is little movement a matter of a few people?
def ranks(v): return np.argsort(np.argsort(v)).astype(float)
print('\nAFTERWARDS, not planned. Medians in long stretches | controls, by half of the people; and per person')
for f in ('opening range', 'opening speed', 'sharpness', 'jump', 'surprise bits', 'words/s'):
    a, b = np.array([m[f] for m in ML]), np.array([m[f] for m in MC]); print(f'  {f:16s}' + '   '.join(f'half {"AB"[h]}: {np.median(a[hl == h]):6.2f} | {np.median(b[hc == h]):6.2f}' for h in (0, 1)))
bad = mask('vote'); share = np.array([np.concatenate([bad[i] for i in REF if who[i] == p]).mean() for p in people]); allw = {p: [measure((i, k, min(len(REF[i]), k + 5), 0)) for i in REF if who[i] == p for k in range(0, max(1, len(REF[i]) - 4), 5)] for p in people}
for f in ('opening range', 'opening speed', 'sharpness', 'mouth width px', 'head turn', 'light', 'jump', 'repeated pictures', 'words/s', 'surprise bits', 'names, codes'):
    x = np.array([np.mean([m[f] for m in allw[p]]) for p in people]); c = lambda k: np.corrcoef(ranks(x[k]), ranks(share[k]))[0, 1]; b = [c(q) for q in rng.integers(0, len(people), (2000, len(people)))]; hp = np.array([int(hashlib.md5(p.encode()).hexdigest(), 16) % 2 for p in people])
    print(f'  per person, all their words: rank correlation of {f:18s} with the share of words in long stretches {c(np.arange(len(people))):+.2f} ({np.nanquantile(b, .025):+.2f} to {np.nanquantile(b, .975):+.2f}); half A {c(hp == 0):+.2f}, half B {c(hp == 1):+.2f}')
top = sorted(people, key=lambda p: -e.get(p, 0))[:5]; keepL, keepC = ~np.isin(wl, top), ~np.isin(wc, top); show(keepL, keepC, 'WITHOUT THE FIVE PEOPLE WITH MOST ERRORS')
r2 = np.corrcoef([share[ix[who[i]]] for i in REF], [bad[i].mean() for i in REF])[0, 1] ** 2; gm = np.mean([bad[i].mean() for i in REF]); n_ = np.bincount([ix[who[i]] for i in REF]); perm = []
for _ in range(500): z = rng.permutation([bad[i].mean() for i in REF]); y = np.array([ix[who[i]] for i in REF]); mu = np.bincount(y, z) / n_; perm.append(np.var(mu[y]) / np.var(z))
print(f'share of the difference between clips that goes with the person: {100 * r2:.0f}% (clips dealt out at random to the people: {100 * np.mean(perm):.0f}%)')
Xp = np.array([[ranks(np.array([np.mean([m[f] for m in allw[p]]) for p in people]))[k] for f in ('opening speed', 'sharpness', 'repeated pictures')] for k in range(len(people))]); ys = ranks(share)
def part(k): Z = np.c_[np.ones(len(k)), (Xp[k] - Xp[k].mean(0)) / Xp[k].std(0)]; return np.linalg.lstsq(Z, (ys[k] - ys[k].mean()) / ys[k].std(), rcond=None)[0][1:]
b = np.array([part(q) for q in rng.integers(0, len(people), (2000, len(people)))]); print('together (rank regression over people): ' + '; '.join(f'{n} {v:+.2f} ({lo:+.2f} to {hi:+.2f})' for n, v, lo, hi in zip(('opening speed', 'sharpness', 'repeated pictures'), part(np.arange(len(people))), *np.quantile(b, [.025, .975], 0))))
