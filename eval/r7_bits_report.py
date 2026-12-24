"""Tables for eval/r7_bits.py and eval/r7_bits_grid.py: counts and rates only, never a word or a sentence."""
import collections, json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
NAME = dict(main='Hush main', second='Hush second', flare='FLARE Large'); B = 2000; L2 = math.log(2)
NUMBER = re.compile(r"(ZERO|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ELEVEN|TWELVE|\w+TEEN|TWENTY|THIRTY|FORTY|FIFTY|SIXTY|SEVENTY|EIGHTY|NINETY|HUNDRED|THOUSAND|[MB]ILLION|\w*(TY|TEEN)-?(ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE)|(TW|TH|F|S|E|N)\w*T(IETH|EENTH|Y)|\d.*|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH)S?")
FEATURES = ['how common (zipf)', 'bits needed (mixture)', 'share of visible sounds', 'look-alikes (log2)', 'number of sounds']


def number(w): return bool(NUMBER.fullmatch(w)) or w in ('TO MORROW', 'MORROW')


def add(x, axis): return np.logaddexp.reduce(x, axis)


class System:
    """Everything one system said about the dev words; rows are words in the order of the benchmark's list."""
    def __init__(self, folder, lists):
        from eval.openbench import meta
        self.name = NAME.get(os.path.basename(folder.rstrip('/')), os.path.basename(folder.rstrip('/'))); A = collections.defaultdict(list); self.clips = 0
        for c in meta('dev'):
            f = f'{folder}/{c["id"]}.npz'
            if not os.path.exists(f): continue
            z = np.load(f); P = lists[c['id']]; words = c['text'].split(); n = len(words); assert z['own'].shape[1] == n == len(P['places']); self.clips += 1
            t = z['mix'][:, :, 100].astype(float); A['own'].append(z['own'].astype(float)); A['mix'].append(z['mix'].astype(float)); A['weight'].append(np.concatenate([np.zeros((16, 1)), t.cumsum(1)[:, :-1]], 1))
            A['w'] += words; A['h'] += list(z['first']); A['speaker'] += [c['speaker']] * n; A['clip'] += [c['id']] * n; A['webcam'] += [c['kind'] == 'webcam'] * n
            for m in ('zipf', 'small', 'big'): A[m].append(np.array([p[m] for p in P['places']]))
            A['t'] += [p['words'].index(w.lower()) if w.lower() in p['words'] else 100 for w, p in zip(words, P['places'])]
            if 'applm' in z: A['applm'].append(z['applm'])
            if 'ctc' in z: A['ctc'].append(z['ctc'])
        keep = np.array([not number(w) for w in A['w']])
        for k, ax in (('own', 1), ('mix', 1), ('weight', 1), ('zipf', 0), ('small', 0), ('big', 0), ('applm', 0), ('ctc', 1)): setattr(self, k, np.compress(keep, np.concatenate(A[k], ax), ax) if A[k] else None)
        for k in ('w', 'h', 'speaker', 'clip', 'webcam', 't'): setattr(self, k, np.array(A[k])[keep])
        self.right = (self.w == self.h).astype(float); self.outside = {m: with_rest(getattr(self, m)) for m in ('zipf', 'small', 'big')}

    def without(self, clips=slice(None), mix=None, weight=None):
        """The system's own belief when it does not know which video it has."""
        m, w = (self.mix if mix is None else mix)[clips], (self.weight if weight is None else weight)[clips]; return add(m + (w - add(w, 0))[..., None], 0)


def with_rest(lp):
    """log p of the 100 listed words -> the same with 'anything else' as entry 101, summing to one."""
    lp = np.asarray(lp, float)[..., :100]; s = np.exp(lp).sum(-1, keepdims=True); lp = lp - np.log(np.maximum(s, 1 - 1e-6) / (1 - 1e-6)) * (s > 1 - 1e-6); return np.concatenate([lp, np.log(np.maximum(1 - np.exp(lp).sum(-1, keepdims=True), 1e-6))], -1)


REST = np.eye(101)[100]


def newton(F, t, w=None, ridge=1e-6, start=None):
    """Weights of the features F (each (N, 101)) and of an offset for 'anything else' that make the true entries t likeliest. Convex."""
    N = len(t); X = np.stack([*F, np.broadcast_to(REST, F[0].shape)], -1); w = np.ones(N) if w is None else w; on = w > 0; X, t, w = X[on], t[on], w[on]; k = np.arange(len(t)); th = np.zeros(X.shape[-1]); th[0] = 1; th = th if start is None else start.copy()
    X = X - X.max(1, keepdims=True); cost = lambda th: (lambda s: -(w * (s[k, t] - add(s, 1))).sum() + ridge * th @ th)(X @ th); c = cost(th)
    for _ in range(60):
        s = X @ th; p = np.exp(s - add(s, 1)[:, None]); m = np.einsum('nv,nvf->nf', p, X); g = (w[:, None] * (m - X[k, t])).sum(0) + 2 * ridge * th; H = np.einsum('nv,nvf,nvg->fg', p * w[:, None], X, X) - np.einsum('n,nf,ng->fg', w, m, m) + 2 * ridge * np.eye(len(th))
        d = np.linalg.solve(H, g); step = 1.0
        while (n := cost(th - step * d)) > c and step > 1e-6: step /= 2
        th = th - step * d; done = c - n < 1e-6 * abs(c); c = min(c, n)
        if done: break
    return th


def logq(F, t, th):
    s = sum(a * f for a, f in zip(th, F)) + th[-1] * REST; return s[np.arange(len(t)), t] - add(s, 1)


def scored(F, t, speaker, folds=11, test=None):
    """log2 q(true) for every word, the weights fitted on other people. test: other features to apply the same weights to."""
    P = sorted(set(speaker)); f = dict(zip(P, np.random.default_rng(0).permutation(len(P)) % folds)); f = np.array([f[s] for s in speaker]); out = np.zeros(len(t)); T = []
    for k in range(folds): th = newton([x[f != k] for x in F], t[f != k]); T.append(th); out[f == k] = logq([x[f == k] for x in (test or F)], t[f == k], th) / L2
    return out, np.mean(T, 0)


def people(speaker, webcam, seed=0):
    """(B, words) weights: how often each word's speaker was drawn; studio and webcam people are drawn apart, so neither group can be empty."""
    rng = np.random.default_rng(seed); out = np.zeros((B, len(speaker)))
    for g in (False, True):
        idx = np.flatnonzero(webcam == g); S, at = np.unique(speaker[idx], return_inverse=True)
        if len(S): out[:, idx] = np.stack([np.bincount(rng.integers(0, len(S), len(S)), minlength=len(S)) for _ in range(B)])[:, at]
    return out


def ratio(num, den, W):
    """sum(num)/sum(den) over all words, and for each draw."""
    return num.sum() / max(den.sum(), 1e-9), (W @ num) / np.maximum(W @ den, 1e-9)


def show(v, f=100, d=1): a, b = np.nanpercentile(v[1] * f, [2.5, 97.5]); return f'{v[0] * f:.{d}f} [{a:.{d}f}, {b:.{d}f}]'


def minus(a, b): return a[0] - b[0], a[1] - b[1]


def report(lists, *folders):
    """Part A."""
    from eval.r6_lattice_words import VISEME
    look = sounds(VISEME); lists = json.load(open(lists))
    for folder in folders:
        S = System(folder, lists); W = people(S.speaker, S.webcam); web, right = S.webcam.astype(float), S.right; wrong = 1 - right; groups = [('all', np.ones(len(web))), ('studio', 1 - web), ('webcam', web)]; pv = S.own[0]
        print(f'\n=== {S.name}: {S.clips} clips, {len(set(S.speaker))} people, {len(web)} words\nright after the true words before: ' + ', '.join(f'{g} {show(ratio(right * m, m, W))}%' for g, m in groups))
        none = dict(mixture=S.without(), **{'8 studio clips': S.without(slice(0, 8)), '8 webcam clips': S.without(slice(8, 16)), 'foreign': S.own[1], 'still': S.own[2], 'blank': S.own[3]})
        if S.applm is not None: none["app's language model"] = S.applm
        for way, pb in none.items():
            print(f'-- video taken away: {way}'); lm = pb.ndim == 1; b = pb if lm else pb[:, 100]; guess = np.exp(b); hard = np.zeros(len(b)) if lm else np.isin(pb[:, :101].argmax(1), (100,)) | (pb[:, :101].argmax(1) == S.t) & (S.t < 100); keep = {}
            for g, m in groups:
                share, alls = ratio(guess * right * m, right * m, W), ratio(guess * m, m, W); keep[g] = share, minus(share, alls)
                print(f'  {g:7s} guessable share of right words {show(share)}%, of all words {show(alls)}%, lift {show(keep[g][1])}' + ('' if lm else f'; first choice already right {show(ratio(hard * right * m, right * m, W))}% (all {show(ratio(hard * m, m, W))}%)')
                      + f'; bits per word: needed {show(ratio(-b / L2 * m, m, W), 1, 2)}' + ('' if lm else f', seen {show(ratio((pv[:, 100] - b) / L2 * m, m, W), 1, 2)}; of the bits right words need, seen {show(ratio((pv[:, 100] - b) * right * m, -b * right * m, W))}%'))
            for i, what in enumerate(('share', 'lift')): print(f'  webcam - studio, {what}: {show(minus(keep["webcam"][i], keep["studio"][i]))}')
            if lm: continue
            # too much trust in language?
            F = [with_rest(pv), -with_rest(pb)]
            for g, m in groups:
                th = newton(F, S.t, m); D = np.array([newton(F, S.t, m * W[d], start=th) for d in range(200)]) if way.endswith(('mixture', 'clips')) else th[None]; print(f'  {g:7s} best ranking a {show((th[0], D[:, 0]), 1, 2)}, b {show((th[1], D[:, 1]), 1, 2)}, b/a {show((th[1] / th[0], D[:, 1] / D[:, 0]), 1, 2)}')
            e = pv - pb; near = wrong * (S.t < 100); lang = (e[:, 100] > e[:, 101]) * near; q = np.exp(pv[:, :100]); other = (np.array([[x == h.lower() for x in p['words']] for h, p in zip(S.h, words(S, lists))]) == 0) * q; want = (other * (e[:, :100] > e[:, 101:])).sum(1) / np.maximum(other.sum(1), 1e-9) * near
            for g, m in groups: x, y = ratio(lang * m, near * m, W), ratio(want * m, near * m, W); print(f'  {g:7s} errors on listed words where the video spoke for the true word: {show(x)}%, expected of an ideal reader {show(y)}%, excess {show(minus(x, y))}')
        if S.ctc is not None:
            for i, way in ((-1, 'mixture'), (1, 'foreign'), (2, 'still'), (3, 'blank')): print(f'-- CTC head, {way}: bits seen per word ' + ', '.join(f'{g} {show(ratio((S.ctc[0] - S.ctc[i]) / L2 * m, m, W), 1, 2)}' for g, m in groups))
        explain(S, none['mixture'][:, 100], W, look)


def words(S, lists):
    """The word list of every kept row."""
    from eval.openbench import meta
    return [p for c in meta('dev') if c['id'] in lists for w, p in zip(c['text'].split(), lists[c['id']]['places']) if not number(w)] if S.clips == len(lists) else sys.exit('some clips are missing')


def bolted(S, G, lam, view=0):
    """The system with G^lam multiplied into it everywhere -> with video, without (both (N, 101)); the clips are weighed anew."""
    f = lambda lp: (lambda s: s - add(s, -1)[..., None])(with_rest(lp) + lam * G); own, mix = f(S.own[view]), f(S.mix); n = np.arange(len(S.t)); step = mix[:, n, S.t]; w = np.zeros_like(step)
    for i in range(1, len(n)): w[:, i] = 0 if S.clip[i] != S.clip[i - 1] else w[:, i - 1] + step[:, i - 1]
    return own, S.without(mix=mix, weight=w)


def strengthen(S, G, L, i, view, base, mean):
    """Check 2."""
    e = with_rest(S.own[i]) - with_rest(S.without()); a0 = scored([L, e], S.t, S.speaker)[0] - base; p0 = scored([L, with_rest(S.own[i])], S.t, S.speaker)[0] - base; print(f'check 2, a stronger language model inside, video {view} : without it {mean(a0)}, plain mix {mean(p0)}')
    for lam in (0.25, 0.5, 1.0):
        o, n = bolted(S, G, lam, i); x = scored([L, o - n], S.t, S.speaker)[0] - base; y = scored([L, o], S.t, S.speaker)[0] - base; print(f'  G^{lam:g}: {mean(x)}, change {mean(x - a0)} ({100 * (x - a0).mean() / a0.mean():+.1f}%); plain mix {mean(y)}, change {mean(y - p0)}')


def harder(lists, *folders):
    """Check 2 with a far weaker outside model (word frequencies) and the 1.5B model bolted on. Added after check 2 as planned had passed too easily."""
    lists = json.load(open(lists))
    for f in folders:
        S = System(f, lists); W = people(S.speaker, S.webcam); one = np.ones(len(S.t)); base = scored([S.outside['zipf']], S.t, S.speaker)[0]; print(f'\n=== {S.name}, harder check 2')
        for i, view in ((0, 'sharp'), (5, 'blurred by 3 pixels'), (6, 'blurred by 6 pixels')): strengthen(S, S.outside['big'], S.outside['zipf'], i, view, base, lambda x: show(ratio(x, one, W), 1, 3))


def planted(lists, *folders):
    """Could the test for too much trust in language have failed? Plant that fault: multiply extra language, to the power lam, into everything the system says, with every video. Its belief without video is then estimated
    anew from its own planted answers, as for any system."""
    lists = json.load(open(lists))
    for f in folders:
        S = System(f, lists); W = people(S.speaker, S.webcam); one = np.ones(len(S.t)); web = S.webcam.astype(float); k = np.arange(len(S.t)); own = with_rest(S.without()); print(f'\n=== {S.name}, planted shortcut (weights a and b; share of errors on listed words where the video spoke for the true word, found - expected of an ideal reader)')
        for what, G in (('its own language', own), ('the 1.5B outside model', S.outside['big'])):
            for lam in (0, 0.1, 0.3, 0.5):
                o, n = bolted(S, G, lam); out = []
                for m in (one, web): th = newton([o, -n], S.t, m); D = np.array([newton([o, -n], S.t, m * W[d], start=th) for d in range(200)]); out.append(f'a {show((th[0], D[:, 0]), 1, 2)}, b {show((th[1], D[:, 1]), 1, 2)}')
                h = o[:, :100].argmax(1); e = o - n; near = ((h != S.t) & (S.t < 100)).astype(float); lang = (e[k, S.t] > e[k, h]) * near; q = np.exp(o[:, :100]); q[k, h] = 0; want = (q * (e[:, :100] > e[k, h][:, None])).sum(1) / np.maximum(q.sum(1), 1e-12) * near; x, y = ratio(lang, near, W), ratio(want, near, W)
                print(f'  {what}, extra {lam:.0%}: all {out[0]}; webcam {out[1]}; errors {show(x)} - {show(y)} = {show(minus(x, y))}; first choice in the list wrong {show(ratio(near, (S.t < 100) * one, W))}%', flush=True)


def beyond(lists, *folders):
    """Part C: the checks, then bits per word beyond the outside model."""
    lists = json.load(open(lists)); SY = [System(f, lists) for f in folders]; keep = {}
    for S in SY:
        W = people(S.speaker, S.webcam); one = np.ones(len(S.t)); web = S.webcam.astype(float); none = with_rest(S.without()); E = lambda i: with_rest(S.own[i]) - none; mean = lambda x, m=one: show(ratio(x * m, m, W), 1, 3); print(f'\n=== {S.name}: {len(S.t)} words, {len(set(S.speaker))} people; true word in the list {100 * np.mean(S.t < 100):.1f}%')
        base = {m: scored([L], S.t, S.speaker) for m, L in S.outside.items()}; print('outside model alone, bits still needed per word: ' + ', '.join(f'{m} {mean(-v[0])}' for m, v in base.items()))
        main, th = scored([S.outside['big'], E(0)], S.t, S.speaker); bits = main - base['big'][0]; keep[S.name] = bits, W, S; print(f'BITS beyond the outside model: {mean(bits)} per word; studio {mean(bits, 1 - web)}, webcam {mean(bits, web)}; on listed words {mean(bits, (S.t < 100) * one)}, on the rest {mean(bits, (S.t == 100) * one)}; weights a {th[0]:.2f}, b {th[1]:.2f}, offset {th[2]:.2f}')
        print('check 1, no real video, fitted on it: ' + ', '.join(f'{n} {mean(scored([S.outside["big"], E(i)], S.t, S.speaker)[0] - base["big"][0])}' for i, n in ((1, 'foreign'), (2, 'still'), (3, 'blank'))))
        print('check 1b, the same with the weights of the real video: ' + ', '.join(f'{n} {mean(scored([S.outside["big"], E(0)], S.t, S.speaker, test=[S.outside["big"], E(i)])[0] - base["big"][0])}' for i, n in ((1, 'foreign'), (2, 'still'), (3, 'blank'))))
        for n, c in ((4, [0, 1, 8, 9]), (8, [0, 1, 2, 3, 8, 9, 10, 11]), (16, list(range(16)))):
            w = S.weight[c]; w = np.exp(w - add(w, 0)); print(f'{n} clips: bits {mean(scored([S.outside["big"], with_rest(S.own[0]) - with_rest(S.without(c))], S.t, S.speaker)[0] - base["big"][0])}, clips that count {mean(1 / (w ** 2).sum(0))}')
        G, L = S.outside['big'], S.outside['small']
        for i, view in ((0, 'sharp'), (5, 'blurred by 3 pixels')): strengthen(S, G, L, i, view, base['small'][0], mean)
        B_ = [bits] + [scored([S.outside['big'], E(4 + k)], S.t, S.speaker)[0] - base['big'][0] for k in range(3)]; print('check 3, blur 0, 1.5, 3, 6: ' + ', '.join(mean(b) for b in B_) + '; steps ' + ', '.join(mean(y - x) for x, y in zip(B_, B_[1:])))
        for m in ('zipf', 'small', 'big'): x = scored([S.outside[m], E(0)], S.t, S.speaker)[0] - base[m][0]; keep[S.name, m] = x; print(f'check 5, outside model {m}: {mean(x)}')
        for n, c in (('8 studio clips', slice(0, 8)), ('8 webcam clips', slice(8, 16))): print(f'without video by {n}: {mean(scored([S.outside["big"], with_rest(S.own[0]) - with_rest(S.without(c))], S.t, S.speaker)[0] - base["big"][0])}')
        for i, n in ((2, 'still'), (3, 'blank')): print(f'without video by {n}: {mean(scored([S.outside["big"], with_rest(S.own[0]) - with_rest(S.own[i])], S.t, S.speaker)[0] - base["big"][0])}')
        print(f'plain mix with the big outside model (a warning, not the measure): {mean(scored([S.outside["big"], with_rest(S.own[0])], S.t, S.speaker)[0] - base["big"][0])}')
    for i, S in enumerate(SY):
        for T in SY[i + 1:]:
            assert (S.w == T.w).all(); W = keep[S.name][1]; one = np.ones(len(S.t)); print(f'\n{S.name} - {T.name}: words wrong after the true words {show(ratio(T.right - S.right, one, W))} points; bits ' + ', '.join(f'{m} {show(ratio(keep[S.name, m] - keep[T.name, m], one, W), 1, 3)}' for m in ('zipf', 'small', 'big')))


def explained(X, y, w, who, draws=2000):
    """Share of the variance of y explained on left-out people, for several sets of features; and people drawn anew. X: {name: (rows, features)}."""
    P = sorted(set(who)); err = {}
    def left_out(x):
        x = np.column_stack([np.ones(len(y)), x]) if x is not None else np.ones((len(y), 1)); out = np.zeros(len(y))
        for p in P: m = who != p; r = np.sqrt(w[m]); out[~m] = x[~m] @ np.linalg.lstsq(x[m] * r[:, None], y[m] * r, rcond=None)[0]
        return w * (y - out) ** 2
    null = left_out(None); err = {k: left_out(v) for k, v in X.items()}; rng = np.random.default_rng(0); at = np.array([P.index(p) for p in who]); D = np.stack([np.bincount(rng.integers(0, len(P), len(P)), minlength=len(P)) for _ in range(draws)])[:, at]
    return {k: (1 - e.sum() / null.sum(), 1 - (D @ e) / (D @ null)) for k, e in err.items()}


def missed(true, read):
    """For each true word, 1 if it is replaced or missing when the two are lined up with the fewest changes; and the number of extra words. On ties: replaced, then missing, then extra."""
    n, m = len(true), len(read); D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1): D[i, j] = min(D[i - 1, j - 1] + (true[i - 1] != read[j - 1]), D[i - 1, j] + 1, D[i, j - 1] + 1)
    out, i, j, extra = [1] * n, n, m, 0
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (true[i - 1] != read[j - 1]): out[i - 1] = int(true[i - 1] != read[j - 1]); i -= 1; j -= 1
        elif i and D[i, j] == D[i - 1, j] + 1: i -= 1
        else: extra += 1; j -= 1
    return out, extra


SPLITS = dict(outside='outside model', common='word frequency')


def sums(lists, *folders):
    """FOLDER.sums.json: sums per clip and counts of words, no word and no name; clips are numbered in the benchmark's order. This is all that has to travel between machines whose word lists differ."""
    lists = json.load(open(lists))
    for f in folders:
        S = System(f, lists); out = clip_sums(S, f); path = f.rstrip('/') + '.sums.json'; json.dump(out, open(path, 'w')); T = {k: sum(r[k] for r in out['clips']) for k in out['clips'][0]}
        print(f'{path}: {len(out["clips"])} clips; per word ' + ', '.join(f'{k} {T[k] / T["words"]:.3f}' for k in ('wrong', 'listed', 'need zipf', 'need small', 'need big', 'bits zipf', 'bits small', 'bits big', 'own')), T['words'], 'words')


def clip_sums(S, folder=''):
    from eval.openbench import meta
    from wordfreq import zipf_frequency
    v = dict(words=np.ones(len(S.t)), wrong=1 - S.right, listed=(S.t < 100).astype(float), own=S.own[0][:, 100] / L2); e = with_rest(S.own[0]) - with_rest(S.without())
    for m, L in S.outside.items(): base = scored([L], S.t, S.speaker)[0]; v['need ' + m] = -base; v['bits ' + m] = scored([L, e], S.t, S.speaker)[0] - base
    halves = dict(words='words', wrong='wrong', bits='bits big', own='own'); path = folder.rstrip('/') + '.free.jsonl'
    if os.path.exists(path):
        R = {r['id']: re.sub(r'\bTO MORROW\b', 'TOMORROW', r['text']).split() for r in map(json.loads, open(path))}; miss = []; extra = 0
        if set(S.clip) <= R.keys():
            for c in meta('dev'):
                if c['id'] in set(S.clip): t = c['text'].split(); x, e_ = missed(t, R[c['id']]); extra += e_; miss += [a for a, w in zip(x, t) if not number(w)]
            v['free'] = np.array(miss, float); assert len(miss) == len(S.t); halves['free'] = 'free'; print(f'{S.name}, free reading: {100 * v["free"].mean():.1f}% of the true words wrong, {100 * extra / len(miss):.1f} extra words per 100')
    for k, L in (('outside', S.outside['big'][np.arange(len(S.t)), S.t]), ('common', np.array([zipf_frequency(w.lower(), 'en') for w in S.w]))):
        easy = L >= np.median(L)
        for half, m in (('expected', easy), ('unexpected', ~easy)): v.update({f'{k} {half} {n}': v[q] * m for n, q in halves.items()})
    at = {c['id']: i for i, c in enumerate(meta('dev'))}; i = np.array([at[c] for c in S.clip]); return dict(system=S.name, clips=[dict(clip=int(c), **{k: round(float(x[i == c].sum()), 6) for k, x in v.items()}) for c in sorted(set(i))])


def loaded(lists, paths):
    """Sums of each system, from its folder or from a .sums.json made on another machine."""
    out = []
    for p in paths: out.append(json.load(open(p)) if p.endswith('.json') else clip_sums(System(p, json.load(open(lists))), p))
    return out


def compare(lists, *paths):
    """Every pair of systems, on the clips both have read."""
    from eval.openbench import meta
    M = meta('dev'); SY = loaded(lists, paths)
    for S in SY: n = sum(r['words'] for r in S['clips']); print(f'{S["system"]}: ' + ', '.join(f'{k} {sum(r[k] for r in S["clips"]) / n:.4f}' for k in ('listed', 'need zipf', 'need small', 'need big')) + ' per word (the word lists of two machines must agree here)')
    for i, S in enumerate(SY):
        for T in SY[i + 1:]:
            A, C = ({r['clip']: r for r in x['clips']} for x in (S, T)); I = sorted(A.keys() & C.keys()); assert all(A[k]['words'] == C[k]['words'] for k in I); W = people(np.array([M[k]['speaker'] for k in I]), np.array([M[k]['kind'] == 'webcam' for k in I])); g = lambda X, q: np.array([X[k][q] for k in I]); n = g(A, 'words')
            print(f'{S["system"]} - {T["system"]}, {len(I)} clips: words wrong after the true words {show(ratio(g(A, "wrong") - g(C, "wrong"), n, W))} points; bits ' + ', '.join(f'{m} {show(ratio(g(A, "bits " + m) - g(C, "bits " + m), n, W), 1, 3)}' for m in ('zipf', 'small', 'big')))


def decide(lists, *paths):
    """Do bits on a person's expected words predict the errors on the unexpected ones better than simpler numbers?"""
    from eval.openbench import meta
    M = meta('dev'); SY = loaded(lists, paths)
    for wrong, title_ in (('wrong', 'words wrong after the true words'), ('free', 'words wrong in free reading')):
        if not all(f"outside expected {wrong}" in S["clips"][0] for S in SY): continue
        for key, split in SPLITS.items():
            rows = []
            for s, S in enumerate(SY):
                for p in sorted({M[r['clip']]['speaker'] for r in S['clips']}):
                    R = [r for r in S['clips'] if M[r['clip']]['speaker'] == p]; a, b = ({n: sum(r[f'{key} {half} {n}'] for r in R) for n in ('words', wrong, 'bits', 'own')} for half in ('expected', 'unexpected'))
                    if min(a['words'], b['words']) >= 10: rows.append((p, s, *(a[n] / a['words'] for n in (wrong, 'bits', 'own')), b[wrong] / b['words'], b['words']))
            who = np.array([r[0] for r in rows]); s, x, bits, lp, y, w = (np.array([r[k] for r in rows], float) for k in range(1, 7)); print(f'\n{title_}, split by {split}: {len(rows)} pairs of person and system, {len(set(who))} people')
            for title, m in [('all systems together', np.ones(len(y), bool))] + [(S["system"], s == i) for i, S in enumerate(SY)]:
                X = {'(i) words wrong': x[m, None], '(ii) bits': bits[m, None], '(iii) words wrong and bits': np.column_stack([x, bits])[m], '(iv) words wrong and own log-probability': np.column_stack([x, lp])[m]}; r = explained(X, y[m], w[m], who[m])
                print(f' {title}: ' + ', '.join(f'{k} {show(v, 1, 3)}' for k, v in r.items())); k = list(r); print(f'   (iii) - (i) {show(minus(r[k[2]], r[k[0]]), 1, 3)}; (iii) - (iv) {show(minus(r[k[2]], r[k[3]]), 1, 3)}')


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


def explain(S, blind, W, look, draws=300):
    from wordfreq import zipf_frequency
    F = [look(w) for w in S.w]; right = S.right; ok = [i for i, f in enumerate(F) if f]; y = 1 - right[ok]
    X = np.array([[zipf_frequency(S.w[i].lower(), 'en'), -blind[i] / L2, *F[i]] for i in ok]); Z = (X - X.mean(0)) / X.std(0); web = S.webcam[ok].astype(float); A = np.column_stack([np.ones(len(ok)), web - web.mean(), Z])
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
        T = np.array([r['frames'] for r in rows], float); c = np.zeros((len(rows), 6))       # a reader that knows only the number of pictures
        for f in range(folds):
            tr, te = fold[who] != f, fold[who] == f; cut = np.quantile(T[tr], [0.2, 0.4, 0.6, 0.8]); b = np.digitize(T, cut)
            for i, (v, m, t) in enumerate(D): n = np.ones((5, v.shape[1])) * 5 / v.shape[1]; np.add.at(n, (b[tr], t[tr]), 1); c[te, i] = -np.log2((n / n.sum(1, keepdims=True))[b[te], t[te]])
        print(f'  number of pictures alone: strict {show(ratio(E["strict"] - c.sum(1), one, draw), 1, 2)}, likely {show(ratio(E["likely"] - c.sum(1), one, draw), 1, 2)} bits')
        t = cost['main'].sum(1); per = np.array([E['strict'] - t[who == i].mean() for i in range(len(P))]); wr = np.array([best['main'][who == i].mean() for i in range(len(P))])
        print('  per person, main, strict: lowest %.1f, quarter %.1f, median %.1f, three quarters %.1f, highest %.1f bits' % tuple(np.percentile(per, [0, 25, 50, 75, 100])), f'; rank correlation of bits and words right over people {rho(per, wr):.2f}')
    names = [n for n in dict.fromkeys(k[0] for k in keep)]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for kind in ('raw', 'main', 'offsets'):
                (x, u, R), (y, v, S) = keep[a, kind], keep[b, kind]; assert [r['id'] for r in R] == [r['id'] for r in S]
                P = sorted({r['speaker'] for r in R}); who = np.array([P.index(r['speaker']) for r in R]); rng = np.random.default_rng(1); draw = np.stack([np.bincount(rng.integers(0, len(P), len(P)), minlength=len(P)) for _ in range(B)]).astype(float)[:, who]
                print(f'{a} - {b}, {kind}: bits {show(ratio(x - y, np.ones(len(x)), draw), 1, 2)}, words right {show(ratio(u - v, np.ones(len(x)), draw))}')
