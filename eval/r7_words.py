"""Round 7: do finished lip readers tell look-alike WORDS apart in fluent speech (bill/pill, feed/feet)? Plan: docs/research/r7_word_pairs.md. Runs where r6/opentrain's clips are ($OT). Prints and stores numbers only, never a sentence or word.

  PYTHONPATH=<folder with cmudict and wordfreq> python eval/r7_words.py count
  ...                                           python eval/r7_words.py score hush|flare [--jobs 4]      # $OT/r7_words_*.jsonl, stays there; resumable; FLARE=<flare.pt>
  python eval/r7_words.py table

One video is encoded once and scores every sentence asked of it: its own and those of 8 other people's clips of nearly equal length. For the tested word w and its partner: d = log p(sentence with the voiceless word) - log p(with the voiced word).
  L  = mean d over the 8 foreign videos: what the reader believes without seeing this mouth
  s  = d(own video) - L
  s' = s - beta L, beta fitted among words of the same truth. Needed because a reader may lean on language more (or less) with the right video than with a wrong one; then s still holds language, and in real speech language knows the answer.
Statistic: over pairs of words of one place (lips, tongue tip, tongue back), one said voiceless and one said voiced: how often is s' higher for the voiceless one. Places weighted by n1 n0 / (n1 + n0). Intervals: people drawn anew, beta fitted anew.
"""
import difflib, hashlib, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
import numpy as np
OT = os.environ.get('OT', '/home/user/data/ot'); FOREIGN = 8; LEAST = 3.0; FLOOR = 80.0
PORTION = dict(voicing=800, control=400)                                  # words per position (start, end), chosen by hash before anything is scored
PLACE = dict(B='D', D='B', P='T', T='P', M='N', N='M')                     # positive control: another place, seen on the lips
NUMBER = set('zero one two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion oh'.split())
def items(text):
    """[(position in the sentence, partner word, where, place, kind, truth)]; kind voicing: truth 1 = voiceless said; kind control: truth 1 = tongue-tip sound said. Taps (final T or D before a vowel) are left out."""
    from r7_word_pairs import BY, D, SMALL, SWAP, partner
    from wordfreq import zipf_frequency as zipf
    W = text.lower().split(); out = []
    for i, w in enumerate(W):
        if w not in D or w in NUMBER or "'" in w: continue
        q = D[w][0]
        for where, (s, c) in partner(w, LEAST).items():
            if c in NUMBER or (where == 'end' and s in 'TD' and i + 1 < len(W) and W[i + 1] in D and D[W[i + 1]][0][0][0] in 'AEIOU'): continue
            out.append((i, c, where, {'B': 'lips', 'P': 'lips', 'D': 'tip', 'T': 'tip', 'G': 'back', 'K': 'back'}[s], 'small' if w in SMALL or c in SMALL else 'voicing', int(s in 'PTK')))
        if w in SMALL: continue
        for where, k in (('start', 0), ('end', len(q) - 1)):
            if q[k] in PLACE and len(q) > 1:
                c = max((x for x in BY[q[:k] + (PLACE[q[k]],) + q[k + 1:]] if x not in SMALL and x not in NUMBER and "'" not in x and x != w), key=lambda x: zipf(x, 'en'), default=None)
                if c and zipf(c, 'en') >= LEAST: out.append((i, c, where, ''.join(sorted(q[k] + PLACE[q[k]])), 'control', int(q[k] in 'DTN')))
    return out
def swapped(text, i, c): w = text.split(); w[i] = c.upper(); return ' '.join(w)
def span(text, words, i, n):
    """pictures (a, b) of word i, 0.1 s more on each side, from the recogniser's word starts; None if the word cannot be placed"""
    A = [re.sub(r"[^A-Z']", '', w.upper()) for w in text.split()]; B = [re.sub(r"[^A-Z']", '', w[0].upper()) for w in words]
    for m in difflib.SequenceMatcher(None, A, B, autojunk=False).get_matching_blocks():
        if m.a <= i < m.a + m.size:
            k = m.b + i - m.a; t0 = words[k][1]; t1 = min(words[k + 1][1] if k + 1 < len(words) else t0 + .6, t0 + 1.); a, b = max(0, int((t0 - .1) * 25)), min(n, int(np.ceil((t1 + .1) * 25))); return (a, b) if b > a else None
def hidden(x, ab): x = x.copy(); x[ab[0]:ab[1]] = x[max(0, ab[0] - 1)]; return x
def portion(C, quota=PORTION):
    """the same portion on every machine: tested words by hash; then place controls by hash, first from clips already in it, so that few videos are read. Never looks at a score. Clips without a chosen test go."""
    T = [(hashlib.md5(f"{c['id']}|{t[0]}|{t[1]}|{t[2]}|{t[4]}".encode()).hexdigest(), i, n) for i, c in enumerate(C) for n, t in enumerate(c['tests'])]; keep = set(); used = set()
    for kind in ('voicing', 'control'):
        for where in ('start', 'end'): keep |= {q[1:] for q in sorted((q for q in T if C[q[1]]['tests'][q[2]][2] == where and C[q[1]]['tests'][q[2]][4] == kind), key=lambda q: (q[1] not in used, q[0]))[:quota[kind]]}
        if kind == 'voicing': used = {i for i, _ in keep}
    return [dict(c, tests=[t for n, t in enumerate(c['tests']) if (i, n) in keep]) for i, c in enumerate(C) if any((i, n) in keep for n in range(len(c['tests'])))]
def plan(C): return hashlib.md5(json.dumps([[c['id'], c['n'], c['person'], c['tests']] for c in C]).encode()).hexdigest()[:12]
def readings(p, C):
    """video -> its line; stops if the file was made for other words or another corpus"""
    V = {r['video']: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
    if any(r.get('plan') != plan(C) for r in V.values()): sys.exit('this file was scored for another choice of words: move it away and score again')
    return V
def corpus():
    """[clip with person, tests]; without the open benchmark's reserved people, other studies' people and the 'held' part"""
    from r6_opentrain_data import clips, norm, study, talks
    T, no = talks(), study(); out = []
    for c in clips():
        if c['split'] == 'held' or c['talk'] in no: continue
        c['person'] = '+'.join(sorted(norm(p) for p in T[c['talk']]['persons'])) or c['talk']; c['tests'] = items(c['text']); out.append(c)
    return sorted(out, key=lambda c: c['id'])
def foreigners(C):
    """clip -> 8 clips of other people, nearest in length; ties by hash"""
    n = np.array([c['n'] for c in C]); h = np.array([int(hashlib.md5(c['id'].encode()).hexdigest()[:8], 16) / 16 ** 8 for c in C]); P = np.array([c['person'] for c in C]); out = {}
    for i, c in enumerate(C):
        if c['tests']: o = [j for j in np.argsort(np.abs(n - n[i]) + h) if P[j] != P[i]][:FOREIGN]; out[i] = [int(j) for j in o]
    return out
def score(name, jobs, C=None, crops=None):
    import torch
    if C is None: from r6_opentrain_data import crops; C = portion(corpus())
    F = foreigners(C); asked = {}
    for i, o in F.items():
        for j in [i] + o: asked.setdefault(j, []).append(i)
    p = f'{OT}/r7_words_{name}.jsonl'; sig = plan(C); done = set(readings(p, C)); todo = [j for j in sorted(asked) if C[j]['id'] not in done]; torch.set_num_threads(1); print(len(asked), 'videos,', len(todo), 'to read', flush=True)
    if name == 'flare':
        from hush.flare import Flare
        m = Flare.load(os.environ['FLARE']).eval(); enc = lambda x: m.encode(m.normalize(x), None); read = lambda e, t: dict(flare=[float(v) for v in m.score(e, [s.lower() for s in t])[0]])
    else:
        from hush.ensemble import SECOND_MODEL
        from hush.flare_vote import HushScores
        from hush.recognizer import Recognizer
        r = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=False); h = HushScores(r); enc = r.encode
        def read(e, t): q = h(e, t); return {k: [float(z['scores'][k]) for z in q] for k in ('decoder', 'decoder2')}
    def ds(e, i):
        """d of every test of sentence i with this video; all its sentences in one go"""
        c = C[i]; got = read(e, [c['text']] + [swapped(c['text'], t[0], t[1]) for t in c['tests']]); return {k: [round((v[0] - v[1 + n]) * (1 if t[5] else -1), 4) for n, t in enumerate(c['tests'])] for k, v in got.items()}
    pids = []
    for w in range(jobs):
        pid = os.fork()
        if pid: pids.append(pid); continue
        code = 1
        try:
            with open(p, 'a') as f, torch.no_grad():
                for j in todo[w::jobs]:
                    x = crops(C[j]); e = enc(x); out = {C[i]['id']: ds(e, i) for i in asked[j]}; hide = {}
                    if j in F:
                        for n, t in enumerate(C[j]['tests']):          # own video with only this word hidden; not for small words
                            ab = span(C[j]['text'], C[j]['words'], t[0], len(x)) if t[4] == 'voicing' else None
                            if ab: hide[n] = {k: v[n] for k, v in ds(enc(hidden(x, ab)), j).items()}
                    f.write(json.dumps(dict(plan=sig, video=C[j]['id'], d=out, hidden=hide)) + '\n'); f.flush()
            code = 0
        except BaseException as err: print('stopped:', type(err).__name__, flush=True)      # the message could hold a sentence
        finally: os._exit(code)
    print('done' if not [q for q in pids if os.waitpid(q, 0)[1]] else 'a process failed', flush=True)
def rows(C, name, key):
    """one row per test: person, where, place, kind, truth, own, foreign (8), hidden or nan, source"""
    V = readings(f'{OT}/r7_words_{name}.jsonl', C); out = []; F = foreigners(C); short = len({j for i, o in F.items() for j in [i] + o} - {j for j, c in enumerate(C) if c['id'] in V})
    if short: sys.exit(f'{short} videos are not scored yet: no table before the end')
    for i, o in F.items():
        c = C[i]
        for n, t in enumerate(c['tests']):
            g = lambda j: V[C[j]['id']]['d'][c['id']][key][n]; h = V[c['id']]['hidden'].get(str(n))
            out.append(dict(person=c['person'], where=t[2], place=t[3], kind=t[4], truth=t[5], own=g(i), foreign=[g(j) for j in o], hidden=h[key] if h else np.nan, clear=c['split'].startswith('clear')))
    return out
def auc(R, value, base, level=.95, adjust=True, draws=2000, seed=0):
    """-> (percent, low, high, words, people). value, base: functions of a row. s = value - base; adjusted for beta x base within truth and place."""
    R = [r for r in R if np.isfinite(value(r))]
    if not R: return None
    L = np.array([base(r) for r in R]); S = np.array([value(r) for r in R]) - L; ppl = {p: n for n, p in enumerate(sorted({r['person'] for r in R}))}; P = np.array([ppl[r['person']] for r in R]); Y = np.array([r['truth'] for r in R]); K = np.array([r['place'] for r in R]); cells = [np.where((K == k) & (Y == y))[0] for k in sorted(set(K)) for y in (0, 1)]
    def stat(w):
        b = 0.
        if adjust:
            xy = xx = 0.
            for c in cells:
                q = w[c]
                if q.sum() > 0: l, s = L[c] - (q @ L[c]) / q.sum(), S[c] - (q @ S[c]) / q.sum(); xy += q @ (l * s); xx += q @ (l * l)
            b = xy / (xx + 1e-9)
        v = S - b * L; num = den = 0.
        for lo, hi in zip(cells[::2], cells[1::2]):
            a, c = w[lo], w[hi]
            if a.sum() > 0 and c.sum() > 0:
                o = lo[np.argsort(v[lo])]; cw = np.r_[0, np.cumsum(w[o])]; left, right = np.searchsorted(v[o], v[hi], 'left'), np.searchsorted(v[o], v[hi], 'right'); u = c @ (cw[left] + cw[right]) / 2 / a.sum() / c.sum(); z = a.sum() * c.sum() / (a.sum() + c.sum()); num += z * u; den += z
        return num / den if den else np.nan
    g = np.random.default_rng(seed); m = [stat(np.bincount(g.integers(len(ppl), size=len(ppl)), minlength=len(ppl))[P].astype(float)) for _ in range(draws)]; lo, hi = np.nanquantile(m, [(1 - level) / 2, (1 + level) / 2]); return 100 * stat(np.ones(len(R))), 100 * lo, 100 * hi, len(R), len(ppl)
own, mean8 = (lambda r: r['own']), (lambda r: float(np.mean(r['foreign'])))
show = lambda a: '   none' if a is None else f'{a[0]:5.1f} ({a[1]:.1f} to {a[2]:.1f}), {a[3]} words, {a[4]} people'
def verdict(R, say=print):
    """the whole table of one reader; returns {'start': 'yes' | 'not shown' | 'void', 'end': ...}"""
    out = {}
    for where in ('start', 'end'):
        Q = [r for r in R if r['where'] == where]; V = [r for r in Q if r['kind'] == 'voicing']; main = auc(V, own, mean8, .975); control = auc([r for r in Q if r['kind'] == 'control'], own, mean8); null = auc(V, lambda r: r['foreign'][0], lambda r: float(np.mean(r['foreign'][1:]))); hid = auc(V, lambda r: r['hidden'], mean8)
        ok = control and control[0] >= FLOOR and all(a and a[1] <= 50 <= a[2] for a in (null, hid)); out[where] = 'void' if not ok else 'yes' if main[1] > 50 else 'not shown'
        say(f'  {where.upper()}  main (97.5%) {show(main)}  -> {out[where]}'); say(f'    control, another place (floor {FLOOR:.0f}) {show(control)}\n    null, one foreign video {show(null)}\n    null, own video with the word hidden {show(hid)}\n    without the correction for language {show(auc(V, own, mean8, adjust=False))}')
        if V:
            towards = lambda r: mean8(r) * (1 if r['truth'] else -1); cut = np.quantile([towards(r) for r in V], [1 / 3, 2 / 3])
            for n, name in enumerate(('against the word said', 'in between', 'for the word said')): say(f'    language {name:22} {show(auc([r for r in V if np.searchsorted(cut, towards(r)) == n], own, mean8))}')
            for k in ('lips', 'tip', 'back'): say(f'    {k:5} {show(auc([r for r in V if r["place"] == k], own, mean8))}')
            say(f'    talks {show(auc([r for r in V if not r["clear"]], own, mean8))}\n    films {show(auc([r for r in V if r["clear"]], own, mean8))}')
        say(f'    small words {show(auc([r for r in Q if r["kind"] == "small"], own, mean8))}')
    return out
def paired(R, level=.95, adjust=True, draws=2000, seed=0):
    """What the sight of the word itself adds: d = own video - own video with only this word hidden. Sentence, context and language are the same in both.
    If the reader leans on language differently once the word is hidden, d still holds b x hidden; b = cov(d, foreign) / cov(hidden, foreign) within the same truth: the foreign mean is only the instrument, so its noise does no harm.
    -> (percent, low, high, words, people), mean d towards the truth (low, high), b"""
    R = [r for r in R if np.isfinite(r['hidden'])]
    if not R: return None
    h, L = np.array([r['hidden'] for r in R]), np.array([mean8(r) for r in R]); d = np.array([r['own'] for r in R]) - h; ppl = {p: n for n, p in enumerate(sorted({r['person'] for r in R}))}; P = np.array([ppl[r['person']] for r in R]); Y = np.array([r['truth'] for r in R]); K = np.array([r['place'] for r in R]); cells = [np.where((K == k) & (Y == y))[0] for k in sorted(set(K)) for y in (0, 1)]
    def stat(w):
        up = down = 0.
        for c in cells:
            q = w[c]
            if q.sum() > 0: l = L[c] - (q @ L[c]) / q.sum(); up += q @ (l * d[c]); down += q @ (l * h[c])
        b = up / down if adjust and abs(down) > 1e-9 else 0.; v = d - b * h; num = den = gap = 0.
        for lo, hi in zip(cells[::2], cells[1::2]):
            a, c = w[lo], w[hi]
            if a.sum() > 0 and c.sum() > 0:
                o = lo[np.argsort(v[lo])]; cw = np.r_[0, np.cumsum(w[o])]; left, right = np.searchsorted(v[o], v[hi], 'left'), np.searchsorted(v[o], v[hi], 'right'); u = c @ (cw[left] + cw[right]) / 2 / a.sum() / c.sum(); z = a.sum() * c.sum() / (a.sum() + c.sum()); num += z * u; den += z; gap += z * ((c @ v[hi]) / c.sum() - (a @ v[lo]) / a.sum()) / 2
        return (100 * num / den, gap / den, b) if den else (np.nan,) * 3
    g = np.random.default_rng(seed); m = np.array([stat(np.bincount(g.integers(len(ppl), size=len(ppl)), minlength=len(ppl))[P].astype(float)) for _ in range(draws)]); lo, hi = np.nanquantile(m, [(1 - level) / 2, (1 + level) / 2], axis=0); a = stat(np.ones(len(R))); return (a[0], lo[0], hi[0], len(R), len(ppl)), (a[1], lo[1], hi[1]), (a[2], lo[2], hi[2])
def second():
    """second look at the first portion, rule written down before it is run (docs/research/r7_word_pairs.md); can only stop the question or send it to new words"""
    C = portion(corpus()); R = [r for r in rows(C, 'flare', 'flare') if r['kind'] == 'voicing']; tri = lambda a: f'{a[0]:+.2f} ({a[1]:+.2f} to {a[2]:+.2f})'
    for where in ('start', 'end'):
        V = [r for r in R if r['where'] == where]; ok = lambda Q, **k: paired(Q, **k)
        for name, Q, k in (('MAIN, 97.5%', V, dict(level=.975)), ('without the slope b', V, dict(adjust=False)), ('talks', [r for r in V if not r['clear']], {}), ('films', [r for r in V if r['clear']], {}), ('language for the word', [r for r in V if mean8(r) * (2 * r['truth'] - 1) > 0], {}), ('language against the word', [r for r in V if mean8(r) * (2 * r['truth'] - 1) <= 0], {})):
            a = ok(Q, **k); print(f'{where:5s} {name:26s}', 'none' if a is None else f'{show(a[0])}; mean {tri(a[1])}; b {tri(a[2])}')
        t = lambda f: np.mean([f(r) * (2 * r['truth'] - 1) for r in V if np.isfinite(r['hidden'])]); print(f"{where:5s} mean score towards the truth: own {t(own):+.2f}, word hidden {t(lambda r: r['hidden']):+.2f}, foreign {t(mean8):+.2f}")
def table():
    C = portion(corpus()); have = [(n, k) for n, ks in (('flare', ['flare']), ('hush', ['decoder', 'decoder2'])) if os.path.exists(f'{OT}/r7_words_{n}.jsonl') for k in ks]
    for n, (f, k) in enumerate(have): print(f"\n{k}{'  <- THE READER THAT COUNTS' if n == 0 else ''}"); verdict(rows(C, f, k))
def count():
    A = corpus()
    for name, C in (('ALL', A), ('THE PORTION THAT IS SCORED', portion(A))):
        n = {}
        for c in C:
            for t in c['tests']: n.setdefault((t[4], t[2], t[3]), []).append((c['person'], t[5]))
        print(name, len(C), 'clips,', len({c['person'] for c in C}), 'people, plan', plan(C)); [print('  ', *k, len(v), 'words,', len({p for p, _ in v}), 'people, truth 1:', sum(t for _, t in v)) for k, v in sorted(n.items())]
def bothways(C):
    """words whose partner is ALSO spoken somewhere (bill here, pill there): there the two texts to compare are the same for every clip, so language cancels without any fit.
    -> {(kind, where, place): [(clips with the voiced word, clips with the voiceless word), ...]}, one entry per pair of words"""
    n = {}
    for c in C:
        W = c['text'].lower().split()
        for i, w, where, place, kind, y in c['tests']:
            if kind != 'control': n.setdefault((kind, where, place), {}).setdefault((w, W[i]) if y else (W[i], w), [0, 0])[y] += 1
    return {k: [tuple(q) for q in v.values() if min(q)] for k, v in n.items()}
def pairs():
    """counts only: how much a test of words spoken both ways would have. No word is printed."""
    for (kind, where, place), v in sorted(bothways(corpus()).items()): v = sorted(v, key=min, reverse=True); print(f"{kind:8s}{where:6s}{place:5s} {len(v):4d} pairs of words spoken both ways; clips of the rarer word, summed {sum(min(q) for q in v):5d}; largest pairs {', '.join(f'{a}/{b}' for a, b in v[:6])}")
if __name__ == '__main__': count() if sys.argv[1] == 'count' else table() if sys.argv[1] == 'table' else second() if sys.argv[1] == 'second' else pairs() if sys.argv[1] == 'pairs' else score(sys.argv[2], int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 4)
