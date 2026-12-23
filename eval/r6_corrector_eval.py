"""Pick a sentence per clip from cached candidate features (eval/r6_corrector_feats.py) with each method, tune
weights on dev, score on another file once.

    python eval/r6_corrector_eval.py --dev feats_obdev.jsonl                       # tuning table (dev)
    python eval/r6_corrector_eval.py --dev feats_obdev.jsonl --test feats_obrep.jsonl   # settings from dev, scored on test

Reports WER, its change against the first guess with paired bootstrap 95% intervals (over sentences and over
speakers), the fluent-but-wrong rate (wrong words that do not look like the word mouthed), rare-word recall, oracles.
"""
import argparse, os, sys, json, itertools, collections, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_corrector_stats import align

_norm = None


def norm(t):
    global _norm
    if _norm is None:
        try:
            from eval.openbench import normalize as _n
        except Exception:
            _n = lambda s: ' '.join(re.sub(r"[^A-Z0-9' ]+", ' ', s.upper()).split())
        _norm = _n
    return _norm(t)


# ---------------------------------------------------------------- look-alikes and rare words
_lex = None


def lexicon():
    global _lex
    if _lex is None:
        from eval.r6_corrector_channel import build_lexicon
        _lex = build_lexicon()
    return _lex


def vis(w):
    from eval.r6_corrector_channel import VIS
    p = lexicon().cmu.get(w)
    return ''.join(VIS[x] for x in p[0]) if p else None


def _ed(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def looks_alike(r, h):
    """Same or nearly the same sequence of mouth shapes (at most one shape in three differs)."""
    a, b = vis(r), vis(h)
    if a is None or b is None: return False
    return _ed(a, b) <= max(1, len(a) // 3)


def word_stats(ref, hyp, rare):
    """errors, fluent-but-wrong words (substituted or inserted words that do not look like what was mouthed),
    rare reference words, of which recovered."""
    e = fbw = nr = rr = 0
    for a, b in align(ref.split(), hyp.split()):
        if a != b:
            e += 1
            if b is not None and (a is None or not looks_alike(a, b)): fbw += 1
        if a is not None and a in rare:
            nr += 1; rr += a == b
    return e, fbw, nr, rr


# ---------------------------------------------------------------- methods
def pick(cands, f):
    best = max(range(len(cands)), key=lambda i: f(cands[i]))
    return cands[best]['text']


def methods(grid=True):
    """name -> (candidate filter, scoring function factory over params, param grid)."""
    M = {}
    nb10 = lambda c: c['kind'] == 'nbest' and c['rank'] < 10
    nb40 = lambda c: c['kind'] == 'nbest'
    M['first guess'] = (nb40, lambda p: (lambda c: -c['rank']), [{}])
    M['shipped --context (Qwen 0.5B)'] = (nb10, lambda p: (lambda c: c['beam'] + 0.7 * c.get('qwen_ctx', 0) - 0.5 * c.get('qwen_plain', 0)), [{}])
    M['LM swap: fine-tuned beam LM'] = (nb40, lambda p: (lambda c: c['lip'] + p['a'] * c['lmft'] + (0.3 - p['a']) * c['lm'] + p['b'] * len(c['text'].split())),
                                        [dict(a=a, b=b) for a in (0.1, 0.2, 0.3) for b in (0, 0.5, 1.0)])
    M['Qwen 0.5B context, weights tuned on dev'] = (nb10, lambda p: (lambda c: c['beam'] + p['x'] * c.get('qwen_ctx', 0) + p['y'] * c.get('qwen_plain', 0)),
                                                    [dict(x=x, y=y) for x in (0.3, 0.7, 1.0) for y in (-0.8, -0.5, -0.2, 0.0)])
    M['LM weight, n-best 40 re-scored'] = (nb40, lambda p: (lambda c: c['lip'] + p['a'] * c['lm']), [dict(a=a) for a in (0.0, 0.1, 0.2, 0.3)])
    M['T5 + LM weight (n-best 40)'] = (nb40, lambda p: (lambda c: c['lip'] + p['a'] * c['lm'] + p['w'] * c['t5']),
                                       [dict(a=a, w=w) for a in (0.0, 0.1, 0.2, 0.3) for w in (0.1, 0.2, 0.3, 0.5, 0.8)])
    M['T5 choose (n-best 10)'] = (nb10, lambda p: (lambda c: c['beam'] + p['w'] * c['t5']), [dict(w=w) for w in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2)])
    M['T5 choose (n-best 40)'] = (nb40, lambda p: (lambda c: c['lip'] + 0.3 * c['lm'] + p['w'] * c['t5']), [dict(w=w) for w in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2)])

    def adm(tau):
        return lambda c, top: c['kind'] == 'nbest' or c['lip'] >= top - tau
    M['T5 word slots'] = ('slots', lambda p: (lambda c: c['lip'] + 0.3 * c['lm'] + p['w'] * c['t5']),
                          [dict(w=w, tau=t) for w in (0.2, 0.3, 0.5, 0.8) for t in (1, 2, 4, 8)])
    M['T5 rewrite (lip-checked)'] = ('rewrite', lambda p: (lambda c: c['lip'] + 0.3 * c['lm'] + p['w'] * c['t5']),
                                     [dict(w=w, tau=t) for w in (0.2, 0.3, 0.5, 0.8) for t in (1, 2, 4, 8)])
    M['T5 all (n-best + slots + rewrite)'] = ('all', lambda p: (lambda c: c['lip'] + 0.3 * c['lm'] + p['w'] * c['t5']),
                                              [dict(w=w, tau=t) for w in (0.2, 0.3, 0.5, 0.8) for t in (1, 2, 4, 8)])
    M['T5 + fine-tuned LM (n-best 40)'] = (nb40, lambda p: (lambda c: c['lip'] + p['a'] * c['lmft'] + (0.3 - p['a']) * c['lm'] + p['w'] * c['t5']),
                                           [dict(a=a, w=w) for a in (0.1, 0.2, 0.3) for w in (0.1, 0.2, 0.3, 0.5)])
    return M


def run_method(rows, spec, p):
    filt, fac, _ = spec
    f = fac(p)
    out = []
    for r in rows:
        cs = r['cands']
        if callable(filt):
            cs = [c for c in cs if filt(c)]
        else:
            top = max(c['lip'] for c in cs if c['kind'] == 'nbest' and c['rank'] == 0)
            kinds = {'slots': ('nbest', 'slots'), 'rewrite': ('nbest', 'rewrite'), 'all': ('nbest', 'slots', 'rewrite')}[filt]
            cs = [c for c in cs if c['kind'] in kinds and (c['kind'] == 'nbest' or c['lip'] >= top - p['tau'])]
        need = [k for k in ('t5', 'lmft', 'qwen_ctx') if k in str(spec)]
        try:
            out.append(pick(cs, f))
        except (KeyError, ValueError):
            return None
    return out


def oracle(rows, kinds, k=None):
    out = []
    for r in rows:
        ref = norm(r['ref'])
        cs = [c for c in r['cands'] if c['kind'] in kinds and (k is None or c['kind'] != 'nbest' or c['rank'] < k)]
        out.append(min(cs, key=lambda c: errs(ref, norm(c['text'])))['text'])
    return out


def errs(r, h):
    return sum(a != b for a, b in align(r.split(), h.split()))


def evaluate(rows, hyps, base, rare):
    refs = [norm(r['ref']) for r in rows]
    H = [norm(h) for h in hyps]; B = [norm(h) for h in base]
    st = np.array([word_stats(r, h, rare) for r, h in zip(refs, H)])
    sb = np.array([errs(r, h) for r, h in zip(refs, B)])
    n = np.array([len(r.split()) for r in refs])
    d = st[:, 0] - sb
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(rows), (4000, len(rows)))
    ci = np.percentile(100 * d[i].sum(1) / n[i].sum(1), [2.5, 97.5])
    spk = collections.defaultdict(list)
    for k, r in enumerate(rows): spk[r.get('speaker') or r['name']].append(k)
    groups = list(spk.values())
    sci = []
    for _ in range(2000):
        idx = [k for g in rng.integers(0, len(groups), len(groups)) for k in groups[g]]
        sci.append(100 * d[idx].sum() / n[idx].sum())
    better = int(np.sum(d < 0)); worse = int(np.sum(d > 0))
    return dict(wer=100 * st[:, 0].sum() / n.sum(), change=100 * d.sum() / n.sum(), ci_sent=ci.tolist(),
                ci_spk=np.percentile(sci, [2.5, 97.5]).tolist(), fbw=100 * st[:, 1].sum() / n.sum(),
                rare_recall=100 * st[:, 3].sum() / max(1, st[:, 2].sum()), n_rare=int(st[:, 2].sum()), better=better, worse=worse)


def rare_words(rows, top=20000):
    lex = lexicon()
    common = {w for w, _ in lex.uni.most_common(top)}
    return {w for r in rows for w in norm(r['ref']).split() if w not in common}


def table(rows, chosen, title):
    rare = rare_words(rows)
    base = run_method(rows, methods()['first guess'], {})
    print(f'\n{title}: {len(rows)} clips, {sum(len(norm(r["ref"]).split()) for r in rows)} words, {len(rare)} rare word types')
    print(f'{"method":42s} {"WER":>6s} {"change":>7s} {"95% (sentences)":>17s} {"95% (speakers)":>17s} {"fluent-wrong":>12s} {"rare ok":>8s} {"+/-":>7s}  settings')
    res = {}
    for name, (p, hyps) in chosen.items():
        if hyps is None: continue
        e = evaluate(rows, hyps, base, rare); res[name] = dict(e, params=p)
        print(f'{name:42s} {e["wer"]:6.2f} {e["change"]:+7.2f} [{e["ci_sent"][0]:+6.2f},{e["ci_sent"][1]:+6.2f}] '
              f'[{e["ci_spk"][0]:+6.2f},{e["ci_spk"][1]:+6.2f}] {e["fbw"]:12.2f} {e["rare_recall"]:7.1f}% {e["better"]:3d}/{e["worse"]:<3d}  {p}')
    return res


def tune(rows):
    chosen = {}
    rare = rare_words(rows)
    base = run_method(rows, methods()['first guess'], {})
    for name, spec in methods().items():
        best = None
        for p in spec[2]:
            h = run_method(rows, spec, p)
            if h is None: break
            w = sum(errs(norm(r['ref']), norm(x)) for r, x in zip(rows, h))  # fast: WER only while tuning
            if best is None or w < best[0] - 1e-9: best = (w, p, h)
        if best: chosen[name] = (best[1], best[2])
    for name, kinds, k in (('oracle: best of n-best 10', ('nbest',), 10), ('oracle: best of n-best 40', ('nbest',), None),
                           ('oracle: n-best 40 + slots + rewrites', ('nbest', 'slots', 'rewrite'), None)):
        chosen[name] = ({}, oracle(rows, kinds, k))
    return chosen


# settings chosen on the first 92 openbench dev clips (eval/r6_corrector_results.log), fixed before any other look
FIXED = {'first guess': {}, 'shipped --context (Qwen 0.5B)': {}, 'Qwen 0.5B context, weights tuned on dev': dict(x=0.7, y=-0.2),
         'LM weight, n-best 40 re-scored': dict(a=0.2), 'T5 choose (n-best 10)': dict(w=0.1), 'T5 word slots': dict(w=0.3, tau=1),
         'T5 rewrite (lip-checked)': dict(w=0.2, tau=4), 'T5 all (n-best + slots + rewrite)': dict(w=0.3, tau=4)}


REPORT = ('first guess', 'shipped --context (Qwen 0.5B)', 'T5 all (n-best + slots + rewrite)')  # one look each at report


def fixed_table(rows, title, names=None):
    M = methods(); chosen = {n: (p, run_method(rows, M[n], p)) for n, p in FIXED.items() if names is None or n in names}
    for name, kinds, k in (('oracle: best of n-best 10', ('nbest',), 10), ('oracle: best of n-best 40', ('nbest',), None),
                           ('oracle: n-best 40 + slots + rewrites', ('nbest', 'slots', 'rewrite'), None)):
        chosen[name] = ({}, oracle(rows, kinds, k))
    return table(rows, chosen, title)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dev', required=True); ap.add_argument('--test', default='')
    ap.add_argument('--json', default='')
    ap.add_argument('--dev-part', default='', help="openbench dev only: '' (all current dev clips), first, new")
    ap.add_argument('--test-part', default=''); ap.add_argument('--fixed', action='store_true', help='no tuning: FIXED settings on --dev')
    a = ap.parse_args()

    def keep(rows, split, part):
        # only clips in the benchmark's current list (ids changed once), optionally the first-130 / new-speaker part
        from eval.openbench import meta, only
        m = {c['id']: c for c in meta(split)}
        seen = set(); rows = [r for r in rows if not (r['name'] in seen or seen.add(r['name']))]  # first row per clip
        rows = [dict(r, id=r['name'], speaker=m[r['name']]['speaker']) for r in rows if r['name'] in m]
        return only(rows, part) if split == 'dev' else rows
    dev = keep([json.loads(l) for l in open(a.dev)], 'report' if 'rep' in os.path.basename(a.dev) else 'dev', a.dev_part)
    if a.fixed:
        out = dict(fixed=fixed_table(dev, f'FIXED settings on {os.path.basename(a.dev)} {a.dev_part}',
                                     REPORT if 'rep' in os.path.basename(a.dev) else None))
        if a.json: json.dump(out, open(a.json, 'w'), indent=1)
        sys.exit()
    ch = tune(dev)
    out = dict(dev=table(dev, ch, f'DEV (tuned here) {os.path.basename(a.dev)}'))
    if a.test:
        test = [json.loads(l) for l in open(a.test)]
        test = keep(test, 'report' if 'rep' in os.path.basename(a.test) else 'dev', a.test_part)
        M = methods(); chosen = {}
        for name, (p, _) in ch.items():
            if name in M: chosen[name] = (p, run_method(test, M[name], p))
        for name, kinds, k in (('oracle: best of n-best 10', ('nbest',), 10), ('oracle: best of n-best 40', ('nbest',), None),
                               ('oracle: n-best 40 + slots + rewrites', ('nbest', 'slots', 'rewrite'), None)):
            chosen[name] = ({}, oracle(test, kinds, k))
        out['test'] = table(test, chosen, f'TEST (settings from dev) {os.path.basename(a.test)}')
    if a.json: json.dump(out, open(a.json, 'w'), indent=1)
