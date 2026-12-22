"""Which words of the first guess should be underlined? The slot posterior alone (what the app does) against the
slot posterior and the sentence confidence together. (docs/research/word_correction.md, "A better flag".)

The lead: on split B the two together reached AUC 0.91 against 0.80 for the slot posterior, but that was read after
B had been looked at. This is the test on clips nobody looked at:

    python eval/wc_flag.py --freeze   # reads splits A and B only; writes eval/wc_flag_frozen.json
    python eval/wc_flag.py --test     # reads split C (eval/wc_nbest_c.py) once, with the frozen flag

Frozen before C is read: the logistic weights on [1, slot posterior, sentence confidence] (fitted on A and B
together: B was only ever a report split for the old flag, and twice the words give steadier weights), two
thresholds, and the rule for shipping.
  * rate threshold: the combined flag underlines the same share of the first guess's words on A+B as the slot
    flag does (posterior < 0.9). Precision and recall are compared at this one.
  * keys threshold: the fewest simulated key presses of the complete word-slot flow on A+B (eval/wc_sim.py's cost
    model), over a small grid of flag rates, and over two rules for gap slots (a likely missing word): by
    posterior as today, or by the combined score. This is the threshold that would ship.
  * shipping rule: on C, the combined flag has a higher AUC with a paired 95% interval that excludes zero, a higher
    precision and recall at the rate threshold, and does not cost more simulated keys per word at the keys
    threshold (point estimate at or below zero). All four are reported whatever the outcome.
Intervals: 95% bootstrap over sentences, paired (10,000 resamples; 2,000 for AUC).
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.wc_lib import load, label_slots, nav_keys, fix_plan, boot_ratio, boot_diff
from hush import wordnet

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(HERE, 'wc_flag_frozen.json')
LOG = os.path.join(HERE, 'wc_results.log')
APP = (wordnet.METHOD, wordnet.DEPTH, wordnet.TEMPERATURE, True)
SLOT_THR = 0.9   # the app's flag: slot posterior below this


def out(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')


def auc(score, wrong):
    """Probability that a wrong word has a lower score than a right one (ties count half)."""
    from scipy.stats import rankdata
    y = np.asarray(wrong, bool); r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return 1 - (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def combined(w):
    """score(posterior, confidence): high = likely right (minus the logit of 'wrong')."""
    return lambda p, conf: -(w[0] + w[1] * p + w[2] * conf)


def fit(X, Y, steps=20000, lr=0.5):
    Z = np.c_[np.ones(len(X)), X]; w = np.zeros(Z.shape[1])
    for _ in range(steps):
        w -= lr * Z.T @ (1 / (1 + np.exp(-Z @ w)) - Y) / len(Y)
    return w


def words_of(clips):
    """Per clip: posteriors of the first guess's words, are they wrong, the sentence confidence."""
    rows = []
    for c in clips:
        net = c.net(*APP); wrong, _ = label_slots(net, c.ref)
        rows.append((np.array([s['p'] for s, w in zip(net, wrong) if w is not None]),
                     np.array([w for w in wrong if w is not None], bool), c.conf))
    return rows


def shown(c, word_flag, gap_flag):
    """What the user sees (as eval/wc_lib.shown_slots), with the flag rule passed in: word_flag(p, conf) for a word
    of the first guess, gap_flag(p, conf) for a gap. A slot with no other word is never flagged."""
    sl = []
    for s in c.net(*APP):
        alts = wordnet.alternatives(s, wordnet.MAX_ALTS, wordnet.MIN_ALT)
        f = bool(alts) and bool((word_flag if s['top'] else gap_flag)(s['p'], c.conf))
        if s['top'] or f:
            sl.append(dict(top=s['top'], alts=alts, flag=f))
    return sl


def flows(c, word_flag, gap_flag):
    """(keys of the complete word-slot flow, keys and errors left when only flagged slots are looked at)"""
    sl = shown(c, word_flag, gap_flag); fl = [s['flag'] for s in sl]
    e, k, touched = fix_plan(sl, c.ref, 'all', 'all')
    e2, k2, t2 = fix_plan(sl, c.ref, 'flag', 'flag')
    return k + nav_keys(len(sl), fl, touched), k2 + nav_keys(len(sl), fl, t2), e2


def rules(fr):
    sc = combined(fr['w'])
    slot = lambda p, conf: p < SLOT_THR
    gap = (lambda p, conf: sc(p, conf) < fr['thr_keys']) if fr['gap'] == 'combined' else slot
    return slot, sc, gap


def freeze():
    A, B = load('A'), load('B'); AB = A + B
    rows = words_of(AB)
    X = np.array([(p, r[2]) for r in rows for p in r[0]]); Y = np.concatenate([r[1] for r in rows])
    w = fit(X, Y); sc = combined(w); S = sc(X[:, 0], X[:, 1])
    rate = float((X[:, 0] < SLOT_THR).mean())
    thr_rate = float(np.quantile(S, rate))
    slot = lambda p, conf: p < SLOT_THR
    base = sum(flows(c, slot, slot)[0] for c in AB)
    grid = []
    for q in (0.15, 0.2, 0.25, rate, 0.3, 0.35, 0.4, 0.5):
        thr = float(np.quantile(S, q))
        for gap in ('posterior', 'combined'):
            wf = lambda p, conf, thr=thr: sc(p, conf) < thr
            k = sum(flows(c, wf, wf if gap == 'combined' else slot)[0] for c in AB)
            grid.append((k, q, thr, gap))
    k, q, thr, gap = min(grid)
    fr = dict(w=[float(x) for x in w], thr_rate=thr_rate, rate=rate, thr_keys=thr, rate_keys=float(q), gap=gap)
    json.dump(fr, open(FROZEN, 'w'), indent=1)
    out('\n################ a better flag: slot posterior + sentence confidence (eval/wc_flag.py --freeze) ################')
    out(f'fitted on A+B ({len(AB)} sentences, {len(Y)} words of the first guess, {Y.sum()} wrong). Nothing of split C was read.')
    out(f'  wrong-ness logit = {w[0]:+.3f} {w[1]:+.3f} * posterior {w[2]:+.3f} * confidence')
    out(f'  AUC on A+B (fitted on the same words): slot posterior {auc(X[:, 0], Y):.3f}, confidence {auc(X[:, 1], Y):.3f}, both {auc(S, Y):.3f}')
    out(f'  slot flag (posterior < {SLOT_THR}) underlines {rate * 100:.1f}% of words; rate threshold of the combined score: {thr_rate:.3f}')
    out(f'  keys of the complete word-slot flow on A+B: slot flag {base}')
    for k2, q2, t2, g2 in grid:
        out(f'     combined, flags {q2 * 100:4.1f}% of words (score < {t2:+.3f}), gaps by {g2:9s}: {k2} keys')
    out(f'  frozen: keys threshold {thr:+.3f} (flags {q * 100:.1f}% of words on A+B), gaps by {gap}: {k} keys ({(k - base) / base * 100:+.1f}%)')
    out('  shipping rule (fixed now): on C, AUC higher with an interval excluding zero, precision and recall higher at the')
    out('  rate threshold, and no more keys per word at the keys threshold.')


def test():
    fr = json.load(open(FROZEN))
    C = load('C')
    slot, sc, gap = rules(fr)
    rows = words_of(C); n = len(C)
    nw = np.array([len(c.ref) for c in C], float)
    out('\n################ a better flag, split C (eval/wc_flag.py --test) ################')
    out(f'split C = LRS3 test clips 200-299 and 500-660: {n} sentences, {int(nw.sum())} words; first guess right in '
        f'{sum(c.texts[0] == c.ref for c in C)} sentences. Frozen flag: {json.dumps(fr)}')
    P = [r[0] for r in rows]; Yc = [r[1] for r in rows]; S = [sc(r[0], r[2]) for r in rows]; Cf = [np.full(len(r[0]), r[2]) for r in rows]
    cat = np.concatenate
    out(f'words of the first guess: {len(cat(P))}, wrong {int(cat(Yc).sum())} ({cat(Yc).mean() * 100:.1f}%)')
    rng = np.random.default_rng(0); ix = rng.integers(0, n, (2000, n))
    def aucs(idx):
        y = cat([Yc[i] for i in idx])
        return [auc(cat([v[i] for i in idx]), y) for v in (P, Cf, S)]
    a0 = aucs(range(n)); bs = np.array([aucs(i) for i in ix])
    ci = lambda v: '[%.3f, %.3f]' % tuple(np.percentile(v, [2.5, 97.5]))
    out(f'AUC: slot posterior {a0[0]:.3f} {ci(bs[:, 0])}   sentence confidence {a0[1]:.3f} {ci(bs[:, 1])}   both {a0[2]:.3f} {ci(bs[:, 2])}')
    out(f'AUC, both minus slot posterior (paired): {a0[2] - a0[0]:+.3f} {ci(bs[:, 2] - bs[:, 0])};  both minus confidence: {a0[2] - a0[1]:+.3f} {ci(bs[:, 2] - bs[:, 1])}')

    def pr(flags, label):
        nf = np.array([f.sum() for f in flags], float); tp = np.array([(f & y).sum() for f, y in zip(flags, Yc)], float)
        ny = np.array([y.sum() for y in Yc], float); nn = np.array([len(y) for y in Yc], float)
        c = lambda a, b: '[%.1f, %.1f]' % tuple(boot_ratio(a, b))
        out(f'  {label:44s} flags {nf.sum() / nn.sum() * 100:4.1f}% {c(nf, nn)}  precision {tp.sum() / nf.sum() * 100:4.1f}% {c(tp, nf)}  recall {tp.sum() / ny.sum() * 100:4.1f}% {c(tp, ny)}')
        return nf, tp, ny
    def pr_diff(a, b, label):
        ix = np.random.default_rng(0).integers(0, n, (10000, n))
        dp = a[1][ix].sum(1) / np.maximum(a[0][ix].sum(1), 1e-9) - b[1][ix].sum(1) / np.maximum(b[0][ix].sum(1), 1e-9)
        dr = (a[1][ix].sum(1) - b[1][ix].sum(1)) / a[2][ix].sum(1)
        out(f'  {label}: precision {(a[1].sum() / a[0].sum() - b[1].sum() / b[0].sum()) * 100:+.1f} points [%+.1f, %+.1f]' % tuple(np.percentile(dp * 100, [2.5, 97.5]))
            + f', recall {(a[1].sum() - b[1].sum()) / a[2].sum() * 100:+.1f} points [%+.1f, %+.1f]' % tuple(np.percentile(dr * 100, [2.5, 97.5])))
    out('precision and recall (words of the first guess):')
    s0 = pr([p < SLOT_THR for p in P], f'slot posterior < {SLOT_THR} (the app)')
    s1 = pr([s < fr['thr_rate'] for s in S], 'combined, rate threshold')
    s2 = pr([s < fr['thr_keys'] for s in S], 'combined, keys threshold')
    pr_diff(s1, s0, 'combined at the rate threshold minus slot flag (paired)')
    pr_diff(s2, s0, 'combined at the keys threshold minus slot flag (paired)')

    out('simulated user (eval/wc_sim.py cost model):')
    wf = lambda p, conf: sc(p, conf) < fr['thr_keys']
    r0 = np.array([flows(c, slot, slot) for c in C], float); r1 = np.array([flows(c, wf, gap) for c in C], float)
    for name, r in (('slot flag (the app)', r0), ('combined flag, keys threshold', r1)):
        lo, hi = boot_ratio(r[:, 0], nw, scale=1.0); ok = np.maximum(nw - r[:, 2], 0)
        l2, h2 = boot_ratio(r[:, 1], ok, scale=1.0); el, eh = boot_ratio(r[:, 2], nw)
        out(f'  {name:32s} complete: {int(r[:, 0].sum())} keys, {r[:, 0].sum() / nw.sum():.3f} per word [{lo:.3f}, {hi:.3f}]'
            f'   flagged slots only: {int(r[:, 1].sum())} keys, {r[:, 1].sum() / ok.sum():.3f} per correct word [{l2:.3f}, {h2:.3f}], errors left {r[:, 2].sum() / nw.sum() * 100:.1f}% [{el:.1f}, {eh:.1f}]')
    d = boot_diff(r1[:, 0], r0[:, 0], nw, scale=1.0)
    out(f'  complete flow, combined minus slot (keys per word, paired): {(r1[:, 0].sum() - r0[:, 0].sum()) / nw.sum():+.4f} [{d[0]:+.4f}, {d[1]:+.4f}]')
    d = boot_diff(r1[:, 2], r0[:, 2], nw); d2 = boot_diff(r1[:, 1], r0[:, 1], nw, scale=1.0)
    out(f'  flagged slots only, combined minus slot (paired): errors left {(r1[:, 2].sum() - r0[:, 2].sum()) / nw.sum() * 100:+.2f} points [{d[0]:+.2f}, {d[1]:+.2f}],'
        f' keys per reference word {(r1[:, 1].sum() - r0[:, 1].sum()) / nw.sum():+.4f} [{d2[0]:+.4f}, {d2[1]:+.4f}]')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--freeze', action='store_true'); ap.add_argument('--test', action='store_true')
    a = ap.parse_args()
    if a.freeze: freeze()
    if a.test: test()
