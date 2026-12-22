"""Word-level confusion networks from the app's n-best list: how many of the right words do they hold, and does a
low slot posterior pick out the wrong words? (docs/research/word_correction.md, plan.md H4, part 1.)

Lists: /home/user/data/mbr/nbest_{0,300}_200.jsonl (LRS3 test, both models voting, beam 20, from eval/mbr_nbest.py).
The alignment method, list depth and temperature are chosen on split A (lowest error with 3 words per slot); split B
is reported once, with 95% bootstrap intervals over sentences (10,000 resamples; paired for differences).

    python eval/wc_eval.py            # prints and appends to eval/wc_results.log
"""
import sys, os, time, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.wc_lib import load, edits, slot_oracle, label_slots, boot_ratio, boot_diff
from hush import wordnet

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wc_results.log')
KS = (1, 2, 3, 5, 99)
APP = (wordnet.METHOD, wordnet.DEPTH, wordnet.TEMPERATURE, True)
THR = (0.5, 0.8, 0.9, 0.95, 0.99)


def out(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')


def auc(p, wrong):
    """Probability that a wrong word has a lower posterior than a right one (ties count half)."""
    p = np.asarray(p); y = np.asarray(wrong, bool)
    order = np.argsort(p, kind='stable'); ranks = np.empty(len(p)); sp = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sp[j + 1] == sp[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1, n0 = y.sum(), (~y).sum()
    return 1 - (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def sent_oracle(c, n):
    return min(edits(t, c.ref) for t in c.texts[:n])


def word_slots(clips, cfg):
    """Per clip: (posterior of the first guess's word, is it wrong) for every word of the first guess."""
    rows = []
    for c in clips:
        net = c.net(*cfg); wrong, missed = label_slots(net, c.ref)
        rows.append(([s['p'] for s, w in zip(net, wrong) if w is not None], [w for w in wrong if w is not None], net, missed))
    return rows


def main():
    A, B = load('A'), load('B')
    nwA = np.array([len(c.ref) for c in A]); nwB = np.array([len(c.ref) for c in B])
    out('\n################ word-level confusion networks: oracles and calibration (eval/wc_eval.py) ################')
    out(f'split A = clips 0-199 ({len(A)} sentences, {nwA.sum()} words): tuning only.  split B = clips 300-499 ({len(B)} sentences, {nwB.sum()} words): reported.')
    out('list: the fused two-model beam-20 search, best first, one entry per text (the app keeps the first 10 of about 70).')
    out('"k words per slot" = the first guess\'s word and its k-1 most probable other words; a gap slot\'s first-guess word is "no word".')

    out('\n-- 1. sentence-level references, split B (word error %, 95% interval) --')
    e1 = np.array([edits(c.texts[0], c.ref) for c in B])
    sent = {}
    for n, name in ((1, 'first guess'), (3, 'best of top 3 sentences'), (4, 'best of first guess + alternatives 1-3 (what the keys offer today)'),
                    (10, 'best of top 10 sentences'), (20, 'best of top 20'), (10**6, 'best of the whole list')):
        e = np.array([sent_oracle(c, n) for c in B]); sent[n] = e
        lo, hi = boot_ratio(e, nwB)
        eA = sum(sent_oracle(c, n) for c in A) / nwA.sum() * 100
        out(f'{name:68s} A {eA:5.2f}   B {e.sum() / nwB.sum() * 100:5.2f}  [{lo:.2f}, {hi:.2f}]')

    out('\n-- 2. slot oracle on A: word error % with 3 words per slot (2 words; all words), by method, list depth, temperature --')
    grid = []
    for method, similar, depth in itertools.product(('pivot', 'rover'), (True, False), (10, 20, 40, 0)):
        cells = []
        for T in (0.5, 1.0, 1.5, 2.0, 3.0):
            cfg = (method, depth, T, similar)
            o = {k: sum(slot_oracle(c.net(*cfg), c.ref, k) for c in A) for k in (2, 3, 99)}
            grid.append((o[3], depth or 10**6, abs(T - 1), cfg, o))
            cells.append(f'T={T}: {o[3] / nwA.sum() * 100:.2f} ({o[2] / nwA.sum() * 100:.2f}; {o[99] / nwA.sum() * 100:.2f})')
        nslots = np.mean([len(c.net(method, depth, 1.0, similar)) for c in A])
        out(f'  {method:5s} {"look-alike cost" if similar else "plain cost     "} depth {depth or "all":>3}  ' + '  '.join(cells) + f'   slots/sentence {nslots:.1f}')
    best = min(grid, key=lambda g: g[:3])[3]
    out(f'chosen on A: method={best[0]}, depth={best[1] or "all"}, T={best[2]}, look-alike cost={best[3]}')

    out('\n-- 3. slot oracle on B (word error %, 95% interval; change against the sentence oracles, paired) --')
    def report(cfg, label):
        out(f'{label}: method={cfg[0]}, depth={cfg[1] or "all"}, T={cfg[2]}, look-alike cost={cfg[3]}')
        for k in KS:
            e = np.array([slot_oracle(c.net(*cfg), c.ref, k) for c in B])
            lo, hi = boot_ratio(e, nwB)
            s = f'   {("all" if k == 99 else k)!s:>3} words per slot   {e.sum() / nwB.sum() * 100:5.2f}  [{lo:.2f}, {hi:.2f}]'
            for n, nm in ((1, 'first guess'), (4, 'today\'s keys'), (3, 'sentence top 3'), (10, 'sentence top 10')):
                d = boot_diff(e, sent[n], nwB)
                s += f'   vs {nm} {(e.sum() - sent[n].sum()) / nwB.sum() * 100:+.2f} [{d[0]:+.2f}, {d[1]:+.2f}]'
            out(s)
    report(best, 'tuned on A')
    report(APP, 'the app\'s settings (chosen on A for the fewest simulated keys, eval/wc_sim.py)')
    for m in ('pivot', 'rover'):
        report((m, 10, 1.0, True), 'fixed, not tuned (the list the app has today)')

    out('\n-- 4. does a low posterior pick out the wrong words? (words of the first guess; wrong = substituted or extra) --')
    for cfg, label in ((best, 'tuned on A'), (APP, 'the app\'s settings'), (('pivot', 10, 1.0, True), 'fixed: pivot, depth 10, T=1'), (('rover', 10, 1.0, True), 'fixed: rover, depth 10, T=1')):
        out(f'{label}: method={cfg[0]}, depth={cfg[1] or "all"}, T={cfg[2]}')
        for name, clips, nw in (('A', A, nwA), ('B', B, nwB)):
            rows = word_slots(clips, cfg)
            P = np.concatenate([r[0] for r in rows]); Y = np.concatenate([r[1] for r in rows]).astype(bool)
            nmiss = sum(len(r[3]) for r in rows)
            out(f'  split {name}: {len(P)} words, {Y.sum()} wrong ({Y.mean() * 100:.1f}%), plus {nmiss} reference words left out; AUC {auc(P, Y):.3f}')
            for th in THR:
                fl = [np.asarray(r[0]) < th for r in rows]; yy = [np.asarray(r[1], bool) for r in rows]
                nf = np.array([f.sum() for f in fl]); tp = np.array([(f & y).sum() for f, y in zip(fl, yy)])
                ny = np.array([y.sum() for y in yy]); n = np.array([len(y) for y in yy])
                ci = lambda a, b: '[%.0f, %.0f]' % tuple(boot_ratio(a, b)) if name == 'B' else ''
                # reference words left out: is there a flagged gap slot at that place, and does it offer the word (top 3)?
                gap_f = gap_w = 0
                for r in rows:
                    pos, at = 0, {}
                    for s in r[2]:
                        if s['top']: pos += 1
                        elif wordnet.flagged(s, th): at.setdefault(pos, []).append(s)
                    for p, w in r[3]:
                        if p in at:
                            gap_f += 1; gap_w += any(w in wordnet.alternatives(s, 3) for s in at[p])
                out(f'     flag below {th:<4}: flags {nf.sum() / n.sum() * 100:4.1f}% of words {ci(nf, n)}  precision {tp.sum() / max(nf.sum(), 1) * 100:4.1f}% {ci(tp, nf)}'
                    f'  recall {tp.sum() / ny.sum() * 100:4.1f}% {ci(tp, ny)}   left-out words with a flagged gap there {gap_f}/{nmiss}, word offered {gap_w}/{nmiss}')
    # the sentence-level confidence the app has today, given to every word of the sentence, alone and with the slot posterior
    out('\n-- 4b. the sentence confidence (hush/quality.py) as a word flag, and both together (settings: the app\'s) --')
    def feats(clips):
        X, Y = [], []
        for c in clips:
            net = c.net(*APP); wrong, _ = label_slots(net, c.ref)
            for s, w in zip(net, wrong):
                if w is not None: X.append((s['p'], c.conf)); Y.append(w)
        return np.array(X), np.array(Y, bool)
    XA, YA = feats(A); XB, YB = feats(B)
    def fit(X, Y, steps=3000, lr=0.5):   # logistic regression on [1, posterior, confidence], fitted on A
        Z = np.c_[np.ones(len(X)), X]; w = np.zeros(Z.shape[1])
        for _ in range(steps):
            w -= lr * Z.T @ (1 / (1 + np.exp(-Z @ w)) - Y) / len(Y)
        return w
    w = fit(XA, YA)
    score = lambda X: -(np.c_[np.ones(len(X)), X] @ w)   # high = likely right, like the posterior
    out(f'  AUC, slot posterior alone:       A {auc(XA[:, 0], YA):.3f}   B {auc(XB[:, 0], YB):.3f}')
    out(f'  AUC, sentence confidence alone:  A {auc(XA[:, 1], YA):.3f}   B {auc(XB[:, 1], YB):.3f}')
    out(f'  AUC, both (logistic, fit on A):  A {auc(score(XA), YA):.3f}   B {auc(score(XB), YB):.3f}')
    for share in (0.2, 0.35):
        row = f'  flagging the {share * 100:.0f}% least sure words of B:'
        for name, v in (('slot posterior', XB[:, 0]), ('sentence confidence', XB[:, 1]), ('both', score(XB))):
            f = v <= np.quantile(v, share)
            row += f'  {name}: precision {YB[f].mean() * 100:.0f}% recall {f[YB].mean() * 100:.0f}% (flags {f.mean() * 100:.0f}%)'
        out(row)

    out('\n-- 5. time to build one network (plain Python, one thread) --')
    for depth in (10, 20, 0):
        for m in ('pivot', 'rover'):
            ts = []
            for c in B:
                t = time.perf_counter(); wordnet.build(c.texts, c.scores, method=m, depth=depth or 10**6); ts.append((time.perf_counter() - t) * 1000)
            out(f'  {m:5s} depth {depth or "all":>3}: median {np.median(ts):.2f} ms, 95th percentile {np.percentile(ts, 95):.2f} ms, max {max(ts):.2f} ms')


if __name__ == '__main__':
    main()
