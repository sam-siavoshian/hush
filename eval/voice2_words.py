"""Word-level confidence of Whisper's labels: can the wrong words be told from the right ones, and what is left
when the unsure ones are taken out of the loss?

Each written word gets a score from its tokens' log-probabilities (eval/voice2_asr.py). The label words are compared
with the true text (edit alignment), which gives: how well the score ranks wrong words (AUC), and for a threshold the
share of words flagged, the share of the wrong words caught, and the share of flagged words that were right.
  python eval/voice2_words.py                       # the table, tune and test speakers apart (--log to keep it)
  python eval/voice2_words.py --write 0.5 --name m150   # labels/{actor}_m150.json: words with probability under 0.5 marked unsure
The threshold is chosen on the tune speakers only.
"""
import argparse
from voice2_lib import *
import selfadapt_lib as S

ap = argparse.ArgumentParser(); ap.add_argument('--model', default='base.en'); ap.add_argument('--write', type=float, default=0)
ap.add_argument('--name', default='m150'); ap.add_argument('--tune-only', action='store_true'); ap.add_argument('--score', default='min'); ap.add_argument('--log', action='store_true')
a = ap.parse_args()
T = truth()


def label_words(rec, score):
    """[(label word, probability)] in the order of norm(text). A written word can become none or several label words
    ("well-known"); each takes the written word's score."""
    out = []
    for w, lps in rec['words']:
        p = float(np.exp({'min': min(lps), 'mean': float(np.mean(lps)), 'sum': sum(lps), 'first': lps[0]}[score]))
        out += [(x, p) for x in norm(w).split()]
    return out


def actor_rows(actor, score):
    """[(clip, [label words], [probabilities], [word is right])]"""
    A2 = json.load(open(f'{V2}/asr/{actor}_{a.model}.json')); rows = []
    for k in split(actor)['voiced'][:150]:
        lw = label_words(A2[k], score); text = ' '.join(w for w, _ in lw)
        assert text == norm(A2[k]['text']), (text, norm(A2[k]['text']))
        ok, _ = S.edit_ops(T[k], text)
        rows.append((k, [w for w, _ in lw], [p for _, p in lw], ok))
    return rows


def auc(p, ok):
    p, ok = np.array(p), np.array(ok, bool)
    if ok.all() or not ok.any():
        return float('nan')
    r = np.argsort(np.argsort(p)) + 1.0   # ties are rare enough to ignore
    return float((r[ok].sum() - ok.sum() * (ok.sum() + 1) / 2) / (ok.sum() * (~ok).sum()))


if not a.write:
    for score in ('min', 'mean', 'sum', 'first'):
        for name, acs in (('tune', TUNE), ('test', TEST))[:1 if a.tune_only else 2]:
            p, ok = [], []
            for ac in acs:
                for _, _, ps, oks in actor_rows(ac, score):
                    p += ps; ok += oks
            p, ok = np.array(p), np.array(ok, bool)
            line = f'{a.model} {score:>5} {name}: {len(p)} label words, {100 * (1 - ok.mean()):.1f}% wrong, AUC {auc(p, ok):.3f}'
            res = {}
            for th in (0.3, 0.5, 0.7, 0.9):
                f = p < th
                res[th] = dict(flagged=round(float(f.mean()), 3), wrong_caught=round(float((f & ~ok).sum() / max(1, (~ok).sum())), 3),
                               flagged_but_right=round(float((f & ok).sum() / max(1, f.sum())), 3), wrong_left=round(float((~f & ~ok).sum() / max(1, (~f).sum())), 3))
                line += f' | p<{th}: {100 * res[th]["flagged"]:.0f}% flagged, catches {100 * res[th]["wrong_caught"]:.0f}% of wrong, {100 * res[th]["flagged_but_right"]:.0f}% of flagged were right, {100 * res[th]["wrong_left"]:.1f}% wrong left'
            print(line)
            if a.log:
                log2(step='word_conf', model=a.model, score=score, speakers=name, words=len(p), wrong=round(float(1 - ok.mean()), 4), auc=round(auc(p, ok), 3), thresholds=res)
else:
    for ac in ACTORS:
        lab, n, f, wl = {}, 0, 0, 0
        w150 = json.load(open(f'{V}/labels/{ac}_w150.json'))
        for k, words, ps, oks in actor_rows(ac, a.score):
            assert ' '.join(words) == w150[k], k   # the same text the first study trained on
            lab[k] = dict(text=' '.join(words), unsure=[int(p < a.write) for p in ps])
            n += len(words); f += sum(lab[k]['unsure']); wl += sum(1 for p, o in zip(ps, oks) if p >= a.write and not o)
        json.dump(lab, open(f'{V2}/labels/{ac}_{a.name}.json', 'w'))
        log2(step='word_mask', actor=ac, name=a.name, model=a.model, score=a.score, threshold=a.write, words=n, unsure=f, wrong_words_kept=wl)
