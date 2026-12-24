"""Round 7 (docs/research/r7_idea_time.md): does a reader have a tipping point, beyond which its own errors feed on each other?

  python eval/r7_time_tipping.py DEV.jsonl READINGS.jsonl CROPS_DIR COUNTS.json

At every word where Hush's reading and the truth line up: is the first piece of the true word the most likely one, once after the true words before it, once after Hush's own words before it? The same place, the same
video; only the past differs. The difference is shown against the share of wrong words among the last five of Hush's words. A reader whose error rate after a share e of errors is f(e) settles where f(e) = e;
two such places (slope over 1 between them) would be a tipping point. Only numbers are written, no texts."""
import sys, os, json, difflib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def places(T, H):
    """[(i, j, share of wrong words among the last five of H before j)]: word i of the truth stands at word j of the reading"""
    ok = [False] * len(H); pair = []
    for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, T, H, autojunk=False).get_opcodes():
        if t == 'equal' or t == 'replace' and i2 - i1 == j2 - j1: pair += [(i1 + k, j1 + k) for k in range(i2 - i1)]
        if t == 'equal': ok[j1:j2] = [True] * (j2 - j1)
    return [(i, j, 1 - np.mean(ok[max(0, j - 5):j]), j >= 1 and not ok[j - 1]) for i, j in pair if j >= 3 and i >= 3]


def summary(C, draws=2000):
    g = {}
    for c in C.values(): g.setdefault(c['speaker'], []).extend(c['rows'])
    k = [np.array(v, float) for v in g.values() if v]; r = np.random.default_rng(0); A = np.concatenate(k); boots = [np.concatenate([k[i] for i in r.integers(len(k), size=len(k))]) for _ in range(draws)]; out = [f'{len(A)} places, {len(k)} people: wrong after the true past {A[:, 1].mean():.1%}, after its own {A[:, 2].mean():.1%}']
    for lo, hi in ((0, 0), (.01, .25), (.26, .45), (.46, .65), (.66, 1)):
        f = lambda B: (B[:, 0] >= lo) & (B[:, 0] <= hi); m = f(A)
        if m.sum() < 10: continue
        d = [100 * (b[f(b), 2] - b[f(b), 1]).mean() for b in boots if f(b).any()]
        out.append(f'  share of its last five words wrong {lo:.0%} to {hi:.0%}: {m.sum()} places; wrong {A[m, 1].mean():.1%} after the true past, {A[m, 2].mean():.1%} after its own, {100 * (A[m, 2] - A[m, 1]).mean():+.1f} points ({np.percentile(d, 2.5):+.1f} to {np.percentile(d, 97.5):+.1f})')
    s = lambda B: np.polyfit(B[:, 0], B[:, 2] - B[:, 1], 1)[0]; d = [s(b) for b in boots]
    return '\n'.join(out + [f'  slope: one more share of errors in the past adds {s(A):+.2f} to the error rate ({np.percentile(d, 2.5):+.2f} to {np.percentile(d, 97.5):+.2f}); a tipping point needs over 1'])


def main(dev, reads, crops, out):
    import torch
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from hush.rescore import SentenceScorer
    from hush.adapt import Tokenizer
    rec = Recognizer(beam=20, second_model=SECOND_MODEL, lm_weight=0.15); S = SentenceScorer(rec); tok = Tokenizer(rec.token_list); ref = {d['id']: d for d in map(json.loads, open(dev))}; C = {}
    def firsts(words):
        """the most likely piece at the start of every word, after the words before it"""
        t = [[int(x) for x in tok(w)] for w in words]; D = S.distributions([x for w in t for x in w]); p = sum(S.weights[k] * v for k, v in D.items() if k in S.weights).argmax(-1).tolist(); n = np.cumsum([0] + [len(w) for w in t]); return [p[k] for k in n[:-1]], [w[0] for w in t]
    for d in map(json.loads, open(reads)):
        c = ref.get(d['id'])
        if not c or not d['nbest']: continue
        T, H = c['text'].split(), d['nbest'][0]['text'].split(); P = places(T, H)
        if not P: continue
        S.set_input(rec.encode(np.load(os.path.join(crops, d['id'] + '.npy')))); (a, true), (b, _) = firsts(T), firsts(H)
        C[d['id']] = dict(speaker=c['speaker'], rows=[[e, int(a[i] != true[i]), int(b[j] != true[i]), int(last)] for i, j, e, last in P])
        if len(C) % 60 == 0: print(summary(C), flush=True)
    json.dump(C, open(out, 'w')); print(summary(C))


if __name__ == '__main__': main(*sys.argv[1:])
