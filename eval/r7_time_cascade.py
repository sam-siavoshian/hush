"""Round 7, idea 2 (docs/research/r7_idea_time.md): does one wrong word make further words wrong? (the "reproduction number" of an error)

  python eval/r7_time_cascade.py DEV.jsonl READINGS.jsonl CROPS_DIR COUNTS.json    # Hush's readings of the clips: {"id", "nbest": [{"text", ...}]}

For every word that Hush reads wrong one for one (it says X, the truth is Y): the true sentence once as it is and once with X in Y's place. In both, all models together (as in the app, language model 0.15)
say the most likely next piece at every later place, given the pieces before. Counted: later words with a wrong piece. The surplus, summed over the rest of the sentence, is the number of errors one error makes.
Only counts are written, no texts."""
import sys, os, json, difflib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def swaps(truth, read):
    """[(place in truth, wrong word)] where exactly one word stands for one word"""
    return [(i1, read[j1]) for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, truth, read, autojunk=False).get_opcodes() if t == 'replace' and i2 - i1 == j2 - j1 == 1]


def summary(C, draws=4000):
    """C: {clip: {"speaker", "swaps": [[wrong later words after the right word, after the wrong word], ...]}}, each a list over later words of 0/1"""
    g = {}
    for c in C.values(): g.setdefault(c['speaker'], []).extend((sum(b) - sum(a), sum(a), len(a), b[0] - a[0] if a else 0) for a, b in c['swaps'])
    k = [np.array(v, float) for v in g.values() if v]; x = np.concatenate(k); r = np.random.default_rng(0)
    d = [np.concatenate([k[i] for i in r.integers(len(k), size=len(k))])[:, 0].mean() for _ in range(draws)]
    return dict(errors=len(x), people=len(k), makes=x[:, 0].mean(), low=np.percentile(d, 2.5), high=np.percentile(d, 97.5), next_word=x[:, 3].mean(), rest_wrong=x[:, 1].sum() / x[:, 2].sum(), rest_words=x[:, 2].mean())


def main(dev, reads, crops, out):
    import torch
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from hush.rescore import SentenceScorer
    from hush.adapt import Tokenizer
    rec = Recognizer(beam=20, second_model=SECOND_MODEL, lm_weight=0.15); S = SentenceScorer(rec); tok = Tokenizer(rec.token_list); ref = {d['id']: d for d in map(json.loads, open(dev))}; C = {}

    def wrong(words, truth):
        """per word: 1 if any of its pieces is not the most likely one after the pieces of `words` before it (a swapped word counts nothing itself)"""
        t = [[int(x) for x in tok(w)] for w in words]; D = S.distributions([x for w in t for x in w]); p = sum(S.weights[k] * v for k, v in D.items() if k in S.weights).argmax(-1).tolist(); r, k = [], 0
        for w in t: r.append(int(p[k:k + len(w)] != w)); k += len(w)
        return r
    for l in open(reads):
        d = json.loads(l); c = ref.get(d['id'])
        if not c or not d['nbest']: continue
        T = c['text'].split(); sw = swaps(T, d['nbest'][0]['text'].split()); S.set_input(rec.encode(np.load(os.path.join(crops, d['id'] + '.npy')))); a = wrong(T, T); rows = []
        for i, w in sw:
            if i + 1 < len(T): rows.append([a[i + 1:], wrong(T[:i] + [w] + T[i + 1:], T)[i + 1:]])
        C[d['id']] = dict(speaker=c['speaker'], swaps=rows, right_so_far=[sum(a), len(a)])
        if len(C) % 20 == 0: print(len(C), summary(C), flush=True)
    json.dump(C, open(out, 'w')); print(summary(C))


if __name__ == '__main__': main(*sys.argv[1:])
