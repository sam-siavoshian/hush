"""Round 7 (docs/research/r7_idea_time.md): when is a word settled? By its own frames, by later frames, or by later words?

  python eval/r7_time_settle.py DEV.jsonl TIMES.jsonl CROPS_DIR COUNTS.json      # TIMES as in r7_time_leak.py

One word per clip, by lot, never one of the last three. Both of Hush's models and its language model (0.15), all words before it given true. Bits = -log2 p(true word | its first words, video up to the word's end + t),
for t = 0, 0.2, 0.4, 0.8 s and the whole video. Then, with the whole video: 20 rivals (the likeliest whole-word pieces at that place) and the true word, once judged up to that word, once with the true rest of the sentence behind it.
Only numbers are written, no texts."""
import sys, os, json, random, difflib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WAIT = (0, .2, .4, .8, None)


def summary(C, draws=2000):
    g = {}
    for c in C.values(): g.setdefault(c['speaker'], []).append(c['wait'] + [c['before'], c['after'], c['right_before'], c['right_after']])
    k = [np.array(v) for v in g.values()]; r = np.random.default_rng(0); A = np.concatenate(k); d = np.array([np.concatenate([k[i] for i in r.integers(len(k), size=len(k))]).mean(0) for _ in range(draws)]); n = len(WAIT)
    ci = lambda f: '%+.2f (%+.2f to %+.2f)' % (f(A.mean(0)), *np.percentile([f(x) for x in d], [2.5, 97.5]))
    return '\n'.join([f'{len(A)} words, {len(k)} people; mean bits still missing, waiting ' + ', '.join(f'{"all" if t is None else t}: {x:.2f}' for t, x in zip(WAIT, A.mean(0)))]
                     + [f'  gain of waiting from {WAIT[i]} s to the end: {ci(lambda m: m[i] - m[n - 1])}' for i in range(n - 1)]
                     + [f'  among 21 candidates, whole video: bits missing before the later words {A[:, n].mean():.2f}, with them {A[:, n + 1].mean():.2f}, gain {ci(lambda m: m[n] - m[n + 1])}',
                        f'  true word first: {A[:, n + 2].mean():.1%} before, {A[:, n + 3].mean():.1%} with the later words, {ci(lambda m: 100 * (m[n + 3] - m[n + 2]))} points'])


def main(dev, times, crops, out):
    import torch
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from hush.rescore import SentenceScorer
    from hush.adapt import Tokenizer
    rec = Recognizer(beam=20, second_model=SECOND_MODEL, lm_weight=0.15); S = SentenceScorer(rec); tok = Tokenizer(rec.token_list); rnd = random.Random(0); C = {}; W = {k: S.weights[k] for k in ('d1', 'd2', 'lm')}
    whole = torch.tensor([p.startswith('\u2581') and len(p) > 1 for p in rec.token_list])   # pieces that start a word
    def step(toks, a, b):
        """log2 p of the pieces a..b of toks, all models added up and made to sum to one at each place (end of sentence left out: a cut video always looks like the end)"""
        D = S.distributions(toks[:b]); lp = sum(w * D[k] for k, w in W.items()); lp[:, S.eos] = -1e9; lp = lp.log_softmax(-1) / np.log(2); return sum(float(lp[i, toks[i]]) for i in range(a, b)), lp[a]
    for c in map(json.loads, open(times)):
        T = c['text'].split(); h = [w[0] for w in c['w']]; at = {}
        for a, b, n in difflib.SequenceMatcher(None, T, h, autojunk=False).get_matching_blocks(): at.update({a + k: b + k for k in range(n)})
        ok = [i for i in range(1, len(T) - 3) if i in at]
        if not ok: continue
        i = rnd.choice(ok); t = [[int(x) for x in tok(w)] for w in T]; a = sum(map(len, t[:i])); b = a + len(t[i]); x = [p for w in t for p in w]; v = np.load(os.path.join(crops, c['id'] + '.npy')); miss = []
        for s in WAIT:
            S.set_input(rec.encode(v if s is None else v[:max(12, int(round(25 * (c['w'][at[i]][2] + s))))])); g, d = step(x, a, b); miss.append(-g)
        riv = [int(p) for p in torch.where(whole, d, -1e9).topk(21).indices if [int(p)] != t[i]][:20]; cand = [t[i]] + [[p] for p in riv]
        full = np.array([sum(W[k] * r[k].sum() for k in W) for r in S.score([x[:a] + q + x[b:] for q in cand])]) / np.log(2); pre = np.array([-miss[-1]] + [float(d[p]) for p in riv]); z = lambda y: float(np.logaddexp2.reduce(y) - y[0])
        C[c['id']] = dict(speaker=c['speaker'], wait=miss, before=z(pre), after=z(full), right_before=int(pre.argmax() == 0), right_after=int(full.argmax() == 0))
        if len(C) % 20 == 0: print(summary(C), flush=True)
    json.dump(C, open(out, 'w')); print(summary(C))


if __name__ == '__main__': main(*sys.argv[1:])
