"""Round 7, idea 3 (docs/research/r7_idea_time.md): what is one bit from the speaker worth, asked for where the reader doubts?

  python eval/r7_time_ask.py DEV.jsonl READINGS.jsonl      # Hush's readings of the clips: {"id", "speaker"}, {"id", "nbest": [{"text", "score"}]}

After reading, the reader may ask up to B yes/no questions "did you say the word W?" (answered truthfully from the true text). Which W: the one that lowers the expected number of wrong words in its own list most
(ask), the one nearest to an even chance (half),
or any word still in doubt by lot (lot). Sentences that disagree with the answer lose their weight times 100. Then the best sentence of the list is taken. Nothing is tuned: weights are the search's own scores."""
import sys, os, json, math, random, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hush.trainer import word_errors


def risk(w, D): return min((w[:, None] * D).sum(0)) if len(w) else 0.0


def play(H, w, D, truth, B, how, rnd):
    """-> list of the chosen sentence after 0..B questions, and how many were asked"""
    w = w / w.sum(); out = [int((w[:, None] * D).sum(0).argmin())]; words = sorted({x for h in H for x in h}); has = {x: np.array([x in h for h in H]) for x in words}; asked = 0
    for _ in range(B):
        open_ = [x for x in words if 0.02 < w[has[x]].sum() < 0.98]
        if open_:
            x = rnd.choice(open_) if how == 'lot' else min(open_, key=lambda x: (abs(w[has[x]].sum() - .5),) if how == 'half' else (sum(risk(w * m, D) for m in (has[x], ~has[x])),)); asked += 1
            w = w * np.where(has[x] == (x in truth), 1, .01); w /= w.sum(); words.remove(x)
        out.append(int((w[:, None] * D).sum(0).argmin()))
    return out, asked


def main(dev, reads, B=6, draws=2000):
    ref = {d['id']: d for d in map(json.loads, open(dev))}; R = {}; n = {}; asked = collections.Counter(); best = 0; words = 0; inlist = 0; rnd = random.Random(0)
    for d in map(json.loads, open(reads)):
        if d['id'] not in ref or not d['nbest']: continue
        c = ref[d['id']]; T = c['text'].split(); H = [x['text'].split() for x in d['nbest']]; s = np.array([x['score'] for x in d['nbest']]); w = np.exp(s - s.max()); D = np.array([[word_errors(' '.join(a), ' '.join(b)) for b in H] for a in H], float)
        e = [word_errors(c['text'], ' '.join(h)) for h in H]; best += min(e); words += len(T); inlist += T in H
        for how in ('ask', 'half', 'lot'):
            pick, k = play(H, w, D, set(T), B, how, rnd); asked[how] += k; R.setdefault(how, {}).setdefault(c['speaker'], []).append([len(T)] + [e[i] for i in pick])
        R.setdefault('first', {}).setdefault(c['speaker'], []).append([len(T)] + [e[0]] * (B + 1))
    print(f'{words} words, {sum(len(v) for v in R["ask"].values())} clips; the true sentence is in the list for {inlist}; best sentence of each list {best / words:.1%}; first sentence {sum(x[1] for v in R["first"].values() for x in v) / words:.1%}')
    r = np.random.default_rng(0); sp = sorted(R['ask']); ix = r.integers(len(sp), size=(draws, len(sp)))
    for how in ('ask', 'half', 'lot'):
        A = np.array([np.sum(R[how][s], 0) for s in sp], float); t = A.sum(0); b = A[ix].sum(1); d = (b[:, 2:] - b[:, 1:2]) / b[:, :1]
        print(f'  {how}: wrong after 0..{B} questions ' + ' '.join(f'{100 * x / t[0]:.1f}' for x in t[1:]) + f' %; asked {asked[how]} in all; change after {B}: {100 * (t[-1] - t[1]) / t[0]:+.1f} ({100 * np.percentile(d[:, -1], 2.5):+.1f} to {100 * np.percentile(d[:, -1], 97.5):+.1f})')


if __name__ == '__main__': main(*sys.argv[1:3])
