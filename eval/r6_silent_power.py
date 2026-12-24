"""Power of the study: how many sentences does one person have to say each way?
Paired differences need the take-to-take noise of one person saying one sentence again. Taken from CREMA-D (16 people x 12
sentences x 6 takes, r6_silent_cremad.py): moods differ between takes, so real repeats are if anything less noisy.
Two scores: share of words wrong, and loss of the true sentence per word piece.   python eval/r6_silent_power.py"""
import json, itertools, numpy as np
R = json.load(open('/home/user/data/cremad/scores.json')); rng = np.random.default_rng(0)
by = {}
for r in R: by.setdefault((r['actor'], r['sent']), []).append(r)
print(len(R), 'takes,', len({r['actor'] for r in R}), 'people; WER', round(100 * sum(r['err'] for r in R) / sum(r['words'] for r in R), 1))
E = np.array([r['err'] / r['words'] for r in R]); L = np.array([r['loss'] for r in R])
# within person+sentence SD of the difference of two takes
for name, f in (('words wrong (share)', lambda r: r['err'] / r['words']), ('loss per piece', lambda r: r['loss'])):
    d = [f(a) - f(b) for v in by.values() for a, b in itertools.combinations(v, 2)]; print(f'SD of the difference between two takes, {name}: {np.std(d):.3f}')
# how much loss is one point of WER? slope across people (person means)
P = sorted({r['actor'] for r in R}); pe = [np.mean([r['err'] / r['words'] for r in R if r['actor'] == p]) for p in P]; pl = [np.mean([r['loss'] for r in R if r['actor'] == p]) for p in P]
b = np.polyfit(pl, pe, 1); print(f'across people: +1.0 loss = {100 * b[0]:+.0f} points of WER, r = {np.corrcoef(pl, pe)[0, 1]:.2f}; within person and sentence r = '
      f'{np.corrcoef(np.concatenate([[f["loss"] - np.mean([q["loss"] for q in v]) for f in v] for v in by.values()]), np.concatenate([[(f["err"] - np.mean([q["err"] for q in v])) / f["words"] for f in v] for v in by.values()]))[0, 1]:.2f}')
sde = np.std([a['err'] / a['words'] - c['err'] / c['words'] for v in by.values() for a, c in itertools.combinations(v, 2)]); sdl = np.std([a['loss'] - c['loss'] for v in by.values() for a, c in itertools.combinations(v, 2)])
from scipy import stats


def power(delta, sd, n):   # paired t-test, two-sided 5%
    nc = delta / (sd / n ** .5); t = stats.t.ppf(.975, n - 1); return 1 - stats.nct.cdf(t, n - 1, nc) + stats.nct.cdf(-t, n - 1, nc)


print('power (paired t, 5%), by sentences per way; true change in points of WER, the loss change that goes with it')
for n in (6, 9, 12, 16, 20, 30, 40):
    print(f'  {n:>3} sentences: ' + '  '.join(f'{d:>2} pts: WER {power(d / 100, sde, n):.0%} loss {power(d / 100 / b[0], sdl, n):.0%}' for d in (10, 15, 20, 30, 50)))
# aloud level alone: half-width of the 95% interval, sentences resampled over sentences of one person
for n in (6, 12, 20, 30): print(f'  aloud WER alone, {n} sentences: 95% interval about +-{100 * 1.96 * np.mean([np.std([r["err"] / r["words"] for r in R if r["actor"] == p]) for p in P]) / n ** .5:.0f} points')
order = sorted(range(len(P)), key=lambda i: pe[i])
for name, idx in (('best-read half', order[:len(P) // 2]), ('worst-read half', order[len(P) // 2:]), ('worst-read quarter', order[-(len(P) // 4):])):
    q = {P[i] for i in idx}; v = [v for (p, s), v in by.items() if p in q]; de = [a['err'] / a['words'] - c['err'] / c['words'] for x in v for a, c in itertools.combinations(x, 2)]; dl = [a['loss'] - c['loss'] for x in v for a, c in itertools.combinations(x, 2)]
    print(f'{name}: WER {100 * np.mean([pe[i] for i in idx]):.0f}%, SD of take difference WER {np.std(de):.2f}, loss {np.std(dl):.2f}; 16 sentences, 80% power at {2.98 * np.std(de) / 4 * 100:.0f} points by WER, {2.98 * np.std(dl) / 4 * b[0] * 100:.0f} by loss')
