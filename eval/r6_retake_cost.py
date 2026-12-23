"""What does fixing a wrong first guess cost: with today's keys, or by mouthing it again? Seconds and key presses to a
perfect sentence. python eval/r6_retake_cost.py lombard [--half report] [--key 0.2]

The user, the keys and the word slots are those of eval/wc_sim.py (sees every error, never mistypes, reads for free);
settings frozen there (pivot, 40 candidates, temperature 1.5, flag below 0.9). Added here:
  a key press takes KEY seconds (0.2 = 60 words per minute; also shown: 0.12, 0.3, 0.5)
  whole sentence again   1 key, the length of t1's video, POST s after the key is let go, the measured search time on
                         one CPU thread; then the remaining errors are fixed by keys from the joint list
  phrase again           the keys that select its first and last word (counted like wc_sim's moves), 1 key, the same times
The user decides from what they see: 'when dear' = repeats only if the keys would cost more than the repeat's own time.
"""
import argparse
from r6_retake_lib import *
from r6_retake_stats import load
from eval.wc_sim import slots_flow, today
from eval.wc_lib import Clip, shown_slots, nav_keys, chars

CFG, POST = ('pivot', 40, 1.5, 0.9, 0.0), 0.23


def keys(ref, nbest):
    """Fewest key presses to a perfect sentence, with the app's own ways of fixing."""
    c = Clip.__new__(Clip); c.ref = ref.split(); c.texts = [h[0].split() for h in nbest if h[0]] or [[]]; c.scores = [h[1] for h in nbest if h[0]] or [0.0]
    c._net = {}
    if not c.texts[0]: return chars(c.ref) + 2
    return min(slots_flow(c, CFG)[0], today(c)[0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('--half', default='all'); ap.add_argument('--key', type=float, default=0.2)
    a = ap.parse_args(); D = load(a.dataset)
    P = {r['id']: r for f in glob.glob(f'{OUT}/dec/phrase_{a.dataset}.*.jsonl') for l in open(f) for r in [json.loads(l)]}
    rows = []
    for k, g in D.items():
        A = g['arms']
        if (a.half != 'all' and half(g['person']) != a.half) or 'joint' not in A or not A['one0']['nbest'] or A['one0']['nbest'][0]['text'] == g['ref']: continue
        if k not in P: continue
        p = P[k]; nb = lambda x: [(h['text'], h['score']) for h in A[x]['nbest']]
        r = dict(id=k, person=g['person'], n=len(g['ref'].split()), conf=A['one0']['nbest'][0]['conf'], k0=keys(g['ref'], nb('one0')))
        r['whole_k'], r['whole_s'] = 1 + keys(g['ref'], nb('joint')), p['sent_s'] + POST + A['joint']['sec']
        for s in ('err', 'ctx'):
            i, j = p[s]['true_span']; hyp = p['first'].split()
            r[s + '_k'] = 1 + (1 if j - i <= 1 else 2) + max(0, min(i, len(hyp) - j)) + keys(g['ref'], p[s]['nbest'])
            r[s + '_s'] = p[s]['secs'] + POST + p[s]['sec']
        rows.append(r)
    n = sum(r['n'] for r in rows); print(f'{a.dataset} {a.half}: {len(rows)} sentences with a wrong first guess, {n} words; keys today {sum(r["k0"] for r in rows) / n:.2f} per word')
    for key in (a.key, 0.12, 0.3, 0.5):
        t0 = np.array([r['k0'] * key for r in rows]); print(f'key {key} s: today {t0.mean():.2f} s per wrong sentence')
        for w, name in (('whole', 'whole sentence'), ('err', 'wrong words only'), ('ctx', 'wrong words and neighbours')):
            t = np.array([r[w + '_k'] * key + r[w + '_s'] for r in rows]); base = np.array([r[w + '_s'] + key for r in rows])
            pol = np.where(t0 > base, t, t0)
            line = f'  {name:<28} keys {sum(r[w + "_k"] for r in rows) / n:.2f} per word'
            for lab, x in (('always', t), ('when dear', pol)):
                ix = np.random.default_rng(0).integers(0, len(x), (5000, len(x))); d = (x - t0)[ix].mean(1)
                line += f' | {lab}: {x.mean():.2f} s ({(x - t0).mean():+.2f}, {np.percentile(d, 2.5):+.2f} to {np.percentile(d, 97.5):+.2f})'
            print(line)


if __name__ == '__main__':
    main()
