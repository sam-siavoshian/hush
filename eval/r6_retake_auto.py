"""What does the user gain if Hush notices a repeat and replaces the typed sentence by itself, and what does a false
replacement cost? From cached decodes (base and union arms, r6_retake_same.py). No model is loaded.

  python eval/r6_retake_auto.py cremad [--half report]

Story: a sentence is typed (t0) and is wrong; the user mouths it again (t1).
  without   t1 is typed as a new sentence after the old one. The user deletes the old one (one key per word, as with
            Option+Backspace; also shown: 1 key) and fixes what is wrong in t1.
  noticed   the pooled reading of t0 and t1 replaces the old sentence; the user fixes what is wrong in it.
  missed    the same as without.
False replacement: the user says another sentence and Hush replaces the last one with a blend of both. Worst case taken:
both sentences are lost. 'undo' = there is a key that puts back the old sentence and types the new one (2 keys: notice
and press; not built). 'no undo' = both sentences typed again by hand, letter by letter.
Break-even: the share of takes that must be repeats for the feature to save keys on the whole.
"""
import argparse
from r6_retake_lib import *
from r6_retake_stats import load
from r6_retake_cost import keys

ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('--half', default='report'); a = ap.parse_args()
D = load(a.dataset); keep = lambda r: a.half == 'all' or half(r['person']) == a.half
S = [r for f in glob.glob(f'{OUT}/dec/same_{a.dataset}.*.jsonl') for l in open(f) for r in [json.loads(l)] if keep(r)]
neg = [r for r in S if not r['same']]; pos = []
for r in S:
    A = D[r['id']]['arms']
    if not r['same'] or not r['wrong'] or 'union' not in A: continue
    ref = D[r['id']]['ref']; nb = lambda x: [(h['text'], h['score']) for h in A[x]['nbest']]; t = {k: A[k]['nbest'][0]['text'] for k in ('one0', 'one1', 'union')}
    pos.append(dict(lips=r['lips'], n=len(ref.split()), old=len(t['one0'].split()), chars=len(ref), e1=dist(ref, t['one1']), eu=dist(ref, t['union']),
                    e0=dist(ref, t['one0']), k1=keys(ref, nb('one1')), ku=keys(ref, nb('union'))))
n = sum(p['n'] for p in pos); mean = lambda f: np.mean([f(p) for p in pos])
print(f'{a.dataset} {a.half}: {len(pos)} repeats of a wrongly read sentence, {len(neg)} pairs of different sentences')
print(f'words wrong: first {100 * sum(p["e0"] for p in pos) / n:.1f}%, repeat alone {100 * sum(p["e1"] for p in pos) / n:.1f}%, both {100 * sum(p["eu"] for p in pos) / n:.1f}%')
print(f'keys to fix what is wrong: repeat alone {mean(lambda p: p["k1"]):.1f}, both {mean(lambda p: p["ku"]):.1f} per sentence')
rng = np.random.default_rng(0); harm = dict(undo=2.0, no_undo=2 * mean(lambda p: p['chars']))
for name, thr in (('strict, as in the app', -1.81), ('1% false on tuning people', -2.71)):
    fa = sum(r['lips'] > thr for r in neg); hi = 1 - 0.05 ** (1 / len(neg)) if fa == 0 else np.percentile([np.mean(rng.choice([r['lips'] > thr for r in neg], len(neg))) for _ in range(4000)], 97.5)
    print(f'-- {name} (> {thr}): notices {100 * mean(lambda p: p["lips"] > thr):.0f}%, false {fa} of {len(neg)} ({100 * fa / len(neg):.2f}%, at most about {100 * hi:.2f}%)')
    w = np.array([(p['e1'] - p['eu']) * (p['lips'] > thr) for p in pos]); ix = rng.integers(0, len(pos), (5000, len(pos))); N = np.array([p['n'] for p in pos])
    b = 100 * w[ix].sum(1) / N[ix].sum(1); print(f'   words wrong in the last sentence: {-100 * w.sum() / n:+.1f} points ({-np.percentile(b, 97.5):+.1f} to {-np.percentile(b, 2.5):+.1f}) against the repeat alone')
    for lab, dele in (('1 key per word deleted', lambda p: p['old']), ('1 key to delete', lambda p: 1)):
        g = np.array([(dele(p) + p['k1'] - p['ku']) * (p['lips'] > thr) for p in pos], float); b = g[ix].mean(1)
        line = f'   {lab}: saves {g.mean():.1f} keys per repeat ({np.percentile(b, 2.5):.1f} to {np.percentile(b, 97.5):.1f}); break-even'
        for h, c in harm.items():
            be = lambda rate: 100 * rate * c / (rate * c + g.mean()) if g.mean() > 0 else float('nan')
            line += f' {h} {be(fa / len(neg)):.1f}% of takes (at the upper limit {be(hi):.1f}%)'
        print(line)
