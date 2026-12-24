"""After the fact, a description only: the slope test on the letter alone, the one hard word of a Lombard Grid sentence (25 choices), so that easy words cannot hide an effect."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glob, json, numpy as np
from eval import r7_together_slope as m
R = {}
for f in glob.glob(m.OUT + '/s*_*_*.json'):
    d = json.load(open(f)); s, c, w = os.path.basename(f)[:-5].split('_')
    if d: R[s, c, w] = d
P = [(s, w) for s, c, w in R if c == 'p' and (s, 'l', w) in R]; S = sorted({s for s, _ in P}); rng = np.random.default_rng(0); I = rng.integers(0, len(S), (5000, len(S)))
print(len(P), 'pairs,', len(S), 'people. Letter only: evidence (nats, 0 = certain) and share where the true letter is the likeliest or more than half likely')
for r, n in enumerate(m.READERS):
    e = {c: np.array([R[s, c, w]['ev'][r][3] for s, w in P]) for c in 'pl'}; h = {c: e[c] > np.log(.5) for c in 'pl'}; who = np.array([s for s, _ in P])
    for name, a in (('evidence', e), ('p > 1/2', h)):
        d = np.array([(a['l'][who == s].astype(float) - a['p'][who == s]).mean() for s in S]); print(f'  {n:7s}{name:9s} quiet {a["p"].mean():+.3f}  pushed {a["l"].mean():+.3f}  change {d.mean():+.3f} (%+.3f to %+.3f)' % tuple(np.percentile(d[I].mean(1), [2.5, 97.5])))
    print('        spread of the evidence within a person when quiet: %.2f' % np.mean([e['p'][who == s].std() for s in S]))
