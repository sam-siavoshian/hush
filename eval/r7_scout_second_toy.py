"""Can a reader that sees NOTHING of the voicing give the numbers of the second look (r7_word_pairs.md)? Invented scores, language as strong as in the real table.
Expectation of a word = context (knows the word) + liking (rare or common partner; knows nothing of the truth). python eval/r7_scout_second_toy.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import r7_words as W
def make(kind, seed, n=780, sight=0.):
    g = np.random.default_rng(seed); R = []
    for _ in range(n):
        y = int(g.random() < .5); t = 2 * y - 1; C = 9.8 * t + 3 * g.normal(); Q = 5 * g.normal(); l = C + Q
        own = dict(same=l, scale=.8 * l, liking=C + .7 * Q, flattens=18 * np.tanh(l / 18) * 1.09)[kind]        # what is left of the expectation once the word is visible
        R.append(dict(person=str(g.integers(314)), where='start', place='lips', kind='voicing', truth=y, own=own + sight * t + 1.5 * g.normal(), hidden=l + 1.5 * g.normal(), foreign=list(l + 2 * g.normal() + 2 * g.normal(size=8)), clear=False))
    return R
if __name__ == '__main__':
    print('real tables: 79.1 and 81.7 with b -0.21 and -0.20; without b 42.0 and 43.1; mean towards the truth own 9.2 and 9.6, hidden 9.7 and 9.9; language for the word 95 and 97%')
    for kind, what in (('same', 'hiding changes nothing'), ('scale', 'all expectation counts less once the word is visible'), ('liking', 'only the liking counts less'), ('flattens', 'strong expectations are flattened')):
        for sight in (0., 1.):
            v = []
            for s in range(20):
                R = make(kind, s, sight=sight); a = W.paired(R, draws=2); b = W.paired(R, draws=2, adjust=False); t = lambda f: np.mean([f(r) * (2 * r['truth'] - 1) for r in R]); v.append([a[0][0], a[2][0], b[0][0], t(W.own), t(lambda r: r['hidden']), 100 * np.mean([W.mean8(r) * (2 * r['truth'] - 1) > 0 for r in R])])
            print(f"{what:55s} sight {sight:.0f}: " + 'with b %.0f, b %+.2f, without b %.0f, own %.1f, hidden %.1f, language right %.0f%%' % tuple(np.mean(v, 0)))
