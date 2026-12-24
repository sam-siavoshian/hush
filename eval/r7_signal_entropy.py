"""Are Lombard Grid's sentences random? Bits that one word tells about another, less what shuffling gives (needs only the clip names)."""
import collections, os
import numpy as np
D = '/home/user/data/lombard/front/lombardgrid/front'
U = sorted({(f.split('_')[0], f[:-4].split('_')[2]) for f in os.listdir(D) if f.endswith('.mov') and len(f.split('_')) == 3 and len(f[:-4].split('_')[2]) == 6}); rng = np.random.default_rng(0)
X = np.array([list(u) for _, u in U]); N = 'command colour preposition letter digit adverb'.split(); print(len(X), 'sentences of', len({s for s, _ in U}), 'people (each once per person)')
def H(*c): n = np.array(list(collections.Counter(zip(*c)).values()), float); p = n / n.sum(); return -(p * np.log2(p)).sum()
def mi(a, b): return H(a) + H(b) - H(a, b)
print('entropy of each word:', {n: round(float(H(X[:, i])), 2) for i, n in enumerate(N)})
for i in range(6):
    for j in range(i):
        s = np.array([mi(X[:, j], rng.permutation(X[:, i])) for _ in range(200)]); v = mi(X[:, j], X[:, i])
        print(f'{N[j]:12s}{N[i]:12s}{v - s.mean():+.3f} bits (shuffled: up to {s.max() - s.mean():.3f})' + ('   <-- not independent' if v > s.max() else ''))
t = collections.defaultdict(collections.Counter)
for r in X: t[r[0]][r[3]] += 1
for c in 'blps': print(c, ' '.join(f'{l}{t[c][l]}' for l in sorted(set(X[:, 3]))))
