"""Which sounds does a variant repair? Aligns reference and guess word by word and compares, for reference words that
contain a class of sounds (CMU dictionary), how many are missed by the first and by each later variant.
  python eval/r6_frames_sounds.py --part dev v:p0 v:p0+p.5"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_frames_lib import *
import cmudict
FUNC = set("A AN THE AND OR OF TO IN ON AT IS IT AS BE BY WE I HE SHE YOU THEY THAT THIS FOR FROM WITH WAS ARE BUT NOT SO IF UP OUR MY DO CAN HAVE HAS HAD WILL WOULD ALL THERE THEIR".split())
P = cmudict.dict()


def phones(w):
    p = P.get(w.lower()) or P.get(w.lower().replace("'S", '').replace("'s", '')); return {x.rstrip('012') for x in p[0]} if p else None


CLASS = {'p b m': lambda w, p: p & {'P', 'B', 'M'}, 'f v': lambda w, p: p & {'F', 'V'}, 'w': lambda w, p: 'W' in p, 'sh ch j zh r': lambda w, p: p & {'SH', 'CH', 'JH', 'ZH', 'R'},
         'none of these': lambda w, p: not p & {'P', 'B', 'M', 'F', 'V', 'W', 'SH', 'CH', 'JH', 'ZH', 'R'}, 'short function words': lambda w, p: w in FUNC,
         'content words': lambda w, p: w not in FUNC, 'all': lambda w, p: True}


def hits(ref, hyp):
    """True per reference word that the best alignment matches"""
    r, h = ref.split(), hyp.split(); D_ = np.zeros((len(r) + 1, len(h) + 1), int); D_[:, 0] = range(len(r) + 1); D_[0] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1): D_[i, j] = min(D_[i - 1, j] + 1, D_[i, j - 1] + 1, D_[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    i, j, ok = len(r), len(h), [False] * len(r)
    while i and j:
        if D_[i, j] == D_[i - 1, j - 1] + (r[i - 1] != h[j - 1]): ok[i - 1] = r[i - 1] == h[j - 1]; i -= 1; j -= 1
        elif D_[i, j] == D_[i - 1, j] + 1: i -= 1
        else: j -= 1
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--part', default='dev'); ap.add_argument('variants', nargs='+'); a = ap.parse_args()
    R = {v: {(r := json.loads(l))['key']: r for l in open(f"{D}/hyp/{a.part}/{v.replace('/', '%')}.jsonl")} for v in a.variants}
    K = sorted(set.intersection(*[set(r) for r in R.values()]))
    print(f'{a.part}: % of reference words missed, change against {a.variants[0]} with 95% interval over sentences')
    for name, f in CLASS.items():
        row = []; n = None
        for v in a.variants:
            miss, cnt = [], []
            for k in K:
                ws = R[v][k]['ref'].split(); sel = [bool((p := phones(w)) and f(w, p)) for w in ws]; ok = hits(R[v][k]['ref'], R[v][k]['hyp'])
                miss.append(sum(s and not o for s, o in zip(sel, ok))); cnt.append(sum(sel))
            if n is None: n, base = cnt, miss
            d = boot(miss, base, n); row.append(f'{100 * sum(miss) / sum(n):5.1f}' + ('' if v == a.variants[0] else f' ({d[0]:+.1f} [{d[1]:+.1f},{d[2]:+.1f}])'))
        print(f'{name:22s} {sum(n):5d} words  ' + '   '.join(row))
