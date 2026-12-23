"""Is a new take a repeat of the last one? Same person: the same sentence twice (positive) against two different
sentences (negative). Two signals:
  words   1 - word edit distance / length between the two first guesses (free)
  texts   letters instead of words, best over the 5 best readings of each take (free)
  lips    how much worse the new take's lips explain the last take's readings than their own best reading, per word
          piece, and the other way round; the worse of the two (teacher-forced, one batch per take)

  python eval/r6_retake_same.py lombard --procs 4 ; python eval/r6_retake_same.py lombard --report
Lombard Grid is the hard case: every sentence has the same six-word pattern. 'near' negatives share 3 or more words.
"""
import argparse, subprocess
from r6_retake_lib import *
import r6_retake_joint as retake


def lips(rec, a, b):
    """a, b: (encoder output, n-best texts). Never above 0; 0 = one reading is the best of both."""
    out = []
    for (e, own), (_, other) in ((a, b), (b, a)):
        tx = [t for t in dict.fromkeys(own[:1] + other[:10]) if t]; tk = [tokens(rec, t) for t in tx]
        s = retake.score(rec, tk, e); out.append(min(0.0, max(x for x, t in zip(s, tx) if t in other[:10]) - s[0]) / len(tk[0]))
    return min(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--part', type=int, default=-1)
    ap.add_argument('--report', action='store_true'); a = ap.parse_args()
    from r6_retake_stats import load
    if a.report: return report(a.dataset)
    if a.part < 0:
        ps = [subprocess.Popen([sys.executable, *sys.argv, '--part', str(i)]) for i in range(a.procs)]
        sys.exit(max(p.wait() for p in ps))
    torch.set_num_threads(1); torch.set_grad_enabled(False); rec, _ = load_decoders(20)
    D = load(a.dataset); G = [g for g in groups(a.dataset) if 'one1' in D.get(g['id'], {}).get('arms', {})]
    by = collections.defaultdict(list)
    for g in G: by[g['person']].append(g)
    nb = lambda g, i: [h['text'] for h in D[g['id']]['arms'][f'one{i}']['nbest'] if h['text']]
    with open(f'{OUT}/dec/same_{a.dataset}.{a.part}.jsonl', 'w') as f:
        for g in G[a.part::a.procs]:
            rng = random.Random(g['id']); others = [x for x in by[g['person']] if x['ref'] != g['ref']]
            A = (enc(a.dataset, g['takes'][0]), nb(g, 0))
            near = lambda x: sum(p == q for p, q in zip(x['ref'].split(), g['ref'].split()))
            neg = rng.sample(others, min(2, len(others))) + sorted(others, key=lambda x: -near(x))[:1]
            for x in [g] + neg:
                B = (enc(a.dataset, x['takes'][1]), nb(x, 1))
                if not A[1] or not B[1]: continue
                p, q = A[1][0].split(), B[1][0].split()
                tx = max(1 - __import__('hush.wordnet', fromlist=['x'])._char_dist(u, v) / max(len(u), len(v)) for u in A[1][:5] for v in B[1][:5])
                f.write(json.dumps(dict(id=g['id'], person=g['person'], same=x is g, near=near(x), words=1 - dist(A[1][0], B[1][0]) / max(len(p), len(q)),
                                        texts=tx, lips=lips(rec, A, B), wrong=dist(g['ref'], A[1][0]) > 0)) + '\n')
            f.flush()


def report(dataset):
    R = [json.loads(l) for f in glob.glob(f'{OUT}/dec/same_{dataset}.*.jsonl') for l in open(f)]
    T, E = ([r for r in R if half(r['person']) == h] for h in ('tune', 'report'))
    print(f'{dataset}: report half {sum(r["same"] for r in E)} repeats, {sum(not r["same"] for r in E)} other sentences ({sum(not r["same"] and r["near"] >= 3 for r in E)} near)')
    for k in ('words', 'texts', 'lips'):
        p, q = [np.array([r[k] for r in E if r['same'] == s]) for s in (True, False)]
        auc = np.mean([(x > q).mean() + 0.5 * (x == q).mean() for x in p]); line = f'{k:<7} AUC {auc:.3f}'
        for far in (0.01, 0.001):
            thr = np.quantile([r[k] for r in T if not r['same']], 1 - far) + 1e-9
            w = [r[k] > thr for r in E if r['same'] and r['wrong']]
            near = [r[k] > thr for r in E if not r['same'] and r['near'] >= 3]
            line += f' | {far:.1%} false alarms allowed on tune (>{thr:.2f}): finds {100 * np.mean(p > thr):.0f}% ({100 * np.mean(w):.0f}% when the first guess was wrong), false {100 * np.mean(q > thr):.1f}%, near {100 * np.mean(near or [0]):.1f}%'
        print(line)


if __name__ == '__main__':
    main()
