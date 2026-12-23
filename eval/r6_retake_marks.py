"""Controls for r6_retake_phrase.py: how much of its gain is the repeat, and how much the user's marks? That test knows exactly which
words were wrong, so the right words around them are fixed. Here the marks are used without a repeat, and with the whole sentence repeated.

  python eval/r6_retake_marks.py mead --procs 2; python eval/r6_retake_marks.py mead --report

  marks        no second take: the marked place read again from the first take, right words fixed
  marks+whole  the whole sentence repeated; only the marked place may change; each reading scored on both whole takes
  phrase       only the marked words repeated ('err joint' of r6_retake_phrase.py)
Each also with '-old': the reading the user marked as wrong is not offered again."""
import argparse, subprocess
from r6_retake_lib import *
import r6_retake_joint as retake
from r6_retake_phrase import offered


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('--procs', type=int, default=2); ap.add_argument('--part', type=int, default=-1)
    ap.add_argument('--report', action='store_true'); a = ap.parse_args()
    if a.report: return report(a)
    if a.part < 0:
        ps = [subprocess.Popen([sys.executable, *sys.argv, '--part', str(i)]) for i in range(a.procs)]
        sys.exit(max(p.wait() for p in ps))
    from r6_retake_stats import load
    torch.set_num_threads(1); torch.set_grad_enabled(False)
    rec, _ = load_decoders(20); D = load(a.dataset); G = {g['id']: g for g in groups(a.dataset)}; tok = lambda t: tokens(rec, t)
    have = {json.loads(l)['id'] for f in glob.glob(f'{OUT}/dec/marks_{a.dataset}.*.jsonl') for l in open(f)}
    P = sorted((json.loads(l) for f in glob.glob(f'{OUT}/dec/phrase_{a.dataset}.*.jsonl') for l in open(f)), key=lambda r: r['id'])
    random.Random(0).shuffle(P)   # so that a run stopped early is a fair sample
    with open(f'{OUT}/dec/marks_{a.dataset}.{a.part}.jsonl', 'a') as f:
        for r in P[a.part::a.procs]:
            if r['id'] in have: continue
            E0, E1 = (enc(a.dataset, t) for t in G[r['id']]['takes'][:2]); arms = D[r['id']]['arms']
            hyp = r['first'].split(); p, q = r['err']['true_span']; left, right = ' '.join(hyp[:p]), ' '.join(hyp[q:]); old = ' '.join(hyp[p:q])
            ex = offered(arms['one0']['nbest'], hyp, p, q) + [old]
            # a weight of exactly 0 drops the CTC scorers, and then the search does not know when to stop
            m = retake.decode_phrase(rec, E0, E0, left, right, tok, ex, weight=1e-3)
            # readings of the marked place: the first take's, and those of the joint search and of the repeat alone
            c = [h['phrase'] for h in m] + ex
            for k in ('joint', 'one1'):
                if k in arms: c += offered([None] + arms[k]['nbest'], hyp, p, q)
            c = list(dict.fromkeys(x for x in c if x)); tx = [' '.join(x for x in (left, y, right) if x) for y in c]; T = [tok(t) for t in tx]
            s0, lm = retake.score(rec, T, E0, lm=True); s1 = retake.score(rec, T, E1)
            w = sorted(((float((u + v) / 2 + rec.beam_search.weights['lm'] * l), t) for u, v, l, t in zip(s0, s1, lm, tx)), reverse=True)
            f.write(json.dumps(dict(id=r['id'], person=r['person'], marks=[h['text'] for h in m], whole=[t for _, t in w[:10]])) + '\n'); f.flush()


def report(a):
    from r6_retake_stats import load
    D = load(a.dataset); M = {r['id']: r for f in glob.glob(f'{OUT}/dec/marks_{a.dataset}.*.jsonl') for r in map(json.loads, open(f))}
    P = [r for f in glob.glob(f'{OUT}/dec/phrase_{a.dataset}.*.jsonl') for r in map(json.loads, open(f)) if r['id'] in M]
    rows = []
    for r in P:
        ref, first, m = r['ref'], r['first'], M[r['id']]; new = lambda l: next((t for t in l if t != first), first)
        ph = [t for t, _ in r['err']['nbest']] or [first]; wh = [h['text'] for h in D[r['id']]['arms']['joint']['nbest']]
        x = {'first': first, 'whole': wh[0], 'whole-old': new(wh), 'marks': m['marks'][0], 'marks-old': new(m['marks']), 'marks+whole': m['whole'][0],
             'marks+whole-old': new(m['whole']), 'phrase': ph[0], 'phrase-old': new(ph)}
        rows.append(dict(n=len(ref.split()), person=r['person'], **{k: dist(ref, v) for k, v in x.items()}))
    n = sum(r['n'] for r in rows); print(f'{a.dataset}: {len(rows)} wrong first guesses, {n} words; the place of the errors is marked')
    for k in rows[0]:
        if k not in ('n', 'person'):
            d, lo, hi = boot(rows, 'first', k); print(f'{k:<17}{100 * sum(r[k] for r in rows) / n:>6.1f}  against first {d:+.1f} ({lo:+.1f} to {hi:+.1f})   right {100 * np.mean([r[k] == 0 for r in rows]):.0f}%')
    for x, y in (('whole', 'phrase'), ('marks', 'phrase'), ('marks-old', 'phrase-old'), ('marks+whole', 'phrase'), ('marks+whole-old', 'phrase-old')):
        d, lo, hi = boot(rows, x, y); print(f'{y} against {x}: {d:+.1f} ({lo:+.1f} to {hi:+.1f})')


if __name__ == '__main__':
    main()
