"""People from several machines in one table: files written by `COUNTS=FILE python eval/r6_flare_personal.py report ...` (wrong words per clip, no text).
  python eval/r6_flare_counts.py FILE [FILE ...] [--same]     # --same: only clips both speech recognizers heard alike
  python eval/r6_flare_counts.py --check MINE THEIRS          # machine check: the same person on two machines, arm by arm"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_flare_lib import boot

BASES = ('hush0', 'MEAN of 2 seeds: Hush trained')


def join(files, keep=lambda k: True):
    """-> [(person, clip)], words, {arm: wrong words}; only arms that every file has."""
    D = [json.load(open(f)) if isinstance(f, str) else f for f in files]; arms = [a for a in D[0]['errors'] if all(a in d['errors'] for d in D)]
    who = [{w for w, _ in d['clips']} for d in D]; assert sum(map(len, who)) == len(set().union(*who)), 'a person is in two files'
    pick = [[i for i, (_, k) in enumerate(d['clips']) if keep(k)] for d in D]
    return [tuple(d['clips'][i]) for d, p in zip(D, pick) for i in p], [d['words'][i] for d, p in zip(D, pick) for i in p], {a: [d['errors'][a][i] for d, p in zip(D, pick) for i in p] for a in arms}


def table(rows, n, E):
    who = [w for w, _ in rows]; P = sorted(set(who)); per = lambda e: ' '.join(f'{100 * sum(x for x, w in zip(e, who) if w == p) / sum(x for x, w in zip(n, who) if w == p):.0f}' for p in P)
    print(f'{len(P)} people ({" ".join(P)}), {len(rows)} clips, {sum(n)} words. Change over people; over sentences')
    for a, e in E.items():
        s = f'{a:62s} {100 * sum(e) / sum(n):5.1f}'
        for b in BASES:
            if b in E and b != a: c, d = boot(E[b], e, n, who), boot(E[b], e, n); s += f'  against {b.split(": ")[-1]} {c[0]:+.1f} ({c[1]:+.1f} to {c[2]:+.1f}; {d[1]:+.1f} to {d[2]:+.1f})'
        print(s + '  | ' + per(e))


def check(mine, theirs):
    (r, n, A), (q, m, B) = join([mine]), join([theirs]); at = {k: i for i, k in enumerate(r)}; assert all(k in at for k in q), 'clips differ'
    for a in B:
        if a in A:
            e = [A[a][at[k]] for k in q]; print(f'{a:45s} mine {100 * sum(e) / sum(m):5.1f}%  theirs {100 * sum(B[a]) / sum(m):5.1f}%  total difference {sum(B[a]) - sum(e):+g} of {sum(m)} words; other count on {sum(x != y for x, y in zip(e, B[a]))} of {len(q)} clips')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == '--check': check(*a[1:]); sys.exit()
    keep = lambda k: True
    if '--same' in a:
        from eval import cohort as C
        a.remove('--same'); same = {c['name'] for s in C.speakers('webcam') for c in C.clips(s) if c.get('same', True)}; keep = same.__contains__
    table(*join(a, keep))
