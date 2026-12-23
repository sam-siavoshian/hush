"""What does the time limit cost, and is it worth stopping early when the search will not make it? No model: when each step of the second look ran
(MARKS=... eval/r6_fusion_app.py with the second search always on) and the errors of the saved runs.
  python eval/r6_fusion_limit.py a _lm0m6_ MARKS.jsonl
slow: every time multiplied by this (in the app, next to the camera, the LLM takes about twice as long as alone).
  python eval/r6_fusion_limit.py bc _m6_ MARKS_B.jsonl,MARKS_C.jsonl final      the frozen setting only: unsure below -0.2, 3 s
early: from the 3rd step on, stop if the time so far, stretched to as many steps as the first sentence has pieces, exceeds early x limit."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_fusion_fast import *

def look(m, lim, early, slow):
    """(seconds spent, finished?) of one second look"""
    e = [slow * y for _, y in m['marks']]; steps = max(1, m['n'] + 1)
    for k, t in enumerate(e[:-1]):          # looked at before every step; e[0] is the gate
        if t > lim or (early and k >= 3 and t / k * steps > early * lim and k < steps): return t, False
    return slow * (m['total'] - m['plain']), True

if __name__ == '__main__':
    split, n, path = sys.argv[1:4]; M = {m['i']: m for f in path.split(',') for m in map(json.loads, open(f))}
    cl = load(split); w = words(cl); base = np.array([c['e'][0] for c in cl], float); cf = confidences(split, cl); G = {a: Gate(cl, a) for a in ('b', 'c0', 'x')}; E = {a: run_errors(cl, load_run(split, a + n)) for a in G}
    s = np.array([m['total'] - m['plain'] for m in M.values()]); print(len(M), 'clips; second look, s: mean', s.mean().round(2), 'percentiles 50 75 90 95 100', np.percentile(s, [50, 75, 90, 95, 100]).round(2), '; gate alone', np.mean([m['marks'][0][1] for m in M.values()]).round(2))
    if 'final' in sys.argv:
        RR = {a: errors(cl, arm=a, plain='e') for a in G}; NM = dict(b='true text', c0='own output', x='another talk'); print(row('plain search', base, base, w))
        for a in G:
            print(row(f'{NM[a]}: re-ranking 10', RR[a], base, w))
            for how, h in (('this sentence alone', 'one'), ('4 earlier sentences', 'four')):
                for nm, sure, lim, slow in (('no limits', 9, 99, 1), ('unsure', -.2, 99, 1), ('unsure, 3 s', -.2, 3, 1), ('unsure, 3 s, twice as slow', -.2, 3, 2)):
                    u = cf < sure; r = [look(M[c['i']], lim, 0, slow) if c['i'] in M else (0, True) for c in cl]; t, ok = (np.array([x[k] for x in r]) for k in (0, 1))
                    e = G[a].errors(h, u, np.where(ok, E[a], base), base); share = G[a].share(h, u); gate = slow * np.array([M[c['i']]['marks'][0][1] if c['i'] in M else 0 for c in cl])
                    lo, hi = boot_diff(e, RR[a], w); spent = share * t + (1 - share) * u * gate
                    print(row(f'  gate, {how}; {nm}', e, base, w), f'| vs re-ranking {100 * (e - RR[a]).sum() / w.sum():+.2f} [{lo:+.2f}, {hi:+.2f}] | second search on {100 * share.mean():.0f}%, stopped {100 * (share * ~ok).mean():.0f}%, added s: mean {spent.mean():.2f}, where it ran {(share * t).sum() / share.sum():.2f}')
        sys.exit()
    for slow in (1, 2):
        for lim in (1.5, 2.0, 2.5, 3.0, 4.0, 99):
            for early in (0, 1.0, 1.3, 1.6):
                r = [look(M[c['i']], lim, early, slow) if c['i'] in M else (0, True) for c in cl]; t, ok = np.array([x[0] for x in r]), np.array([x[1] for x in r]); u = cf < -.1
                out = [f'{a} ' + ' '.join(f'{100 * (G[a].errors(h, u, np.where(ok, E[a], base), base) - base).sum() / w.sum():+.2f}' for h in ('one', 'four')) for a in G]
                print(f'slow {slow} limit {lim:4} early {early:3}: stopped {100 * (~ok).mean():4.1f}%, added s: mean {t.mean():.2f}, 90% {np.percentile(t, 90):.2f}, slowest {t.max():.2f}, wasted {t[~ok].sum() / len(t):.2f} |', ' | '.join(out))
                if lim == 99: break
