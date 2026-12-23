"""Numbers from eval/r6_retake_eval.py: python eval/r6_retake_stats.py cremad [--half tune|report|all] [--log]
WER of every arm, its paired difference to the first take alone and to the better of two takes by confidence (95%
bootstrap over groups; over persons in brackets), and the same for the groups where the app would ask (low confidence)."""
import argparse
from r6_retake_lib import *


def load(dataset):
    d = {}
    for f in sorted(glob.glob(f'{OUT}/dec/{dataset}.*.jsonl')):
        for l in open(f):
            r = json.loads(l); d.setdefault(r['id'], dict(r, arms={}))['arms'].update(r['arms'])
    return d


def rover(lists, T=1.5, depth=20):
    """n-best ROVER over takes (Liberman, Yuan, Stolcke, ICASSP 2013): both lists merged into one word network, each
    take with half the probability; the most probable word of every slot. T, depth: the app's word slots' settings."""
    from hush import wordnet
    c = []
    for nb in lists:
        nb = [h for h in nb[:depth] if h['text']]
        if nb: c += [(h['text'].split(), p / len(lists)) for h, p in zip(nb, wordnet.posteriors([h['score'] for h in nb], T))]
    if not c: return ''
    c.sort(key=lambda x: -x[1]); net = wordnet._rover([w for w, _ in c], [p for _, p in c], True)
    return ' '.join(s['words'][0][0] for s in net if s['words'][0][0])


def rows(d, half_=None):
    out = []
    for g in d.values():
        if half_ in ('tune', 'report') and half(g['person']) != half_: continue
        A = {k: v['nbest'] for k, v in g['arms'].items() if v['nbest']}
        if 'one0' not in A or 'one1' not in A: continue
        r = dict(id=g['id'], person=g['person'], sentence=g['sentence'], n=len(g['ref'].split()), c0=A['one0'][0]['conf'], text={})
        for k, nb in A.items(): r['text'][k] = nb[0]['text']
        c = [A[f'one{i}'][0]['conf'] for i in range(3) if f'one{i}' in A]
        r['text']['best2'] = A[f'one{int(np.argmax(c[:2]))}'][0]['text']
        if len(c) == 3: r['text']['best3'] = A[f'one{int(np.argmax(c))}'][0]['text']
        r['text']['rover2'] = rover([A['one0'], A['one1']])
        r['text']['oracle2'] = min((A[f'one{i}'][0]['text'] for i in (0, 1)), key=lambda t: dist(g['ref'], t))
        for k, t in r['text'].items(): r[k] = dist(g['ref'], t)
        r['ref'] = g['ref']; r['sec'] = {k: v['sec'] for k, v in g['arms'].items()}; out.append(r)
    return out


def table(R, title, say):
    if len(R) < 5: return
    say(f'\n== {title}: {len(R)} groups, {len({r["person"] for r in R})} people, {len({r["ref"] for r in R})} sentences, {sum(r["n"] for r in R)} words')
    say(f'{"arm":<14}{"n":>5}{"WER":>7}{"right":>7}   vs first take                          vs better of two')
    names = [k for k in dict.fromkeys(k for r in R for k in r['text'])]
    for k in names:
        S = [r for r in R if k in r]
        w = 100 * sum(r[k] for r in S) / sum(r['n'] for r in S); line = f'{k:<14}{len(S):>5}{w:>7.1f}{100 * np.mean([r[k] == 0 for r in S]):>6.0f}%'
        for b in ('one0', 'best2'):
            if k == b: line += f'{"":<40}'; continue
            m, lo, hi = boot(S, b, k); _, pl, ph = boot(S, b, k, by='person')
            line += f'   {m:+5.1f} ({lo:+5.1f} to {hi:+5.1f}) [{pl:+5.1f} to {ph:+5.1f}]'
        say(line + f'   {np.median([r["sec"][k] for r in S if k in r["sec"]] or [0]):.1f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('--half', default='all'); ap.add_argument('--log', action='store_true')
    ap.add_argument('--per-sentence', action='store_true'); ap.add_argument('--common', action='store_true', help='only groups that have every arm')
    a = ap.parse_args(); lines = []
    def say(s): print(s); lines.append(s)
    R = rows(load(a.dataset), a.half)
    if a.common:
        k = set().union(*[r['text'] for r in R]); R = [r for r in R if set(r['text']) == k]
    table(R, f'{a.dataset} {a.half}', say)
    from hush.quality import LOW_CONF, MID_CONF
    table([r for r in R if r['c0'] < MID_CONF], f'{a.dataset} {a.half}, first take below MID_CONF {MID_CONF}', say)
    table([r for r in R if r['c0'] < LOW_CONF], f'{a.dataset} {a.half}, first take below LOW_CONF {LOW_CONF}', say)
    if a.per_sentence and 'joint' in R[0]:
        say(f'\n{"sentence":<40}{"n":>5}{"first":>7}{"better":>8}{"joint":>7}')
        for s in sorted({r['ref'] for r in R}):
            S = [r for r in R if r['ref'] == s and 'joint' in r]; n = sum(r['n'] for r in S)
            if n: say(f'{s[:38]:<40}{len(S):>5}' + ''.join(f'{100 * sum(r[k] for r in S) / n:>7.1f}' for k in ('one0', 'best2', 'joint')))
    if a.log or a.dataset.startswith('mead'): open(LOG, 'a').write('\n'.join(lines) + '\n')
