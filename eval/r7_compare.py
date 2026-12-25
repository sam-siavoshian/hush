"""Round 7, T2: the generative reader against the opponents, from the two pushed files of values per recording (plan and outcomes: docs/research/r7_opponents.md). Our own computation; the generative side makes its own.

  python eval/r7_compare.py GENERATIVE.json OURS_net.json OURS_pixels.json"""
import json, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from r7_opponents_test import compare, show


def outcome(D, R, worse):
    """Test b, point 1. D: rise of the generative reader minus rise of ours; R: rise of ours; worse: its plain error is higher."""
    if D['high'] < 0: return 'falls less, from a lower height: does not count' if worse else 'yes'
    return 'not there' if D['low'] > -R['mean'] / 2 else 'not shown'


def line(l, x): return f'  {l:<58}' + show(x) + f'  p {x["p"]:.3f}  lower for {sum(v < 0 for v in x["people"].values())} of {len(x["people"])}  people: ' + ' '.join(f'{s} {100 * v:+.1f}' for s, v in x['people'].items())


def trap(g, o, title):
    whole, short = (next(v for k, v in o['b'].items() if k.startswith(f'NAMED {n} view')) for n in ('whole', 'short'))
    assert all(set(g['rise']) == set(v['rise']) for v in (whole, short)), 'not the same recordings'
    D, R, P, U = compare(g['rise'], whole['rise']), compare(whole['rise']), compare(g['plain'], whole['plain']), compare(g['plain'], short['plain'])
    print(f'\nb, {title}: {len(g["rise"])} recordings'); C = compare({i: g['plain'][i] - g['rise'][i] for i in g['rise']}); print(line('generative, rise', compare(g['rise']))); print(line('ours that can learn the rule, rise (R)', R)); print(line('D', D))
    print(line('generative, plain error', compare(g['plain']))); print(line('ours that can learn the rule, plain error', compare(whole['plain']))); print(line('generative minus ours, plain error', P)); print(line('generative, control error', C)); print(line('ours, control error', compare({i: whole['plain'][i] - whole['rise'][i] for i in whole['rise']})))
    print(line('generative minus best of all (short view), plain error', U)); print('  1. principle:', outcome(D, R, P['mean'] > 0), '| 2. use:', 'yes' if U['high'] < 0 else 'no'); return D, R, P, U


def person(g, o, title):
    """Level (errors, theirs minus ours) and gain (their change against no recording minus ours)."""
    for who in ('reader', 'HMM'):
        ours = o['c'][who]; zero = ours['no recording']; cells = {'0:0': zero}
        for k, v in ours.items():
            if k.startswith('NAMED'): _, kind, n = k.split(':')[0].split(); cells[{'text': f'{n}:0', 'silent': f'0:{n}', 'both': '2:50'}[kind]] = v
        print(f'\nc, {title}, against our {who}: errors of theirs | ours | theirs minus ours | gain of theirs minus gain of ours')
        for k in g:
            a, b = g[k], cells[k]; assert set(a) == set(b); d = compare(a, b); e = compare({i: (a[i] - g['0:0'][i]) - (b[i] - zero[i]) for i in a})
            print(f'  {k:<5}{show(compare(a))} | {show(compare(b))} | {show(d)} p {d["p"]:.3f} lower for {sum(v < 0 for v in d["people"].values())} | {show(e)} p {e["p"]:.3f}')


if __name__ == '__main__':
    G, *O = (json.load(open(f)) for f in sys.argv[1:4])
    for kind, o in zip(('net', 'pixels'), O):
        for k, v in G[kind]['b'].items(): trap(v, o, f'{kind}, {k}')
        person(G[kind]['c'], o, kind)
