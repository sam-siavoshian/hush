"""Test b, the planted shortcut, for the generative reader (plan: docs/research/r7_generative.md; the sentences: eval/r7_shortcut.py by r6/subspace).
  python eval/r7_generative_rule.py --arm far --set window=0 full=1 far=0 [--seed 0] [--turns 0,1,2,3] [--shares none,0.9,0.5,1.0] [--part 0/4]
Trains on the chosen sentences of the 34 training people (all sets have the same size) and reads, on the tuning people, every sentence that breaks the rule,
with the true uniform prior and with the planted one. One JSON a run: errors per slot, clip by clip; no texts. --group test reads the test people with the SAME trained models, after the freeze."""
import sys, os, json, time, math, argparse
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch
import r7_grid as G, r7_generative_train as TR, r7_shortcut as S

P = G.WORDS[2]                                      # AT BY IN WITH, the order of 'abiw'; commands BIN LAY PLACE SET, the order of 'blps'


def table(turn, q):
    """log p(preposition | command) - log p(preposition), as Reader.total wants it."""
    p = S.prior4(turn, q); return torch.tensor([[math.log(max(p[c][w], 1e-12) / .25) for w in S.PREPOSITIONS] for c in S.COMMANDS])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--set', nargs='*'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--turns', default='0,1,2,3')
    ap.add_argument('--shares', default='none,0.9'); ap.add_argument('--part', default='0/1'); ap.add_argument('--group', default='tune'); ap.add_argument('--kept', action='store_true', help='read the sentences that KEEP the rule, uniform words, trained models only (to choose the best reader on all sentences)'); a = ap.parse_args(); torch.set_num_threads(1)
    if a.group == 'test' and not os.path.exists(f'{TR.OUT}/FROZEN'): sys.exit('test people are read once, after the freeze')
    c = TR.parse(a.set); TR.CFG.update(dim=c['dim'], kind=c['kind']); train = {(r['id'].split('_')[0], r['code']): None for s in G.people('train') for r in G.items(s)}
    jobs = [(int(t), q if q == 'none' else float(q)) for q in a.shares.split(',') for t in a.turns.split(',')]; i, k = map(int, a.part.split('/')); os.makedirs(TR.OUT, exist_ok=True)
    for turn, q in jobs[i::k]:
        n = f'{TR.OUT}/b_{a.arm}_t{turn}_q{q}_s{a.seed}'
        if a.kept:
            if os.path.exists(f'{n}_{a.group}_kept.json') or not os.path.exists(n + '.pt'): continue
            m = TR.build(c); m.load_state_dict(torch.load(n + '.pt', weights_only=False)['model'])
            res = dict(arm=a.arm, turn=turn, q=q, seed=a.seed, people={s: dict(uniform=[r[1] for r in TR.read(m, [r for r in G.items(s) if S.holds4(r['code'], turn)], c['dim'], size=4)]) for s in G.people(a.group)})
            json.dump(res, open(f'{n}_{a.group}_kept.json', 'w')); print('kept', a.arm, turn, q, a.seed, round(100 * float(np.mean([np.mean([x[2] for x in p['uniform']]) for p in res['people'].values()])), 1), flush=True); continue
        if os.path.exists(f'{n}_{a.group}.json'): continue
        torch.manual_seed(a.seed * 10 + turn); m = TR.build(c); t0 = time.time()
        if os.path.exists(n + '.pt'): m.load_state_dict(torch.load(n + '.pt', weights_only=False)['model'])
        else:
            want = set(S.train_sentences4(set(train), turn, q)); rs = [r for s in G.people('train') for r in G.items(s) if (s, r['code']) in want]
            fit = TR.train(m, rs, c, a.seed, log=lambda *x, **y: None, keep=n + '.half'); torch.save(dict(model=m.state_dict(), cfg=c, z=fit['z'], clips=len(rs), last=fit['curve'][-1]), n + '.pt'); os.path.exists(n + '.half') and os.remove(n + '.half')
        res = dict(arm=a.arm, cfg=c, turn=turn, q=q, seed=a.seed, clips=torch.load(n + '.pt', weights_only=False)['clips'], people={})
        own = TR.natural(S.train_sentences4(set(train), turn, q)); priors = dict(uniform=None, letter=own) | ({} if q == 'none' else dict(planted=(0, 2, table(turn, q)), both=[(0, 2, table(turn, q)), own]))
        for s in G.people(a.group):
            rs = [r for r in G.items(s) if not S.holds4(r['code'], turn)]; res['people'][s] = {name: [r[1] for r in TR.read(m, rs, c['dim'], pair=pair, size=4)] for name, pair in priors.items()}
        res['minutes'] = round((time.time() - t0) / 60, 1); json.dump(res, open(f'{n}_{a.group}.json', 'w'))
        e = lambda name, w: round(100 * float(np.mean([np.mean([x[w] for x in p[name]]) for p in res['people'].values()])), 1)
        print(a.arm, 'turn', turn, 'share', q, 'clips', res['clips'], {name: dict(preposition=e(name, 2), others=round(float(np.mean([e(name, w) for w in (0, 1, 3, 4, 5)])), 1)) for name in list(res['people'].values())[0]}, res['minutes'], 'min', flush=True)
