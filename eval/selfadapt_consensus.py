"""Consensus pseudo-labels: independent evidence without any true text. People repeat sentences; each take is a
separate observation of the same words. Group the unlabelled clips whose guess lists overlap, then give every clip
of a group the one sentence that both models find most likely summed over ALL takes of the group.

  python eval/selfadapt_consensus.py cluster --actors M007      # groups + candidate sentences (reports purity)
  python eval/selfadapt_rescore.py score --actors M007 --set pool,pool2 --mode m1 --cands cons --tag m1   (and m2)
  python eval/selfadapt_consensus.py pick --actors M007         # -> dec/{actor}_{pool,pool2}_cons.jsonl
"""
import json, argparse, itertools
import numpy as np
from selfadapt_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--actors', default='M007,W040,M005'); ap.add_argument('--tag', default='vens')
ap.add_argument('--sets', default='pool,pool2'); ap.add_argument('--thr', type=float, default=0.34); ap.add_argument('--top', type=int, default=5)
ap.add_argument('--parts', default='m1,m2'); ap.add_argument('--out', default='cons')
a = ap.parse_args()


def dist(x, y):
    return edit_ops(x, y)[1] / max(1, len(x.split()), len(y.split()))


def clips(actor):
    d = {}
    for w in a.sets.split(','):
        for n, r in read_dec(actor, w, a.tag).items():
            d[n] = dict(r, set=w)
    return d


def cluster(actor):
    d = clips(actor); names = sorted(d)
    tops = {n: [h['text'] for h in d[n]['nbest'][:a.top] if h['text']] for n in names}
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for x, y in itertools.combinations(names, 2):
        if not tops[x] or not tops[y] or not 0.6 < d[x]['T'] / d[y]['T'] < 1.67:
            continue
        if min(dist(h, g) for h in tops[x] for g in tops[y]) <= a.thr:   # some guess of one take is close to some guess of the other
            parent[find(x)] = find(y)
    groups = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    return d, list(groups.values())


import collections, difflib


def rover(d, g, K=3):
    """Word-by-word vote over the takes of one sentence (top K guesses of each take, weight 1/rank), aligned to the
    most central top guess. Can build a sentence that is in no single take's list."""
    hyps=[]  # (words, weight)
    for n in g:
        for k,h in enumerate(d[n]['nbest'][:K]):
            if h['text']: hyps.append((h['text'].split(), 1.0/(k+1)))
    tops=[d[n]['nbest'][0]['text'].split() for n in g if d[n]['nbest'][0]['text']]
    # pivot: medoid of the top guesses
    piv=min(tops,key=lambda t:sum(edit_ops(' '.join(t),' '.join(u))[1] for u in tops))
    slots=[collections.Counter() for _ in piv]; ins=[collections.Counter() for _ in range(len(piv)+1)]; tot=0
    for wds,wt in hyps:
        tot+=wt; sm=difflib.SequenceMatcher(a=piv,b=wds,autojunk=False)
        for op,i1,i2,j1,j2 in sm.get_opcodes():
            if op=='equal':
                for i in range(i1,i2): slots[i][piv[i]]+=wt
            elif op=='replace':
                L=min(i2-i1,j2-j1)
                for k in range(L): slots[i1+k][wds[j1+k]]+=wt
                for i in range(i1+L,i2): slots[i]['']+=wt
                if j2-j1>L: ins[i1+L][' '.join(wds[j1+L:j2])]+=wt
            elif op=='delete':
                for i in range(i1,i2): slots[i]['']+=wt
            else: ins[i1][' '.join(wds[j1:j2])]+=wt
    out=[]
    for i in range(len(piv)+1):
        if ins[i]:
            w,v=ins[i].most_common(1)[0]
            if v>tot/2: out.append(w)
        if i<len(piv):
            w=slots[i].most_common(1)[0][0]
            if w: out.append(w)
    return ' '.join(out)


if a.cmd == 'cluster':
    for actor in a.actors.split(','):
        d, groups = cluster(actor)
        multi = [g for g in groups if len(g) > 1]
        # purity (references used for this report only): share of clips whose group's majority sentence is their own
        same = lambda x, y: dist(d[x]['ref'], d[y]['ref']) <= 0.35
        pure = sum(max(sum(same(x, y) for y in g) for x in g) for g in multi)
        truth_groups = []
        for n in d:
            g = next((t for t in truth_groups if same(n, t[0])), None)
            truth_groups.append([n]) if g is None else g.append(n)
        cands = {}
        for g in groups:
            votes = {}   # group candidates, best supported first: in how many takes' top guesses, then best rank
            for n in g:
                for rank, h in enumerate(d[n]['nbest'][:a.top]):
                    if h['text']:
                        v = votes.setdefault(h['text'], [0, 99]); v[0] += 1; v[1] = min(v[1], rank)
            shared = sorted(votes, key=lambda t: (-votes[t][0], votes[t][1]))[:40] if len(g) > 1 else []
            for n in g:
                own = [h['text'] for h in d[n]['nbest'][:10] if h['text']]
                cands[n] = list(dict.fromkeys(shared + own))
        json.dump(dict(groups=groups, cands=cands), open(f'{OUT}/labels/{actor}_{a.out}_cands.json', 'w'))
        print(f'{actor}: {len(d)} clips -> {len(groups)} groups, {sum(map(len, multi))} clips in {len(multi)} groups of 2+ '
              f'(largest {max(map(len, groups))}); in those, {pure / max(1, sum(map(len, multi))):.0%} share the group majority sentence; '
              f'truth: {len(truth_groups)} sentences, {sum(len(t) for t in truth_groups if len(t) > 1)} clips repeat one; '
              f'mean candidates {np.mean([len(v) for v in cands.values()]):.0f}')
elif a.cmd == 'pick':  # pick: one sentence per group, the most likely over all its takes
    p1, p2 = a.parts.split(',')
    for actor in a.actors.split(','):
        cj = json.load(open(f'{OUT}/labels/{actor}_{a.out}_cands.json')); d = clips(actor)
        sc = {}
        for w in a.sets.split(','):
            s1, s2 = read_sc(sc_path(actor, w, p1, a.out)), read_sc(sc_path(actor, w, p2, a.out))
            for n in s1:
                if n in s2:
                    sc[n] = {t: dict(x, dec2=s2[n]['hyps'][t]['dec'], ctc2=s2[n]['hyps'][t]['ctc']) for t, x in s1[n]['hyps'].items() if t in s2[n]['hyps']}
        if not all(n in sc for n in d):
            print(f'{actor}: scores incomplete ({len(sc)}/{len(d)})'); continue
        tot = lambda x: 0.45 * (x['dec'] + x['dec2']) + 0.05 * (max(x['ctc'], -300.0) + max(x['ctc2'], -300.0)) + 0.3 * x['lm']
        out = {}
        for g in cj['groups']:
            shared = [t for t in sc[g[0]] if all(t in sc[n] for n in g)]
            best = sorted(shared, key=lambda t: -sum(tot(sc[n][t]) for n in g))
            for n in g:
                order = best if len(g) > 1 else sorted(sc[n], key=lambda t: -tot(sc[n][t]))
                out[n] = [dict(text=t, score=tot(sc[n][t]), ntok=sc[n][t]['ntok'], takes=len(g),
                               scores=dict(decoder=sc[n][t]['dec'], decoder2=sc[n][t]['dec2'], ctc=sc[n][t]['ctc'], ctc2=sc[n][t]['ctc2'], lm=sc[n][t]['lm']))
                          for t in order[:10]]
        for w in a.sets.split(','):
            with open(dec_path(actor, w, a.out), 'w') as f:
                for n, r in d.items():
                    if r['set'] == w:
                        f.write(json.dumps(dict(name=n, ref=r['ref'], T=r['T'], nbest=out[n])) + '\n')
        for w in a.sets.split(','):
            new, old = read_dec(actor, w, a.out), read_dec(actor, w, a.tag)
            grp = [n for n in new if new[n]['nbest'][0].get('takes', 1) > 1]
            W = lambda dd, ns: wer([dd[n]['ref'] for n in ns], [dd[n]['nbest'][0]['text'] for n in ns]) if ns else float('nan')
            log_result(step='consensus', actor=actor, set=w, clips=len(new), in_groups=len(grp), wer_before=round(W(old, list(new)), 4),
                       wer_consensus=round(W(new, list(new)), 4), grouped_before=round(W(old, grp), 4), grouped_consensus=round(W(new, grp), 4))

if a.cmd == 'rover':   # needs only `cluster`: groups of 3+ takes get the voted sentence, other clips keep their own guess
    for actor in a.actors.split(','):
        cj = json.load(open(f'{OUT}/labels/{actor}_{a.out}_cands.json')); d = clips(actor); new = {}
        for g in cj['groups']:
            t = rover(d, g) if len(g) >= 3 else None
            for n in g:
                top = dict(d[n]['nbest'][0])
                new[n] = dict(top, text=t, takes=len(g)) if t else dict(top, takes=len(g))
        for w in a.sets.split(','):
            ns = [n for n in d if d[n]['set'] == w]
            with open(dec_path(actor, w, a.out + '_rover'), 'w') as f:
                for n in ns:
                    f.write(json.dumps(dict(name=n, ref=d[n]['ref'], T=d[n]['T'], nbest=[new[n]])) + '\n')
        ns = list(d); grp = [n for n in ns if new[n]['takes'] >= 3]
        W = lambda hyp, s: wer([d[n]['ref'] for n in s], [hyp(n) for n in s]) if s else float('nan')
        log_result(step='consensus_vote', actor=actor, clips=len(ns), in_groups3=len(grp),
                   wer_before=round(W(lambda n: d[n]['nbest'][0]['text'], ns), 4), wer_vote=round(W(lambda n: new[n]['text'], ns), 4),
                   grouped_before=round(W(lambda n: d[n]['nbest'][0]['text'], grp), 4), grouped_vote=round(W(lambda n: new[n]['text'], grp), 4))
