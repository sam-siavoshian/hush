"""Step 3 of docs/research/r6_cohort.md: do Hush's published personal-training numbers hold on new people?
Per speaker, both models, the app's decoding (beam 20, 8-bit decoder), language-model weight 0.3, on the test clips:
  none    no training          rec20   today's recipe: hush.adapt.adapt_models on the 20 recorded clips
  two     hush.adapt.adapt_models(first=<up to 150 clips with true text>), then the 20
Resumable: adapters and readings are kept in /home/user/data/cohort/base; one step = one speaker and one arm.

  python eval/r6_cohort_train.py run tune test [--share 0/2]      # one thread: the 8-bit decoder's text depends on their number
  python eval/r6_cohort_train.py reread S02 --lm 0.15   # the trained models once more, other language-model weight
  python eval/r6_cohort_train.py collect         # error counts per clip -> eval/r6_cohort_counts.json
  python eval/r6_cohort_train.py report          # every table, from that file; needs no data and no texts
"""
import sys, os, json, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import cohort as C
O = f'{C.DATA}/base'; ARMS = ('none', 'rec20', 'two')
path = lambda s, arm: f'{O}/{s}_{arm}.json'


def keep_stages(stem):
    """Save the weights after every hush.adapt.adapt() call (4 per 'two' run, 2 per 'rec20'), and take them from there when a stopped run starts
    again. Same result as without a stop: adapt() seeds itself, and the weights it returns are all that it changes."""
    import torch, hush.adapt as A
    real = getattr(A.adapt, 'real', A.adapt); calls = [0]

    def adapt(rec, pairs, **kw):
        calls[0] += 1; p = f'{stem}.stage{calls[0]}'
        if os.path.exists(p):
            sd = torch.load(p, map_location='cpu'); params = dict(rec.model.named_parameters())
            with torch.no_grad(): [params[n].copy_(v) for n, v in sd.items()]
            rec.model.eval(); [q.requires_grad_(False) for q in rec.model.parameters()]; print(f'  stage {calls[0]}: kept from before', flush=True); return sd
        sd = real(rec, pairs, **kw); torch.save(sd, p + '.tmp'); os.replace(p + '.tmp', p); return sd
    adapt.real = real; A.adapt = adapt


def run(who, arms, share, threads):
    import torch
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from hush.adapt import adapt_models
    torch.set_num_threads(threads); os.makedirs(O, exist_ok=True); i, n = map(int, share.split('/'))
    jobs = [(s, a) for a in arms for s in who][i::n]
    for s, arm in jobs:
        if os.path.exists(path(s, arm)): continue
        t0 = time.time(); ad = f'{O}/{s}_{arm}.pt'; mins = 0
        if arm != 'none' and not os.path.exists(ad):
            rec = Recognizer(beam=10, second_model=SECOND_MODEL); assert rec.voting; keep_stages(ad)
            sd = adapt_models(rec, C.pairs(s, 'rec20'), first=C.pairs(s, 'train') if arm.startswith('two') else None, **(dict(seed=int(arm.split('_s')[1])) if '_s' in arm else {}))   # two_s1: the same with seed 1
            mins = (time.time() - t0) / 60; torch.save(sd, ad + '.tmp'); os.replace(ad + '.tmp', ad); del rec, sd; [os.remove(f'{ad}.stage{k}') for k in range(1, 5) if os.path.exists(f'{ad}.stage{k}')]
        rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True, lm_weight=0.3, adapter_path=ad if arm != 'none' else None)
        assert rec.voting and rec.adapter_loaded == (arm != 'none')
        h = {k: (rec(c, nbest=1) or [{'text': ''}])[0]['text'] for k, c, _ in C.load(s, 'test')}; del rec
        json.dump(dict(speaker=s, arm=arm, train_minutes=round(mins, 1), threads=threads, list=C.fingerprint(C.speakers('webcam-tune' if s[0] == 'W' else 'all')), hyps=h), open(path(s, arm) + '.tmp', 'w')); os.replace(path(s, arm) + '.tmp', path(s, arm))
        e = sum(C.errors(C.text(k), v) for k, v in h.items()); w = sum(len(C.text(k).split()) for k in h)
        print(f'{s} {arm}: {e / w:.1%} of {w} words wrong, training {mins:.1f} min, all {(time.time() - t0) / 60:.1f} min', flush=True)


def reread(who, arms, lm):
    """The same trained models read once more with another language-model weight (0.3 above; the app uses 0.15 since 4701166) -> base/lm015/."""
    import torch
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    torch.set_num_threads(1); d = f'{O}/lm{round(lm * 100):03d}'; os.makedirs(d, exist_ok=True)
    for s in who:
        for arm in arms:
            p = f'{d}/{s}_{arm}.json'; ad = f'{O}/{s}_{arm}.pt'
            if os.path.exists(p) or arm != 'none' and not os.path.exists(ad): continue
            rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True, lm_weight=lm, adapter_path=ad if arm != 'none' else None); assert rec.voting and rec.adapter_loaded == (arm != 'none')
            h = {k: (rec(c, nbest=1) or [{'text': ''}])[0]['text'] for k, c, _ in C.load(s, 'test')}; del rec
            json.dump(dict(speaker=s, arm=arm, threads=1, lm_weight=lm, list=C.fingerprint(C.speakers('webcam-tune' if s[0] == 'W' else 'all')), hyps=h), open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
            print(f'{s} {arm} lm {lm}: {sum(C.errors(C.text(k), v) for k, v in h.items()) / sum(len(C.text(k).split()) for k in h):.1%}', flush=True)


COUNTS = os.path.join(C.HERE, 'r6_cohort_counts.json')   # {weight: {person: {arm: {clip: [words, wrong words]}}}}; no texts


def collect():
    """Readings on this machine (base/) -> COUNTS, only clips of the present lists. The untrained and 20-clip readings of the webcam people are
    r6/objective's (eval/r6_objective_webcam_counts.json: none, base_s0 to s2)."""
    have = {c['name'] for s in C.speakers() + C.speakers('webcam') for c in C.clips(s)}; out = {}
    for w, d in (('0.3', O), ('0.15', f'{O}/lm015')):
        for f in sorted(os.listdir(d)):
            if not f.endswith('.json') or f[0] not in 'SW': continue
            s, arm = f.split('.')[0].split('_', 1); r = json.load(open(f'{d}/{f}'))
            k = r['counts'] if 'counts' in r else {n: [len(C.text(n).split()), C.errors(C.text(n), v)] for n, v in r['hyps'].items() if n in have}
            out.setdefault(w, {}).setdefault(s, {})[arm] = {n: v for n, v in k.items() if n in have}
    o = f'{O}/objective_web.json'
    for s, arms in (json.load(open(o))['counts'] if os.path.exists(o) else {}).items():
        out['0.15'].setdefault(s, {}).update({a.replace('base', 'rec20'): k for a, k in arms.items() if a == 'none' or a.startswith('base')})
    with open(COUNTS, 'w') as f:
        f.write('{' + ',\n'.join(f'"{w}": {{' + ',\n'.join(f'"{s}": {{' + ',\n'.join(f'"{a}": {json.dumps(k)}' for a, k in sorted(v.items())) + '}' for s, v in sorted(p.items())) + '}' for w, p in out.items()) + '}\n')


def report():
    """Every table of docs/research/r6_cohort.md, from COUNTS. Several runs of one arm (rec20_s0, two_s1, ...) are averaged clip by clip."""
    D = json.load(open(COUNTS)); same = {c['name'] for s in C.speakers('webcam') for c in C.clips(s) if c['same']}
    def rows(p, only=None):
        n = [k for k in p['none'] if not only or k in only]; runs = lambda a: [v for k, v in p.items() if k == a or k.startswith(a + '_s')]
        return np.array([[p['none'][k][0]] + [float(np.mean([r[k][1] for r in runs(a)])) for a in ARMS] for k in n]), [len(runs(a)) for a in ARMS]
    def line(name, R):
        w = [np.mean([x[:, j].sum() / x[:, 0].sum() for x in R]) for j in (1, 2, 3)]; t = f'{name:12}{sum(map(len, R)):5}' + ''.join(f'{100 * x:7.1f}' for x in w)
        for what, a, b in (('20', 1, 2), ('all', 1, 3), ('20 to all', 2, 3)):
            g = [x[:, [0, a, b]] for x in R]; t += f' | {what} {100 * (w[b - 1] - w[a - 1]):+.1f} (%+.1f to %+.1f' % tuple(100 * x for x in C.bootstrap(g)) + ('; people too %+.1f to %+.1f' % tuple(100 * x for x in C.bootstrap(g, by_speaker=True)) if len(R) > 1 else '') + ')'
        print(t)
    for w, P in D.items():
        for title, groups, only in (('NASA', ('tune', 'test', 'all'), None), ('webcam', ('webcam-tune',), None), ('webcam, clips heard alike', ('webcam-tune',), same)):
            who = [s for s in C.speakers(groups[-1]) if s in P and all(any(k == a or k.startswith(a + '_s') for k in P[s]) for a in ARMS)]
            if not who: continue
            print(f'\n{title}, language-model weight {w}: clips, % of words wrong untrained / 20 clips / all then 20, changes (95%)'); R = {s: rows(P[s], only) for s in who}
            for s in who: line(s + (f' {R[s][1][1]},{R[s][1][2]} runs' if max(R[s][1]) > 1 else ''), [R[s][0]])
            for g in groups:
                k = [s for s in C.speakers(g) if s in who]
                if len(k) == len(C.speakers(g)): line(g, [R[s][0] for s in k])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['run', 'reread', 'collect', 'report']); ap.add_argument('who', nargs='*', default=['tune', 'test'])
    ap.add_argument('--arms', default=','.join(ARMS)); ap.add_argument('--share', default='0/1'); ap.add_argument('--threads', type=int, default=1); ap.add_argument('--lm', type=float, default=0.15)
    a = ap.parse_args()
    if a.step == 'report': report()
    elif a.step == 'collect': collect()
    elif a.step == 'reread': reread([s for g in a.who for s in (C.speakers(g) if g in C.GROUPS else [g])], a.arms.split(','), a.lm)
    else: run([s for g in a.who for s in (C.speakers(g) if g in C.GROUPS else [g])], a.arms.split(','), a.share, a.threads)
