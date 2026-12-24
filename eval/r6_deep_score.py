"""Choose on half of the held-out talks, judge on the other half (plan: docs/research/r6_deep.md).
  python eval/r6_deep_score.py loss CHECK A B ...      # every run at 50, 75 and 100% of the way, all held-out clips and ordinary video (resumable)
  python eval/r6_deep_score.py choose CHECK A B ...    # half A only
  python eval/r6_deep_score.py judge CHECK@0.75 WINNER [others]        # half B: loss, and words if decoded
  RUNS="CHECK@0.75 WINNER" python eval/r6_deep_score.py words          # both models vote, beam 20, language model 0.15"""
import hashlib, json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('LM', '0.15'); os.environ.setdefault('VOTE', '1')
import numpy as np
from r6_opentrain_harvest import OT
import r6_opentrain_data as D, r6_opentrain_train as T, r6_opentrain_words as W
from r6_opentrain_loss import interval
ALPHAS = (.5, .75, 1.0); OUT = f'{OT}/deep'; os.makedirs(OUT, exist_ok=True); eval_sets = T.eval_sets


def half(talk): return 'AB'[int(hashlib.sha256(('deep' + talk).encode()).hexdigest(), 16) % 2]


def everything(with_open=False):
    """every dev clip in place of the 137; ordinary video unchanged"""
    ev, g = eval_sets(); C = sorted(D.clips('dev'), key=lambda c: c['id'])
    return dict(ev, dev=[(D.crops(c), c['text']) for c in C]), dict(g, dev=[c['talk'] for c in C])


def loss(runs):
    import torch
    from r6_opentrain_eval import apply
    ev, g = everything(); json.dump(g, open(f'{OUT}/groups.json', 'w')); torch.set_num_threads(4); m, tok = T.base_model('main'); own = dict(m.named_parameters())
    for run in ['base'] + runs:
        f = None if run == 'base' else max(glob.glob(f'{OT}/runs/{run}/ema_*.pt'), key=lambda f: int(f.split('_')[-1][:-3]))
        keep = {k: own[k].detach().clone() for k in torch.load(f)} if f else {}
        for al in ALPHAS if f else (0,):
            p = f'{OUT}/loss_{run}@{al}.json' if f else f'{OUT}/loss_base.json'
            if os.path.exists(p): continue
            with torch.no_grad(): [own[k].copy_(v) for k, v in keep.items()]
            if f: apply(m, f, al)
            json.dump({k: T.set_loss(m, v, tok) for k, v in ev.items()}, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p); print(run, al, 'done', flush=True)
        with torch.no_grad(): [own[k].copy_(v) for k, v in keep.items()]


def read(name): return {k: np.array(v) for k, v in json.load(open(f'{OUT}/loss_{name}.json')).items()}


def show(names, ref, part):
    g = json.load(open(f'{OUT}/groups.json')); on = np.array([half(t) == part for t in g['dev']]); gd = np.array(g['dev'])[on]; r = read(ref); out = {}
    print(f"half {part}: {on.sum()} clips, {len(set(gd))} talks; against {ref}: loss {r['dev'][on].mean():.4f}, ordinary video {r['ordinary'].mean():.4f}")
    for n in names:
        x = read(n); d = interval((x['dev'] - r['dev'])[on], gd); o = interval(x['ordinary'] - r['ordinary'], g['ordinary']); out[n] = x['dev'][on].mean(), o[0]
        print(f"  {n:20s} {out[n][0]:.4f} {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] | ordinary {o[0]:+.4f} [{o[1]:+.4f}, {o[2]:+.4f}]")
    return out


def choose(runs):
    all_ = [f'{r}@{a}' for r in runs for a in ALPHAS]; show(all_, 'base', 'A'); check = f'{runs[0]}@0.75'; r = show([n for n in all_ if not n.startswith(runs[0])], check, 'A')
    ok = [n for n, (l, o) in r.items() if o <= .02]; print('chosen on half A:', min(ok, key=lambda n: r[n][0]) if ok else 'nobody (ordinary video)')


def judge(names):
    for ref in ('base', names[0]): show([n for n in names if n != ref], ref, 'B')
    g = json.load(open(f'{OUT}/groups.json'))['dev']; R = {}
    for f in glob.glob(f'{OUT}/words/*.jsonl'):
        for x in map(json.loads, open(f)): R.setdefault(x['run'], {})[x['i']] = x
    names = [n for n in ['base'] + names if len(R.get(n, {})) == len(g)]; ids = [i for i in range(len(g)) if half(g[i]) == 'B']
    for ref in names[:2]:
        for n in names:
            e, b, w = (np.array([y[i][k] for i in ids]) for y, k in ((R[n], 'err'), (R[ref], 'err'), (R[ref], 'n'))); d = W.ratio(e - b, w, [g[i] for i in ids])
            print(f'  words, {n:20s} {100 * e.sum() / w.sum():.1f}% of {w.sum()}   against {ref}: {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]   clips better/worse {(e < b).sum()}/{(e > b).sum()}')


if __name__ == '__main__':
    if sys.argv[1] == 'words': T.eval_sets = everything; W.OUT = f'{OUT}/words'; W.decode()
    else: globals()[sys.argv[1]](sys.argv[2:])
