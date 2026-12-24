"""Compare trained weights by loss per word piece, paired by clip, 95% intervals over talks (dev) or speakers (ordinary, open).

    python eval/r6_opentrain_loss.py table                                  # every finished run in $OT/runs, last saved point
    python eval/r6_opentrain_loss.py against RUN                            # every run against RUN instead of the untrained model
    python eval/r6_opentrain_loss.py sharp                                  # the same by sharpness quarter of the held-out clips
    python eval/r6_opentrain_loss.py mix RUN --alphas 0.25 0.5 0.75 [--open]  # weights between the original and RUN's
"""
import os, sys, json, glob, argparse
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT


def interval(d, group, n=4000):
    """Mean difference and its 95% interval when whole groups (talks, speakers) are drawn again."""
    d = np.asarray(d); g = np.asarray(group); G = sorted(set(g)); s = np.array([d[g == x].sum() for x in G]); c = np.array([(g == x).sum() for x in G])
    j = np.random.default_rng(0).integers(0, len(G), (n, len(G))); return d.mean(), *np.percentile(s[j].sum(1) / c[j].sum(1), [2.5, 97.5])


def sharpness(x):
    """Share of a mouth crop's detail in the upper half of the spatial frequencies, in percent (as in eval/r6_openbench_why.py)."""
    q = x[::5, 16:80, 16:80].astype(np.float32); h = np.hanning(64)[:, None] * np.hanning(64)[None]; r = np.hypot(*np.mgrid[-32:32, -32:32])
    s = np.sqrt(np.mean(np.abs(np.fft.fftshift(np.fft.fft2((q - q.mean((1, 2), keepdims=True)) * h), axes=(1, 2))) ** 2, 0))
    return float(100 * s[(r > 16) & (r <= 32)].sum() / s[(r > 1) & (r <= 32)].sum())


def line(name, new, base, group):
    out = f'{name:22s}'
    for k in base:
        if k in new and len(new[k]) == len(base[k]) == len(group[k]):
            m, lo, hi = interval(np.subtract(new[k], base[k]), group[k]); out += f' | {k} {np.mean(new[k]):.4f} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]'
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('run', nargs='?'); ap.add_argument('--alphas', type=float, nargs='*', default=[.25, .5, .75])
    ap.add_argument('--model', default='main'); ap.add_argument('--open', action='store_true'); ap.add_argument('--clear', action='store_true'); a = ap.parse_args()
    import r6_opentrain_train as T
    ev, group = T.eval_sets(a.open, with_clear=a.clear); seen = lambda f: int(f.split('_')[-1].split('.')[0])
    if a.cmd == 'against':
        last = lambda r: json.load(open(max(glob.glob(f'{OT}/runs/{r}/loss_*.json'), key=seen))); ref = last(a.run)
        for d in sorted(glob.glob(f'{OT}/runs/*/finished')):
            r = os.path.basename(os.path.dirname(d))
            if r != a.run and len(last(r)['dev']) == len(ref['dev']): print(line(r, last(r), ref, group))
    elif a.cmd == 'sharp':
        v = np.array([sharpness(c) for c, _ in ev['dev']]); e = np.percentile(v, [0, 25, 50, 75, 100]); base = np.array(json.load(open(f'{OT}/runs/base_{a.model}.json'))['dev']); g = np.array(group['dev'])
        parts = [(v >= lo) & ((v < hi) | (hi == e[-1])) for lo, hi in zip(e[:-1], e[1:])]; print('sharpness quarters, blurriest first: edges', e.round(1), '| untrained loss', [round(float(base[p].mean()), 3) for p in parts], '| talks', [len(set(g[p])) for p in parts])
        for f in sorted(glob.glob(f'{OT}/runs/*/loss_*.json')):
            new = json.load(open(f)).get('dev', []); d = os.path.dirname(f)
            if seen(f) and len(new) == len(base) and json.load(open(d + '/args.json'))['model'] == a.model:
                print(f'{os.path.basename(d):16s} @{seen(f):<6d}' + ' | '.join('%+.3f [%+.3f, %+.3f]' % interval(np.array(new)[p] - base[p], g[p]) for p in parts))
    elif a.cmd == 'table':
        for m in ('main', 'second'):
            b = f'{OT}/runs/base_{m}.json'
            if not os.path.exists(b): continue
            base = json.load(open(b)); print(f'{m} model, untrained:', {k: round(float(np.mean(v)), 4) for k, v in base.items()}, {k: f'{len(v)} clips, {len(set(group[k]))} groups' for k, v in base.items()})
            for d in sorted(glob.glob(f'{OT}/runs/*/args.json')):
                d = os.path.dirname(d)
                if json.load(open(d + '/args.json'))['model'] != m: continue
                for f in sorted(glob.glob(d + '/loss_*.json'), key=seen):
                    if seen(f) and len(json.load(open(f))['dev']) == len(base['dev']): print(line(f'{os.path.basename(d)} @{seen(f)}', json.load(open(f)), base, group))
    else:
        import torch
        from r6_opentrain_eval import apply
        a.model = json.load(open(f'{OT}/runs/{a.run}/args.json'))['model']          # the weights only fit the model they came from
        torch.set_num_threads(int(os.environ.get('THREADS', 4))); f = max(glob.glob(f'{OT}/runs/{a.run}/ema_*.pt'), key=seen); m, tok = T.base_model(a.model)
        keep = {k: v.detach().clone() for k, v in m.named_parameters() if k in torch.load(f)}; own = dict(m.named_parameters()); R = {}
        for al in [0.0] + a.alphas:
            with torch.no_grad():
                for k, v in keep.items(): own[k].copy_(v)
            apply(m, f, al); R[al] = {k: T.set_loss(m, v, tok) for k, v in ev.items()}
            print(line(f'{a.run} x{al}', R[al], R[0.0], group), flush=True)
        json.dump(R, open(f'{OT}/runs/{a.run}/mix.json', 'w'))
