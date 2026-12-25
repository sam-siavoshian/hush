"""Train one of Hush's lip models on the open corpus, on a CPU, resumably.

    python eval/r6_opentrain_train.py --name a --lr 1e-4 --layers frontend+norms --clips 3000 --evals 1000

Batches hold clips of nearly equal length, re-timed by a few percent to exactly the same number of frames (so no padding
and no masks). Two sets of weights are followed: the live ones and their running average (EMA). Every --evals clips both the
average's loss on fixed new-speaker clips and on ordinary video is written to runs/<name>/log.jsonl, and the average saved.
"""
import os, sys, json, time, argparse
import numpy as np
import cv2
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from concurrent.futures import ThreadPoolExecutor
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL, load_second_model
from hush.adapt import Tokenizer, to_input, trainable_names, _freeze_bn, normalize_text
from r6_opentrain_harvest import OT
import r6_opentrain_data as D
from r6_opentrain_fast import prepare, losses, clip_losses


def layer_names(model, layers):
    if layers == 'norms':          # embedding + every normalisation layer, the picture network untouched
        return [n for n in trainable_names(model, 'frontend+norms') if not n.startswith('encoder.frontend.')]
    if layers == 'encoder':        # everything that sees the picture; both decoders fixed
        return [n for n, _ in model.named_parameters() if n.startswith('encoder.')]
    return trainable_names(model, layers)


def light_augment(x, rng, mirrored=None):
    """hush.adapt's default for personal training: brightness, contrast, mirror (crop shift and time masks come later)."""
    x = x * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
        if mirrored is not None: mirrored.append(True)
    return np.ascontiguousarray(np.clip(x, 0, 255))


def geometry(x, rng):
    ang, sc = rng.uniform(-7, 7), rng.uniform(0.9, 1.12)
    M = cv2.getRotationMatrix2D((48, 48), ang, sc); M[:, 2] += rng.uniform(-3, 3, 2)
    return np.stack([cv2.warpAffine(f, M, (96, 96), borderMode=cv2.BORDER_REPLICATE) for f in x])


def batches(data, rng, frames=640, most=8):
    """One pass over the data in batches of about `frames` frames, clips of like length together, in random order."""
    key = np.array([c['n'] for c in data]) * rng.uniform(.96, 1.04, len(data)); order = np.argsort(key); out, cur = [], []
    for i in order:
        n = data[i]['n']
        if cur and ((len(cur) + 1) * n > frames or len(cur) >= most or n > 1.09 * data[cur[0]]['n']):
            out.append(cur); cur = []
        cur.append(int(i))
    if cur: out.append(cur)
    rng.shuffle(out)
    return out


def mix(web, clear, share, rng):
    """Webcam batches with clear ones put between them, so that about `share` of the clips seen are clear at any point."""
    out, w, c, k = [], 0, 0, 0
    for b in web:
        out.append(b); w += len(b)
        while clear and c < share * (w + c):
            if k == len(clear): k = 0; rng.shuffle(clear)
            out.append(clear[k]); c += len(clear[k]); k += 1
    return out


def make_batch(cs, tok, seed, damage, geom, own=None, how='own5'):
    """own: eval/r8_norm.py's Own; then a third value: how to turn each clip's picture features, from other clips drawn anew every time."""
    rng = np.random.default_rng(seed); T = int(np.median([c['n'] for c in cs])); xs, turns = [], []
    for c in cs:
        x = D.crops(c).astype(np.float32)
        t = np.clip(np.round(np.linspace(0, len(x) - 1, T) + 0).astype(int), 0, len(x) - 1); x = x[t]
        if geom and rng.random() < geom: x = geometry(x, rng)
        if damage: x = D.damage(x, rng, damage)
        flip = []; x = to_input(light_augment(x, rng, flip), rng)
        if own: turns.append(own.turn(c['id'], how, *seed, mirrored=len(flip)))
        for _ in range(2):         # time masks, as in personal training
            n = int(rng.integers(0, max(1, int(T * .08)) + 1))
            if n: s = int(rng.integers(0, T - n + 1)); x[:, s:s + n] = 0
        xs.append(x)
    if own: return torch.stack(xs), [tok(c['text']) for c in cs], [torch.from_numpy(np.stack(t))[:, None] for t in zip(*turns)]
    return torch.stack(xs), [tok(c['text']) for c in cs]


@torch.no_grad()
def set_loss(model, items, tok):
    """Mean loss per word piece over (crops, text) pairs."""
    model.eval(); s = []
    for c, t in items:
        y = tok(t); s.append(float(losses(model, to_input(c).unsqueeze(0), [y])[0]) / len(y))
    return s


def eval_sets(with_open=False, n_dev=240, n_ord=60, with_clear=False):
    """{set: [(crops, text)]}, {set: [group]}. dev: clips of held-out rooms, at most 4 a talk; the choice is made once and kept in
    idx/dev_eval.json, so every run is compared on the same clips. ordinary: CREMA-D. open: the benchmark's tuning part (only for finalists)."""
    f = f'{OT}/idx/dev_eval.json'; C = {c['id']: c for c in D.clips('dev')}
    if not os.path.exists(f):
        dev = {}; rng = np.random.default_rng(1)
        for c in C.values(): dev.setdefault(c['talk'], []).append(c)
        L = [c['id'] for t in sorted(dev) for c in [dev[t][i] for i in rng.permutation(len(dev[t]))[:4]]]
        json.dump([L[i] for i in rng.permutation(len(L))[:n_dev]], open(f, 'w'))
    want = json.load(open(f)); L = [C[i] for i in want if i in C]; out = {'dev': [(D.crops(c), c['text']) for c in L]}; group = {'dev': [c['talk'] for c in L]}
    if len(L) < len(want): print(f'{len(want) - len(L)} of {len(want)} held-out clips are not on this machine and are left out: losses are over the other {len(L)}')
    f = f'{OT}/crema.npz'
    if os.path.exists(f):
        z = np.load(f); names = sorted(k[2:] for k in z.files if k.startswith('x_'))[:n_ord]
        out['ordinary'] = [(z['x_' + k], str(z['t_' + k])) for k in names]; group['ordinary'] = [k[:4] for k in names]
    if with_clear:                                              # held-out clear video: at most 3 clips a film and 6 a person, chosen once
        f = f'{OT}/idx/clear_eval.json'; C = {c['id']: c for c in D.clips('clear-dev')}; W = json.load(open(f))
        out['clear'] = [(D.crops(C[i]), C[i]['text']) for i in sorted(W)]; group['clear'] = [W[i] for i in sorted(W)]
    if with_open:
        from eval import openbench
        O = openbench.load('dev'); out['open'] = [(c['crops'], c['text']) for c in O]; group['open'] = [c['speaker'] for c in O]
    return out, group


def clip_weights(data):
    """More weight on clips the untrained model reads badly although lips and text clearly belong together (0.5 to 2, mean 1)."""
    loss, margin = (np.array([c[k] for c in data]) for k in ('loss', 'margin'))
    w = np.where(margin > 1.5, np.clip(loss / np.median(loss), .5, 2), .5); return w / w.mean()


def base_model(which):
    rec = Recognizer(device='cpu', beam=5, fast=False)
    m = rec.model if which == 'main' else load_second_model(SECOND_MODEL, len(rec.token_list), rec.train_args)
    return prepare(m), Tokenizer(rec.token_list)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--model', default='main', choices=['main', 'second'])
    ap.add_argument('--layers', default='frontend+norms'); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--clips', type=int, default=3000)
    ap.add_argument('--evals', type=int, default=1000); ap.add_argument('--frames', type=int, default=640); ap.add_argument('--l2sp', type=float, default=0.0)
    ap.add_argument('--ema', type=float, default=0.99); ap.add_argument('--damage', type=float, default=0.0); ap.add_argument('--geom', type=float, default=0.0)
    ap.add_argument('--subset', type=int, default=0, help='only the first N talks'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--per-talk', type=int, default=0); ap.add_argument('--decay', type=int, default=1, help='1: learning rate falls to a tenth over the last 40%%')
    ap.add_argument('--hours', type=float, default=0, help='only the first talks, up to this many hours'); ap.add_argument('--hard', type=int, default=0, help='1: clip_weights')
    ap.add_argument('--teach', type=float, default=0.0, help='share of the targets taken from the two untrained models')
    ap.add_argument('--clear', type=float, default=0.0, help='share of the clips seen that are clear video (split "clear")')
    ap.add_argument('--hold', type=int, default=0, help='1: on clear clips the target is the untrained model\'s own output, not the text')
    ap.add_argument('--list', default='', help='only the training clips in this segment list')
    ap.add_argument('--own', default='', help="round 8 (eval/r8_norm.py): 'own5' or 'other5': picture features normalised with 5 other clips of the person (of another person); 'self': with the clip's own numbers; 'plain': the same clips and steps without")
    ap.add_argument('--warm', type=int, default=60, help='steps until the full learning rate')
    a = ap.parse_args(); torch.manual_seed(a.seed); torch.set_num_threads(int(os.environ.get('THREADS', 4)))
    run = f'{OT}/runs/{a.name}'; os.makedirs(run, exist_ok=True); json.dump(vars(a), open(f'{run}/args.json', 'w'))
    m, tok = base_model(a.model); names = layer_names(m, a.layers); P = dict(m.named_parameters())
    for n, p in P.items(): p.requires_grad = n in set(names)
    tr = [P[n] for n in names]; anchor = [p.detach().clone() for p in tr]; ema = [p.detach().clone() for p in tr]
    opt = torch.optim.AdamW(tr, lr=a.lr, weight_decay=0.0)
    data = [c for c in D.clips('train') if 0 < len(tok(c['text'])) < c['n']]
    if a.list:
        L = {f"{t['id']}#{s['k']}" for t in map(json.loads, open(a.list)) for s in t['segments'] if s['split'] == 'train'}; data = [c for c in data if c['id'] in L]
    if a.subset:
        ts = sorted({c['talk'] for c in data}, key=lambda t: hash_(t))[:a.subset]; data = [c for c in data if c['talk'] in set(ts)]
    if a.per_talk:
        cnt = {}; keep = []
        for c in data:
            cnt[c['talk']] = cnt.get(c['talk'], 0) + 1
            if cnt[c['talk']] <= a.per_talk: keep.append(c)
        data = keep
    if a.hours:
        ts = sorted({c['talk'] for c in data}, key=hash_); h = np.cumsum([sum(c['n'] for c in data if c['talk'] == t) for t in ts]) / 90000
        keep = set(ts[:int(np.searchsorted(h, a.hours)) + 1]); data = [c for c in data if c['talk'] in keep]
    own = None
    if a.own:
        from r8_norm import Own
        own = Own(); data = [c for c in data if c['id'] in own.who]
    web = len(data)
    if a.clear: data = data + [c for c in D.clips('clear') if 0 < len(tok(c['text'])) < c['n'] and (not own or c['id'] in own.who)]; print(web, 'webcam and', len(data) - web, 'clear clips', flush=True)
    original = [base_model(a.model)[0].eval()] if a.hold else []
    W = clip_weights(data) if a.hard else np.ones(len(data)); teachers = [base_model(w)[0].eval() for w in ('main', 'second')] if a.teach else []
    if own:                                                     # read afterwards by eval/r8_norm.py, both arms alike
        import r8_norm; front = m.encoder.frontend.forward; turned = {}; M, S = (torch.tensor(v).float() for v in (own.M, own.S))
        def forward(x):
            f = front(x)
            if a.own == 'plain': return f
            f = f.float()
            if a.own == 'self': mean, spread = r8_norm.itself(f, r8_norm.seen(x)); return (f - mean) / torch.maximum(spread, .1 * S) * S + M
            return f * turned['by'][0] + turned['by'][1]
        m.encoder.frontend.forward = forward
    ev = {} if own else eval_sets()[0]; st = dict(seen=0, step=0, ep=0, pos=0, t=0.0); ck = f'{run}/last.pt'
    def log(**k): open(f'{run}/log.jsonl', 'a').write(json.dumps(k) + '\n'); print({x: (round(y, 4) if isinstance(y, float) else y) for x, y in k.items()}, flush=True)
    def swap(ws):
        with torch.no_grad():
            for p, w in zip(tr, ws): t = p.detach().clone(); p.copy_(w); w.copy_(t)
    def evaluate():
        swap(ema); r = {k: set_loss(m, v, tok) for k, v in ev.items()}; swap(ema)
        return r
    if os.path.exists(ck):
        z = torch.load(ck, weights_only=False); opt.load_state_dict(z['opt']); st = z['st']
        with torch.no_grad():
            for p, w in zip(tr, z['w']): p.copy_(w)
            for p, w in zip(ema, z['ema']): p.copy_(w)
        del z                                                    # else a second copy of the weights stays in memory
    else:
        b = f'{OT}/runs/base_{a.model}.json'                    # the untrained model's losses, measured once
        r = {} if own else json.load(open(b)) if os.path.exists(b) else evaluate()
        if not own: json.dump(r, open(b, 'w'))
        json.dump(r, open(f'{run}/loss_0.json', 'w'))
        log(seen=0, clips_available=len(data), talks=len({c['talk'] for c in data}), hours=round(sum(c['n'] for c in data) / 90000, 2), trainable=sum(p.numel() for p in tr), **{k: float(np.mean(v)) for k, v in r.items()})
    t0 = time.time() - st['t']; acc = []
    ex = ThreadPoolExecutor(2)
    while st['seen'] < a.clips:
        B = batches(data[:web], np.random.default_rng([a.seed, st['ep']]), a.frames); jobs = {}
        if a.clear:
            rng = np.random.default_rng([a.seed, st['ep'], 7]); B = mix(B, [[web + i for i in b] for b in batches(data[web:], rng, a.frames)], a.clear, rng)
        while st['pos'] < len(B) and st['seen'] < a.clips:
            for j in range(st['pos'], min(st['pos'] + 3, len(B))):
                if j not in jobs: jobs[j] = ex.submit(make_batch, [data[i] for i in B[j]], tok, [a.seed, st['ep'], j], a.damage, a.geom, own if a.own not in ('plain', 'self') else None, a.own)
            x, ys, *by = jobs.pop(st['pos']).result(); w = torch.tensor(W[B[st['pos']]], dtype=torch.float32); m.train(); _freeze_bn(m)
            if by: turned['by'] = by[0]
            f = st['seen'] / a.clips; lr = a.lr * min(1, (st['step'] + 1) / a.warm) * (1 if not a.decay or f < .6 else 1 - .9 * (f - .6) / .4)
            for g in opt.param_groups: g['lr'] = lr
            if a.hold and B[st['pos']][0] >= web: loss = clip_losses(m, x, ys, original, share=1.0, agree=0.0, ctc_weight=0.0).mean()
            else: loss = (clip_losses(m, x, ys, teachers, a.teach) * w).mean() if a.hard or a.teach else losses(m, x, ys)[0]
            if a.l2sp: loss = loss + a.l2sp * sum(((p - q) ** 2).sum() for p, q in zip(tr, anchor))
            opt.zero_grad(); loss.backward()
            if not torch.isfinite(loss): raise RuntimeError('diverged')
            torch.nn.utils.clip_grad_norm_(tr, 5.0); opt.step(); d = min(a.ema, (1 + st['step']) / (10 + st['step']))
            with torch.no_grad(): torch._foreach_lerp_(ema, [p.detach() for p in tr], 1 - d)
            acc.append(float(loss.detach()) / np.mean([len(y) for y in ys])); before = st['seen'] // a.evals
            st['seen'] += len(ys); st['step'] += 1; st['pos'] += 1; st['t'] = time.time() - t0
            if st['seen'] // a.evals != before or st['seen'] >= a.clips:
                r = evaluate(); json.dump(r, open(f'{run}/loss_{st["seen"]}.json', 'w'))
                log(seen=st['seen'], train=float(np.mean(acc)), minutes=round(st['t'] / 60, 1), **{k: float(np.mean(v)) for k, v in r.items()}); acc = []
                torch.save({n: w.half() for n, w in zip(names, ema)}, f'{run}/ema_{st["seen"]}.pt')
                torch.save(dict(opt=opt.state_dict(), st=st, w=[p.detach() for p in tr], ema=ema), ck + '.tmp'); os.replace(ck + '.tmp', ck)
        if st['pos'] >= len(B): st['ep'] += 1; st['pos'] = 0


def hash_(t):
    import hashlib
    return hashlib.md5(t.encode()).hexdigest()


if __name__ == '__main__':
    main()
