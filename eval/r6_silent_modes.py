"""Ways to use N voiced and M voiceless clips of a new user, on a real mode change (voiced -> whispered, 10 speakers).
For each held-out speaker and item fold: a reader trained on other people's VOICED clips; then calibration on the speaker's
own clips of other items; test on the speaker's whispered (and voiced) clips of unseen items.
  python eval/r6_silent_modes.py --layer l6 --m 20 --n 100 --out tag [--speakers A,B]
Arms: base | mean, linear: map whispered features to voiced ones, from M pairs, no labels | N: voiced clips | W: whispered |
NW: both mixed | NthenW: voiced, then whispered | NWmark: both, with a mode marker | NWdtw: both, plus the voiced repeat's
frame-by-frame reading as target for the whispered take, time-warped | Wself: M whispered clips labelled by what the N-trained
reader reads in their voiced repeat (no text needed)."""
import sys, os, argparse, json, copy; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F, multiprocessing as mp
import r6_silent_lib as W
from hush.silent import fit_mode_map, apply_mode_map, dtw
ap = argparse.ArgumentParser(); ap.add_argument('--layer', default='l6'); ap.add_argument('--m', type=int, default=20); ap.add_argument('--n', type=int, default=100); ap.add_argument('--out', default='x')
ap.add_argument('--epochs', type=int, default=25); ap.add_argument('--fe', type=int, default=12); ap.add_argument('--flr', type=float, default=1e-3); ap.add_argument('--speakers', default=None); ap.add_argument('--np', type=int, default=4)
ap.add_argument('--arms', default='base,mean,linear,N,W,NW,NthenW,NWmark,NWdtw,Wself'); ap.add_argument('--klw', type=float, default=1.0); ap.add_argument('--folds', type=int, default=4); ap.add_argument('--rep', type=int, default=0, help='times each whispered clip is repeated in the mix; 0 = until they balance the voiced ones'); a = ap.parse_args()
MDL = '/home/user/data/avw_heads'


def fit_dtw(head, data, pairs, vocab, epochs, lr):
    """CTC on all clips; on whispered clips also KL to the (frozen) voiced reading of the same item, warped in time."""
    teach = copy.deepcopy(head).eval(); tgt = {}
    with torch.no_grad():
        for w, n in pairs:
            ia, ib = dtw(w['x'].numpy(), n['x'].numpy()); p = teach(n['x'][None], torch.tensor([len(n['x'])]))[0].exp()
            t = torch.zeros(len(w['x']), p.shape[1]); c = torch.zeros(len(w['x']), 1)
            t.index_add_(0, torch.tensor(ia), p[torch.tensor(ib)]); c.index_add_(0, torch.tensor(ia), torch.ones(len(ia), 1)); tgt[w['item']] = t / c
    torch.manual_seed(0); rng = np.random.default_rng(0); head.train(); opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    for _ in range(epochs):
        o = rng.permutation(len(data))
        for i in range(0, len(o), 8):
            loss = 0
            for j in o[i:i + 8]:
                d = data[j]; lp = head(d['x'][None], torch.tensor([len(d['x'])]))
                loss = loss + F.ctc_loss(lp.transpose(0, 1), torch.tensor([[vocab[u] for u in d['u']]]), torch.tensor([len(d['x'])]), torch.tensor([len(d['u'])]), zero_infinity=True)
                if d['mode'] == 'whisper' and d['item'] in tgt: loss = loss + a.klw * F.kl_div(lp[0], tgt[d['item']], reduction='batchmean')
            opt.zero_grad(); (loss / 8).backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0); opt.step()
    return head.eval()


def job(x):
    spk, k = x; torch.set_num_threads(1); f = f'{MDL}/{a.layer}_{len(S)}_{spk}_{k}.pt'; dim = D[0]['x'].shape[1]; base = W.Head(dim, len(V) + 1)
    if os.path.exists(f): base.load_state_dict(torch.load(f)); base.eval()
    else:
        W.fit(base, [d for d in D if d['spk'] != spk and W.fold(d['item']) != k and d['mode'] == 'normal'], V, a.epochs, 2e-3); torch.save(base.state_dict(), f)
    me = {(d['mode'], d['item']): d for d in D if d['spk'] == spk}; ok = [i for i in range(1, 204) if W.fold(i) != k and ('normal', i) in me and ('whisper', i) in me]
    ph = [i for i in ok if i > 103]; r = np.random.default_rng(k); ph = [ph[i] for i in r.permutation(len(ph))]; rest = [i for i in ok if i <= 103]; rest = [rest[i] for i in r.permutation(len(rest))]
    order = ph + rest; wi = [me['whisper', i] for i in order[:a.m]]; ni = [me['normal', i] for i in order[:a.n]]; pairs = [(me['whisper', i], me['normal', i]) for i in order[:a.m]]
    te = [d for d in D if d['spk'] == spk and W.fold(d['item']) == k]; res = {}
    ft = lambda h, data, **q: W.fit(copy.deepcopy(h), data, V, a.fe, a.flr, bs=8, **q)

    def put(arm, h, tst=None, **q):
        for d, y in zip(te, W.read(h, tst or te, INV, **q)): res.setdefault((spk, d['item'], d['mode'], len(d['u'])), {})[arm] = W.dist(d['u'], y)
    arms = a.arms.split(','); put('base', base); hN = None
    for kind in ('mean', 'linear'):
        if kind in arms:
            m = fit_mode_map([w['x'].numpy() for w, _ in pairs], [n['x'].numpy() for _, n in pairs], kind)
            put(kind, base, [dict(d, x=torch.from_numpy(apply_mode_map(m, d['x'].numpy())).float()) if d['mode'] == 'whisper' else d for d in te])
    if {'N', 'NthenW', 'Wself'} & set(arms): hN = ft(base, ni); put('N', hN)
    if 'W' in arms: put('W', ft(base, wi))
    if 'NW' in arms: put('NW', ft(base, ni + wi * (a.rep or max(1, round(len(ni) / len(wi))))))
    if 'NthenW' in arms: put('NthenW', ft(hN, wi))
    if 'NWmark' in arms:
        h = W.Head(dim, len(V) + 1, markers=2); h.load_state_dict(base.state_dict(), strict=False); put('NWmark', ft(h, ni + wi * (a.rep or max(1, round(len(ni) / len(wi)))), use_mode=True), use_mode=True)
    if 'NWdtw' in arms: put('NWdtw', fit_dtw(copy.deepcopy(hN or base), ni[:a.m] + wi, pairs, V, a.fe, a.flr))
    if 'Wself' in arms:
        ps = [dict(w, u=u) for (w, _), u in zip(pairs, W.read(hN, [n for _, n in pairs], INV)) if u and len(u) + 1 < len(w['x'])]
        put('Wself', ft(hN, ps) if ps else hN)
    return res


if __name__ == '__main__':
    os.makedirs(MDL, exist_ok=True); D = W.load(a.layer, a.speakers and a.speakers.split(',')); V = {u: i + 1 for i, u in enumerate(sorted({u for d in D for u in d['u']}))}; INV = {i: u for u, i in V.items()}
    S = sorted({d['spk'] for d in D}); R = {}
    with mp.Pool(a.np) as p:
        for r in p.imap_unordered(job, [(s, k) for s in S for k in range(a.folds)]): R.update(r)
    json.dump([(*k, v) for k, v in R.items()], open(f'/home/user/data/avw_modes_{a.out}.json', 'w'))
    for part, test in (('phrases', lambda i: i > 103), ('all', lambda i: True)):
        for mode in ('whisper', 'normal'):
            rows = [(s, i, e, n) for (s, i, m, n), e in R.items() if m == mode and test(i)]; w = sum(r[3] for r in rows)
            print(f'== {a.out} layer {a.layer} N {a.n} M {a.m}: {part} {mode}, {len(S)} speakers, {len(rows)} clips, {w} units')
            for arm in rows[0][2]:
                d, lo, hi, per = W.boot(rows, arm, 'base'); print(f'  {arm:<8} {100 * sum(r[2][arm] for r in rows) / w:5.1f}%  vs base {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  better for {sum(x < 0 for x in per.values())}/{len(per)}')
