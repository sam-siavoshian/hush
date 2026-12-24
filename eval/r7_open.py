"""Round 7, T3: is a generative model's evidence new? Plan: docs/research/r7_open.md. Texts and lists stay outside git (R7, default /home/user/data/r7).
Needs r6/opentrain's clips and its files (OPENTRAIN: a checkout of that branch).

  python eval/r7_open.py feats                    # front-end features of the training, tuning and open benchmark clips
  python eval/r7_open.py train NAME [--k 32 ...]  # one variant; resumable
  python eval/r7_open.py lda                      # directions for the variant lda, from the phoneme reader's alignments
  python eval/r7_open.py tune NAME ...            # share of tuning pairs in which the true text wins
  python eval/r7_open.py ctc                      # for comparison: a discriminative phoneme reader on the same features and pairs
  python eval/r7_open.py passes NAME              # hearing after every pass (a run trained with --keep)
  python eval/r7_open.py ask NAME LISTS.jsonl     # the question, once: open benchmark, dev"""
import argparse, glob, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
import torch
R7 = os.environ.get('R7', '/home/user/data/r7'); OPENTRAIN = os.environ.get('OPENTRAIN', '/home/user/opentrain'); F = f'{R7}/feats'; LM = .15      # LM: weight of the language model in the vote


def meta(part): return json.load(open(f'{F}/{part}.json'))
def feats(part): return np.load(f'{F}/{part}.npy', mmap_mode='r')


def make_feats():
    """{part}.npy: all frames after each other, 16 bits; {part}.json: [{id, who, text, a, n}]"""
    import importlib.util
    os.makedirs(F, exist_ok=True); sys.path[:0] = [OPENTRAIN + '/eval']; torch.set_num_threads(4)
    from hush.recognizer import Recognizer
    from hush.adapt import to_input
    import r6_opentrain_data as D
    from r6_opentrain_fast import prepare
    from eval.openbench import load
    rec = Recognizer(device='cpu', beam=5, fast=False); m = prepare(rec.model).eval()
    def ot(s): return [(c['id'], c['talk'], c['text'], lambda c=c: D.crops(c)) for c in sorted(D.clips(s), key=lambda c: c['id'])]
    def ob(): return [(c['id'], c['speaker'], c['text'], lambda c=c: c['crops']) for c in load('dev')]
    for part, get in (('dev', lambda: ot('dev')), ('train', lambda: ot('train')), ('open', ob)):
        if os.path.exists(f'{F}/{part}.json'): continue
        t0 = time.time(); C = get(); X, M, a = [], [], 0
        for i, who, text, crops in C:
            with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16): x = m.encoder.frontend(to_input(crops()).unsqueeze(0))[0]
            x = x.float().numpy().astype(np.float16); X.append(x); M.append(dict(id=i, who=who, text=text, a=a, n=len(x))); a += len(x)
        np.save(f'{F}/{part}.npy', np.concatenate(X)); json.dump(M, open(f'{F}/{part}.json', 'w')); print(part, len(M), 'clips', a, 'frames', round(time.time() - t0), 's', flush=True)


def directions(k):
    """Principal components of the training frames, each clip's mean taken off; scaled to variance 1."""
    p = f'{F}/pca.npz'
    if not os.path.exists(p):
        X, C = feats('train'), np.zeros((512, 512)); n = 0
        for c in meta('train'): x = X[c['a']:c['a'] + c['n']].astype(np.float64); x -= x.mean(0); C += x.T @ x; n += len(x)
        w, v = np.linalg.eigh(C / n); np.savez(p, w=w[::-1], v=v[:, ::-1])
    z = np.load(p); print(f'{k} directions hold {100 * z["w"][:k].sum() / z["w"].sum():.0f}% of the variance'); return (z['v'][:, :k] / np.sqrt(z['w'][:k])).astype(np.float32)


def data(part, P):
    X, out = feats(part), []
    for c in meta(part): x = X[c['a']:c['a'] + c['n']].astype(np.float32); out.append(torch.from_numpy((x - x.mean(0)) @ P))
    return out


def load_model(name, file='best'):
    from eval.r7_open_model import Explain
    z = torch.load(f'{R7}/runs/{name}/{file}.pt', weights_only=False); m = Explain(**z['cfg']); m.load_state_dict(z['sd']); return m.eval(), z['P'], z


def batches(L, frames, rng):
    order = np.argsort(np.array(L) + rng.uniform(0, 12, len(L))); out, b = [], []
    for i in order:
        if b and max(L[j] for j in b + [i]) * (len(b) + 1) > frames: out.append(b); b = []
        b.append(int(i))
    out.append(b); rng.shuffle(out); return out


def likelihood(m, X, Y):
    """log p per clip, no gradient"""
    from eval.r7_open_model import pad
    m.eval(); s = np.zeros(len(X)); rng = np.random.default_rng(0)
    with torch.no_grad():
        for b in batches([len(x) for x in X], 4000, rng): s[b] = m(*pad([X[i] for i in b], [Y[i] for i in b])).numpy()
    return s


def guides(Y, keep):
    from eval.r7_open_model import rough
    r = Reader(); r.load_state_dict(torch.load(f'{R7}/runs/ctc/best.pt')); r.eval(); X = data('train', directions(32)); out = []
    for i, y in zip(keep, Y):
        with torch.no_grad(): out.append(rough(r(X[i][None])[0].numpy(), y.numpy()))
    print(sum(g is None for g in out), 'clips without a guide'); return out


def band(G, T, N, states, width):
    """(B,T,N): states no further than width phonemes from the guide"""
    out = torch.ones(len(G), T, N, dtype=torch.bool); n = (torch.arange(N) + .5) / states - .5
    for b, g in enumerate(G):
        if g is not None: out[b, :len(g)] = (n[None] - torch.from_numpy(g).float()[:, None]).abs() <= width
    return out


def train(argv):
    from eval.r7_open_model import Explain, pad, phones, scores
    ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('--k', type=int, default=32); ap.add_argument('--ar', type=int, default=2); ap.add_argument('--person', type=int, default=16)
    ap.add_argument('--states', type=int, default=1); ap.add_argument('--hidden', type=int, default=256); ap.add_argument('--drop', type=float, default=.1); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lda', action='store_true'); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--guide', type=int, default=0, help='first passes in which only alignments near the phoneme reader\'s count'); ap.add_argument('--context', type=int); ap.add_argument('--keep', action='store_true', help='keep the weights of every pass'); ap.add_argument('--width', type=float, default=3.5); a = ap.parse_args(argv)
    torch.set_num_threads(a.threads); torch.manual_seed(0); run = f'{R7}/runs/{a.name}'; os.makedirs(run, exist_ok=True)
    P = np.load(f'{F}/lda.npy') if a.lda else directions(a.k); cfg = dict(k=P.shape[1], hidden=a.hidden, ar=a.ar, person=a.person, states=a.states, drop=a.drop, context=a.context)
    X, Y = data('train', P), [torch.tensor(phones(c['text'])) for c in meta('train')]; Xd, Yd = data('dev', P), [torch.tensor(phones(c['text'])) for c in meta('dev')]
    keep = [i for i in range(len(X)) if 3 * len(X[i]) >= len(Y[i]) * a.states]; near = guides([Y[i] for i in keep], keep) if a.guide else None; X, Y = [X[i] for i in keep], [Y[i] for i in keep]; nd = sum(map(len, Xd)); who = [c['who'] for c in meta('dev')]
    m = Explain(**cfg); opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=.01); st = dict(ep=0, best=-1e9, bad=0, t=0.); ck = f'{run}/last.pt'
    if os.path.exists(ck): z = torch.load(ck, weights_only=False); m.load_state_dict(z['sd']); opt.load_state_dict(z['opt']); st = z['st']; del z
    print(a.name, sum(p.numel() for p in m.parameters()), 'numbers;', len(X), 'clips', sum(map(len, X)), 'frames', flush=True)
    while st['ep'] < a.epochs and st['bad'] < 5:
        t0 = time.time(); m.train(); tot = 0
        for g in opt.param_groups: g['lr'] = a.lr * .5 ** st.get('cuts', 0)
        for b in batches([len(x) for x in X], 2000, np.random.default_rng(st['ep'])):
            x, l, y = pad([X[i] for i in b], [Y[i] for i in b]); loss = -m(x, l, y, near=band([near[i] for i in b], x.shape[1], y.shape[1] * a.states, a.states, a.width) if st['ep'] < a.guide else None).sum() / l.sum(); opt.zero_grad(); loss.backward()
            if not torch.isfinite(loss): raise RuntimeError('diverged')
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.); opt.step(); tot += float(loss.detach()) * int(l.sum())
        s = likelihood(m, Xd, Yd).sum() / nd; hear = strangers(lambda x, t: scores(m, x, t), Xd, who, Yd, 5, 4, False); st['ep'] += 1; st['t'] += time.time() - t0
        if a.keep: torch.save(dict(sd=m.state_dict(), cfg=cfg, P=P, ep=st['ep'], dev=s), f'{run}/pass{st["ep"]}.pt')
        if hear > st.get('hear', 0): st['hear'], st['bad'] = hear, 0; torch.save(dict(sd=m.state_dict(), cfg=cfg, P=P, ep=st['ep'], dev=s), f'{run}/best.pt')      # not the likelihood: it kept rising while the hearing got worse
        elif st['ep'] > a.guide: st['bad'] += 1
        if s > st['best'] + 1e-3: st['best'] = s
        elif st['ep'] > a.guide + 1: st['cuts'] = st.get('cuts', 0) + 1
        torch.save(dict(sd=m.state_dict(), opt=opt.state_dict(), st=st), ck); r = dict(ep=st['ep'], train=round(-tot / sum(map(len, X)), 4), dev=round(float(s), 4), strangers=round(float(hear), 1), minutes=round(st['t'] / 60, 1)); open(f'{run}/log.jsonl', 'a').write(json.dumps(r) + '\n'); print(r, flush=True)


def lda():
    """Directions that best separate the phonemes, each frame named by the phoneme reader's path through the true text"""
    from eval.r7_open_model import phones
    X = feats('train'); W, B, n = np.zeros((512, 512)), {}, {}; M = meta('train'); Y = [torch.tensor(phones(c['text'])) for c in M]
    for c, y, g in zip(M, Y, guides(Y, range(len(M)))):
        if g is None: continue
        q = y.numpy()[np.round(g).astype(int)[:c['n']]]; f = X[c['a']:c['a'] + c['n']].astype(np.float64); f -= f.mean(0); W += f.T @ f
        for k in np.unique(q): B[k] = B.get(k, 0) + f[q == k].sum(0); n[k] = n.get(k, 0) + (q == k).sum()
    S = sum(np.outer(B[k], B[k]) / n[k] for k in B); W -= S; N = sum(n.values())
    from scipy.linalg import eigh
    w, v = eigh(S / N, W / N + 1e-3 * np.trace(W / N) / 512 * np.eye(512)); v = v[:, ::-1][:, :32]; np.save(f'{F}/lda.npy', (v / np.sqrt(np.einsum('ij,ik,kj->j', v, (W + S) / N, v))).astype(np.float32)); print('eigenvalues', w[::-1][:32:4].round(3))


def share(win, who, n=4000):
    """Mean share in percent and its 95% interval, whole people drawn again"""
    G = sorted(set(who)); who = np.array(who); s, k = (np.array([f(win[who == g]) for g in G]) for f in (np.sum, len)); j = np.random.default_rng(0).integers(0, len(G), (n, len(G)))
    return 100 * win.mean(), *np.percentile(100 * s[j].sum(1) / k[j].sum(1), [2.5, 97.5])


def wins(d): return np.where(d > 0, 1., np.where(d < 0, 0., .5))


def readings():
    """The untrained vote's reading of every tuning clip (r6_deep), in the order of meta('dev')"""
    H = {}
    for f in glob.glob('/home/user/data/ot/deep/words/*.jsonl'):
        for r in map(json.loads, open(f)):
            if r['run'] == 'base': H[r['i']] = r
    M = meta('dev'); assert all(H[i]['talk'] == c['who'] and H[i]['n'] == len(c['text'].split()) or abs(H[i]['n'] - len(c['text'].split())) < 6 for i, c in enumerate(M)); return [H[i] for i in range(len(M))]


def pairs(P):
    """[(clip, true text, reading)] in phonemes, only where they differ"""
    from eval.r7_open_model import phones
    M, H = meta('dev'), readings(); out = []
    for i, (c, h) in enumerate(zip(M, H)):
        a, b = phones(c['text']), phones(h['hyp'])
        if h['err'] and a != b: out.append((i, a, b))
    return out, [c['who'] for c in M], data('dev', P)


def margins(m, Q, who, X, foreign=8):
    """log p(video | a) - log p(video | b) for the own video and for foreign ones nearest in length"""
    from eval.r7_open_model import scores
    own, other = [], []
    for i, a, b in Q:
        s = scores(m, X[i], [a, b]); own.append(s[0] - s[1]); near = sorted((j for j in range(len(X)) if who[j] != who[i]), key=lambda j: (abs(len(X[j]) - len(X[i])), j))[:foreign]
        other.append([float(np.subtract(*scores(m, X[j], [a, b]))) for j in near])
    return np.array(own), np.array(other)


def report(own, other, who, dn, title):
    t = own - other.mean(1) if other.size else own; line = lambda n, d, w: print(f'  {n:34s}{len(d):5d} pairs  %.1f%% [%.1f, %.1f]' % share(wins(d), w))
    print(title); line('raw', own, who); line('corrected', t, who); print(f'  {"foreign videos":34s}{other.size:5d} pairs  {100 * wins(other).mean():.1f}%')
    for n, on in (('first text shorter', dn < 0), ('equal length', dn == 0), ('first text longer', dn > 0)):
        if on.sum() > 4: line(n + ', raw', own[on], np.array(who)[on]); line(n + ', corrected', t[on], np.array(who)[on])


def duration():
    """log p(frames | number of phonemes), fitted on the training clips: a straight line, variance growing with the number"""
    from eval.r7_open_model import phones
    M = meta('train'); T = np.array([c['n'] for c in M], float); N = np.array([sum(p > 1 for p in phones(c['text'])) for c in M], float); W = 1 / np.sqrt(N); k = np.linalg.lstsq(np.stack([N, np.ones(len(N))], 1) * W[:, None], T * W, rcond=None)[0]
    v = np.mean((T - k[0] * N - k[1]) ** 2 / N); return lambda t, y: (lambda n: -.5 * ((t - k[0] * n - k[1]) ** 2 / (v * n) + np.log(v * n)))(max(1, sum(p > 1 for p in y)))


def beside(Q, X, who, own, title):
    """The same pairs judged by duration alone and by the phoneme reader; the generative model against each, paired"""
    d = duration(); r = Reader(); r.load_state_dict(torch.load(f'{R7}/runs/ctc/best.pt')); r.eval(); P = directions(32); R = {'duration alone': np.array([d(len(X[i]), a) - d(len(X[i]), b) for i, a, b in Q])}
    R['phoneme reader (CTC)'] = np.array([float(np.subtract(*r.scores(X[i], [a, b]))) for i, a, b in Q]); against(R, own, who, title); return R


def against(R, own, who, title):
    print(title)
    for k, v in R.items(): print(f'  {k:34s}%.1f%% [%.1f, %.1f]   generative minus this: %+.1f [%+.1f, %+.1f]' % (*share(wins(v), who), *share(wins(own) - wins(v), who)))


def skipped(m, X, Q):
    """How often the best path of the first text passes over a phoneme that the second text does not have there"""
    import difflib
    from eval.r7_open_model import align
    n = k = 0
    for i, a, b in Q:
        seen = set((align(m, X[i], torch.tensor(a))[0] // m.states).tolist())
        for op, p, q, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op in ('replace', 'delete'): z = [j for j in range(p, q) if a[j] > 1]; n += len(z); k += sum(j not in seen for j in z)
    print(f'  phonemes that tell the two texts apart: {n}, passed over by the best path: {100 * k / max(n, 1):.0f}%')


def strangers(score, X, who, Y, every=2, near=4, show=True):
    """Does it hear anything at all? The true text against other people's sentences with as many phonemes (one more or less)"""
    d, w = [], []
    for i in range(0, len(Y), every):
        J = [j for j in sorted((j for j in range(len(Y)) if who[j] != who[i]), key=lambda j: (abs(len(Y[j]) - len(Y[i])), j))[:near] if abs(len(Y[j]) - len(Y[i])) < 2]
        if J: s = score(X[i], [list(map(int, Y[j])) for j in [i] + J]); d += list(s[0] - s[1:]); w += [who[i]] * len(J)
    if show is None: return np.array(d), w
    if not show: return 100 * wins(np.array(d)).mean()
    print(f'  {"true text against strangers":34s}{len(d):5d} pairs  %.1f%% [%.1f, %.1f]' % share(wins(np.array(d)), w))


def tune(names):
    from eval.r7_open_model import phones, scores
    torch.set_num_threads(4)
    for n in names:
        m, P, z = load_model(n); Q, who, X = pairs(P); own, other = margins(m, Q, who, X); np.savez(f'{R7}/runs/{n}/tune.npz', own=own, other=other); strangers(lambda x, t: scores(m, x, t), X, who, [phones(c['text']) for c in meta('dev')])
        report(own, other, [who[i] for i, _, _ in Q], np.array([len(a) - len(b) for _, a, b in Q]), f'{n}: epoch {z["ep"]}, tuning likelihood {z["dev"]:.3f} a frame; true text against the reading'); skipped(m, X, Q)
        beside(Q, data('dev', directions(32)), [who[i] for i, _, _ in Q], own, '  the same pairs, judged by others')


def passes(name):
    """Hearing after every pass, on held-out clips; each change against the pass before is paired over the same clips"""
    from eval.r7_open_model import phones, scores
    torch.set_num_threads(4); M = meta('dev'); Y = [phones(c['text']) for c in M]; who = [c['who'] for c in M]; old = None; X = None
    for e in range(1, 1 + len(glob.glob(f'{R7}/runs/{name}/pass*.pt'))):
        m, P, z = load_model(name, f'pass{e}'); X = X or data('dev', P); d, w = strangers(lambda x, t: scores(m, x, t), X, who, Y, 2, 4, None)
        print(f'pass {e:2d}  likelihood {z["dev"]:.3f}  strangers %.1f%% [%.1f, %.1f]' % share(wins(d), w), '' if old is None else '  change %+.1f [%+.1f, %+.1f]' % share(wins(d) - wins(old), w), flush=True); old = d


class Reader(torch.nn.Module):
    """For comparison: p(phonemes | features) by CTC, about as many numbers as Explain; sees 4 x 5 frames around each"""
    def __init__(self, k=32, h=192, drop=.1):
        super().__init__(); from eval.r7_open_model import V
        nn = torch.nn; self.i = nn.Conv1d(k, h, 5, padding=2); self.c = nn.ModuleList(nn.Conv1d(h, h, 5, padding=2) for _ in range(3)); self.d = nn.Dropout(drop); self.o = nn.Linear(h, 2 * V); self.V = V

    def forward(self, x):
        """(B,T,K) -> (B,2T,V) log chances: two steps a frame, because fast speech has more phonemes than frames"""
        g = torch.nn.functional.gelu; h = self.d(g(self.i(x.transpose(1, 2))))
        for c in self.c: h = h + self.d(g(c(h)))
        return self.o(h.transpose(1, 2)).view(len(x), -1, self.V).log_softmax(-1)

    def scores(self, x, texts):
        y = [[p for p in t if p > 1] for t in texts]; lp = self(x[None])[0][:, None].expand(-1, len(y), -1); L = torch.tensor([len(t) for t in y])
        return -torch.nn.functional.ctc_loss(lp, torch.tensor(sum(y, [])), torch.full((len(y),), len(lp)), L, reduction='none').double().detach().numpy()


def ctc():
    from eval.r7_open_model import phones
    torch.set_num_threads(4); torch.manual_seed(0); P = directions(32); sets = {s: (data(s, P), [torch.tensor([p for p in phones(c['text']) if p > 1]) for c in meta(s)]) for s in ('train', 'dev')}
    m = Reader(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.01); best = 1e9; bad = 0; run = f'{R7}/runs/ctc'; os.makedirs(run, exist_ok=True); print(sum(p.numel() for p in m.parameters()), 'numbers')
    def loss(X, Y, b):
        x = torch.nn.utils.rnn.pad_sequence([X[i] for i in b], True)
        return torch.nn.functional.ctc_loss(m(x).transpose(0, 1), torch.cat([Y[i] for i in b]), torch.tensor([2 * len(X[i]) for i in b]), torch.tensor([len(Y[i]) for i in b]), reduction='sum', zero_infinity=True)
    for ep in range(60):
        X, Y = sets['train']; m.train()
        for b in batches([len(x) for x in X], 4000, np.random.default_rng(ep)): l = loss(X, Y, b) / sum(len(Y[i]) for i in b); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.); opt.step()
        X, Y = sets['dev']; m.eval()
        with torch.no_grad(): d = sum(float(loss(X, Y, b)) for b in batches([len(x) for x in X], 8000, np.random.default_rng(0))) / sum(map(len, Y))
        if d < best - 1e-3: best, bad = d, 0; torch.save(m.state_dict(), f'{run}/best.pt')
        else: bad += 1
        if bad == 4: break
    m.load_state_dict(torch.load(f'{run}/best.pt')); m.eval(); Q, who, X = pairs(P); s = lambda j, a, b: float(np.subtract(*m.scores(X[j], [a, b])))
    report(np.array([s(i, a, b) for i, a, b in Q]), np.zeros((len(Q), 0)), [who[i] for i, _, _ in Q], np.array([len(a) - len(b) for _, a, b in Q]), f'phoneme reader (CTC): epoch {ep - bad + 1}, tuning loss {best:.3f} a phoneme')


def lists(path):
    """Per open benchmark dev clip: phonemes, errors and vote score of each sentence in the vote's list, in its order"""
    from eval.openbench import edits, meta as om, normalize
    from eval.r6_wildvsr import spelled
    from eval.r7_open_model import phones
    n = lambda t: normalize(spelled(t)); L = {x['id']: x for x in map(json.loads, open(path))}; out = []
    ref = {c['id']: c['text'] for c in om('dev')}
    for c in meta('open'): v = L[c['id']]['lists']['vote']; out.append(dict(id=c['id'], who=c['who'], w=len(n(ref[c['id']]).split()), e=[edits(n(ref[c['id']]), n(h[0])) for h in v], y=[phones(h[0]) for h in v], s=[h[1] for h in v], part=[h[2] for h in v]))
    return out


def ask(name, path):
    torch.set_num_threads(4); m, P, _ = load_model(name); C, X = lists(path), data('open', P); who = [c['who'] for c in C]; print(name, len(C), 'clips', len(set(who)), 'speakers;', sum(bool(c['e']) and c['e'][0] > 0 for c in C), 'read wrong')
    wrong, right, same = [], [], 0
    for i, c in enumerate(C):
        if not c['e']: continue
        if c['e'][0] == 0: j = next((j for j, e in enumerate(c['e']) if e > 0), None); pair, to = (0, j), right
        else: j = int(np.argmin(c['e'])); j = j if c['e'][j] < c['e'][0] else None; pair, to = (j, 0), wrong
        if j is None: continue
        a, b = (c['y'][q] for q in pair); part = {k: c['part'][pair[0]][k] - c['part'][pair[1]][k] for k in c['part'][0]}; part['vote without language model'] = c['s'][pair[0]] - c['s'][pair[1]] - LM * part['lm']
        if a == b: same += 1; continue
        to.append((i, a, b, part))
    print(same, 'pairs with the same phonemes left out')
    for q, t in ((wrong, 'THE QUESTION: vote wrong; the better sentence against the chosen one'), (right, 'CONTROL: vote right; its sentence against the best rival')):
        parts = [x[3] for x in q]; q = [x[:3] for x in q]; own, other = margins(m, q, who, X); np.savez(f'{R7}/runs/{name}/ask_{"w" if "QUESTION" in t else "r"}.npz', own=own, other=other, i=[x[0] for x in q]); report(own, other, [who[x[0]] for x in q], np.array([len(a) - len(b) for _, a, b in q]), t); w = [who[x[0]] for x in q]; skipped(m, X, q)
        beside(q, data('open', directions(32)), w, own, '  the same pairs, judged by others'); against({k: np.array([p[k] for p in parts]) for k in parts[0]}, own, w, '  the same pairs, judged by parts of the vote (they helped to choose, so on the first pairs they start behind)')


if __name__ == '__main__':
    c, a = sys.argv[1], sys.argv[2:]
    if c == 'feats': make_feats()
    elif c == 'train': train(a)
    elif c == 'lda': lda()
    elif c == 'tune': tune(a)
    elif c == 'ctc': ctc()
    elif c == 'passes': passes(*a)
    elif c == 'ask': ask(*a)
