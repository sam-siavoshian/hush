"""Mouth-activity detector, step 3: train small causal models on the tick features and compare the kinds of input.

  python eval/r6_activity_train.py lm|lmbs|crop|fe [--seed 0] [--steps 3000] [--tag x] [--data cremad,nasa,lombard]
lm: landmark tracks; lmbs: landmarks + MediaPipe's mouth blendshapes; crop: a tiny CNN on 48x48 mouth crops;
fe: the first layers of the lip model (512 numbers per frame, eval/r6_activity_fe.py), available 8 ticks late when streaming.
The model says for every tick whether the person in view is speaking. Loss: cross-entropy where the label is known,
CREMA-D and NASA weighted equally. Early stopping on the validation speakers. Test speakers are never read here.
Output: /home/user/data/r6act/models/<tag>.pt and a line in eval/r6_activity_results.log
"""
import os, sys, time, argparse, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from eval import r6_activity_lib as L
from hush.activity import BS_NAMES, N_LM, N_BS

FE_LATE = 8


class Net(nn.Module):
    def __init__(self, kind, hidden=64, width=48):
        super().__init__(); self.kind = kind
        d = dict(lm=N_LM, lmbs=N_LM + N_BS, crop=64, fe=512)[kind]
        self.register_buffer('mu', torch.zeros(d)); self.register_buffer('sd', torch.ones(d))
        if kind == 'crop':
            c = lambda i, o, s, g=1: nn.Sequential(nn.Conv2d(i, o, 3, s, 1, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU())
            self.cnn = nn.Sequential(c(3, 12, 2), c(12, 24, 2), c(24, 32, 2), c(32, 48, 2), nn.Flatten(), nn.Linear(48 * 9, 64))
        self.inp = nn.Linear(d, width); self.gru = nn.GRU(width, hidden, batch_first=True); self.out = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, x, h=None):
        if self.kind == 'crop':
            B, T = x.shape[:2]; x = self.cnn(x.flatten(0, 1).float() / 128 - 1).view(B, T, -1)
        else:
            x = ((x[..., :len(self.mu)] - self.mu) / self.sd).clamp(-6, 6)
        y, h = self.gru(self.drop(F.relu(self.inp(x))), h)
        return self.out(y)[..., 0], h


def crops48(c):
    """(T, 96, 96) u8 -> (T, 3, 48, 48): this tick's crop, the last one and the one before that (the changes)."""
    s = c[:, ::2, ::2].astype(np.uint16) + c[:, 1::2, ::2] + c[:, ::2, 1::2] + c[:, 1::2, 1::2]
    s = (s // 4).astype(np.uint8)
    return np.stack([s, s[np.maximum(np.arange(len(s)) - 1, 0)], s[np.maximum(np.arange(len(s)) - 2, 0)]], 1)


_IDX = None


def bs_of(z):
    global _IDX
    if _IDX is None:
        n = np.load(L.OUT + '/cremad/1001_DFA_NEU_XX.npz')['names'].tolist(); _IDX = [n.index(b) for b in BS_NAMES]
    return z['bs'][:, _IDX]


def inputs(z, kind, rng=None):
    """Features of one recording, 25 a second. rng: with random changes a real camera and user would bring."""
    if kind == 'crop':
        return crops48(np.asarray(z['crops']))
    if kind == 'fe':
        f = np.load(f"{L.OUT}/{z['sub']}/{z['key']}.fe.npy").astype(np.float32)
        return np.concatenate([np.zeros((FE_LATE, 512), np.float32), f])[:len(f)]
    lm, bs, fps = z['lm'].astype(np.float64), bs_of(z), z['fps']; ts = np.arange(len(lm)) / fps
    if rng is not None:
        w = np.nanmedian(np.linalg.norm(lm[:, 54] - lm[:, 48], axis=1))
        if np.isfinite(w):
            if rng.random() < 0.5:   # fewer frames a second (15-30), unevenly spaced
                keep = np.sort(rng.random(len(lm)).argsort()[:max(4, int(len(lm) * rng.uniform(0.5, 0.95)))]); lm, bs, ts = lm[keep], bs[keep], ts[keep]
            if rng.random() < 0.5:   # quieter or livelier mouthing: around the recording's typical mouth
                k = rng.uniform(0.5, 1.2); c = lm[:, 48:68].mean(1, keepdims=True); r = lm[:, 48:68] - c
                lm = lm.copy(); lm[:, 48:68] = c + np.nanmedian(r, 0) + k * (r - np.nanmedian(r, 0))
            if rng.random() < 0.6:   # a smaller face: landmark jitter is the same number of pixels, so a larger share
                lm = lm + rng.normal(0, rng.uniform(0.05, 0.5) * w / 60, lm.shape)
            lm = lm * rng.uniform(0.5, 1.5)
            if GEOM and rng.random() < 0.6: lm = turned(lm, rng.uniform(0.65, 1.1), rng.uniform(-0.2, 0.2), rng.uniform(-0.25, 0.25))
            if rng.random() < 0.1 and len(lm) > 20:   # face lost for a moment
                a = rng.integers(0, len(lm) - 5); lm[a:a + rng.integers(2, 15)] = np.nan
    return L.fast_features(lm, bs, ts)


GEOM = True


def turned(lm, squeeze, shear, roll):
    """A face seen from the side, roughly: narrower, sheared, tilted."""
    c, s = np.cos(roll), np.sin(roll); M = np.array([[c, -s], [s, c]]) @ np.array([[squeeze, 0], [shear, 1.0]])
    return lm @ M.T


class Data:
    def __init__(self, kind, part, subs):
        self.kind, self.rec = kind, {}
        self.items = {}
        for s in subs:
            ks = L.keys(s, part)
            self.items[s] = [z for z in (L.load(s, k) for k in ks) if len(z['y']) > 20 and (kind != 'fe' or os.path.exists(f"{L.OUT}/{s}/{z['key']}.fe.npy"))]
        self.by_spk = {}
        for s in subs:
            if s != 'nasa':
                for z in self.items[s]: self.by_spk.setdefault((s, z['key'].split('_')[0]), []).append(z)

    def x(self, z, rng):
        if rng is None or self.kind in ('crop', 'fe') or z['sub'] == 'nasa':   # NASA changes are drawn per window
            k = z['key']
            if self.kind == 'crop': return inputs(z, self.kind)
            if k not in self.rec: self.rec[k] = inputs(z, self.kind)
            return self.rec[k]
        return inputs(z, self.kind, rng)

    def window(self, rng, n=250):
        """One training stretch of n ticks: a piece of an interview, or several sentences of one CREMA-D / Lombard speaker."""
        subs = [s for s in self.items if self.items[s]]
        s = subs[rng.integers(len(subs))]
        if s == 'nasa':
            it = self.items[s]; z = it[rng.integers(len(it))]; T = len(z['y'])
            for _ in range(8):   # where there is something to learn, and listening twice as often as it is there
                a = int(rng.integers(0, max(1, T - n))); yy = z['y'][a:a + n]
                if (yy >= 0).mean() > 0.4 and (rng.random() < 0.5 or ((yy == 0) & (z['sil'][a:a + n] == 2)).mean() > 0.2): break
            if self.kind in ('lm', 'lmbs'):
                f = z['fps']; i0, i1 = int(a / 25 * f), int((a + n) / 25 * f) + 3
                q = dict(z, lm=z['lm'][i0:i1], bs=z['bs'][i0:i1]); x = inputs(q, self.kind, rng)[:n]
            elif self.kind == 'crop': x = crops48(np.asarray(z['crops'][a:a + n]))
            else: x = self.x(z, None)[a:a + n]
            m = min(len(x), len(yy)); return x[:m], yy[:m].astype(np.int8)
        keys = [k for k in self.by_spk if k[0] == s]; v = self.by_spk[keys[rng.integers(len(keys))]]
        X, Y, m = [], [], 0
        while m < n + 20:
            z = v[rng.integers(len(v))]; x = self.x(z, rng); y = z['y']; q = min(len(x), len(y)); X.append(x[:q]); Y.append(y[:q]); m += q
        a = int(rng.integers(0, m - n + 1)); return np.concatenate(X)[a:a + n], np.concatenate(Y)[a:a + n]

    def batch(self, rng, b=32, n=250):
        w = [self.window(rng, n) for _ in range(b)]
        w = [(np.concatenate([x, np.repeat(x[-1:], n - len(x), 0)]), np.concatenate([y, np.full(n - len(y), -1, np.int8)])) for x, y in w]
        x, y = np.stack([a for a, _ in w]), np.stack([a for _, a in w])
        if self.kind == 'crop':   # light, contrast, a pixel or two of shift
            g = rng.uniform(0.6, 1.4, (b, 1, 1, 1, 1)); o = rng.uniform(-30, 30, (b, 1, 1, 1, 1))
            x = np.clip((x.astype(np.float32) - 110) * g + 110 + o, 0, 255); x = np.roll(x, rng.integers(-2, 3), -1); x = np.roll(x, rng.integers(-2, 3), -2)
            if rng.random() < 0.5: x = x[..., ::-1].copy()
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


def auc(p, y):
    from scipy.stats import rankdata
    p, y = np.asarray(p), np.asarray(y); n1 = (y == 1).sum(); n0 = (y == 0).sum()
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


def predict(net, z, kind, x=None):
    net.eval()
    with torch.no_grad():
        x = inputs(z, kind) if x is None else x; h, out = None, []
        for a in range(0, len(x), 1000):
            o, h = net(torch.from_numpy(x[a:a + 1000]).float()[None], h); out.append(o[0].numpy())
    return np.concatenate(out)


def score(net, data, kind, cremad_each=300):
    """AUC on validation speakers: CREMA-D (each speaker's takes as one stream), and in interviews speaking against
    silence and against listening."""
    r = {}
    if data.items.get('cremad'):
        P, Y = [], []
        for k, v in data.by_spk.items():
            if k[0] != 'cremad': continue
            v = v[:24]; X = [data.x(z, None) for z in v]; q = [min(len(x), len(z['y'])) for x, z in zip(X, v)]
            P.append(predict(net, None, kind, np.concatenate([x[:m] for x, m in zip(X, q)]))); Y.append(np.concatenate([z['y'][:m] for z, m in zip(v, q)]))
        P, Y = np.concatenate(P), np.concatenate(Y); r['cremad'] = auc(P[Y >= 0], Y[Y >= 0])
        r['cremad_loss'] = float(F.binary_cross_entropy_with_logits(torch.from_numpy(P[Y >= 0]).float(), torch.from_numpy(Y[Y >= 0]).float()))
    if data.items.get('nasa'):
        P, Y, S = [], [], []
        for z in data.items['nasa']:
            x = data.x(z, None); p = predict(net, z, kind, x); m = min(len(p), len(z['y'])); P.append(p[:m]); Y.append(z['y'][:m]); S.append(z['sil'][:m])
        P, Y, S = map(np.concatenate, (P, Y, S)); k = Y >= 0
        r['nasa'] = auc(P[k], Y[k]); l = (Y == 1) | ((Y == 0) & (S == 2)); r['listen'] = auc(P[l], Y[l])
        r['nasa_loss'] = float(F.binary_cross_entropy_with_logits(torch.from_numpy(P[k]).float(), torch.from_numpy(Y[k]).float()))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('kind'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--tag', default=None); ap.add_argument('--data', default='cremad,nasa'); ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--batch', type=int, default=32); ap.add_argument('--win', type=int, default=250); ap.add_argument('--threads', type=int, default=1); ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--no-geom', action='store_true'); a = ap.parse_args(); globals()['GEOM'] = not a.no_geom; torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    tag = a.tag or f'{a.kind}_s{a.seed}'; subs = a.data.split(',')
    tr, va = Data(a.kind, 'train', subs), Data(a.kind, 'val', [s for s in subs if s != 'lombard'])
    net = Net(a.kind, a.hidden)
    if a.kind != 'crop':
        x = torch.cat([tr.batch(rng, 32, 250)[0].flatten(0, 1) for _ in range(6)]).float(); x = x[:, :len(net.mu)]; net.mu.copy_(x.mean(0)); net.sd.copy_(x.std(0).clamp_min(0.05))
    n_par = sum(p.numel() for p in net.parameters()); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=0.1); best = (9, None, None); t0 = time.time()
    print(tag, {s: len(v) for s, v in tr.items.items()}, 'val', {s: len(v) for s, v in va.items.items()}, 'parameters', n_par, flush=True)
    for i in range(1, a.steps + 1):
        net.train(); x, y = tr.batch(rng, a.batch, a.win); o, _ = net(x.float()); m = y >= 0
        loss = F.binary_cross_entropy_with_logits(o[m], y[m].float() * 0.96 + 0.02)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if i % 250 == 0 or i == a.steps:
            r = score(net, va, a.kind); v = np.mean([r[k] for k in ('cremad_loss', 'nasa_loss') if k in r])
            if v < best[0]: best = (v, {k: q.clone() for k, q in net.state_dict().items()}, r)
            print(i, f'loss {loss.item():.3f}', {k: round(q, 4) for k, q in r.items()}, f'{time.time() - t0:.0f} s', flush=True)
    os.makedirs(L.OUT + '/models', exist_ok=True)
    torch.save(dict(kind=a.kind, hidden=a.hidden, sd=best[1], val=best[2], args=vars(a)), f'{L.OUT}/models/{tag}.pt')
    L.log(f'train {tag}: {n_par} parameters, validation {json.dumps({k: round(q, 4) for k, q in best[2].items()})} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
