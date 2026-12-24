"""Round 7, T2: the older baseline. Gaussian-mixture HMM of lip features per phone, read by p(video | sentence) x p(sentence), with one affine transform of
the features per person fitted by likelihood (fMLLR), from known text or from its own readings (Almajai et al. 2016; Thangthai 2018). Plan: docs/research/r7_opponents.md.

Every phone: `states` states from left to right, no skips; silence before and after the sentence. All sums over alignments and all 64,000 sentences are exact.
The training text gives no times: training starts from equal parts of every recording and goes on with expectation-maximisation. The corpus's own alignments are not used."""
import math, os, sys
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch
import r7_opponents as O
from r7_opponents import G
INF = float('inf')


def deltas(x):
    """Features and their change over two frames to each side."""
    p = torch.cat([x[:1], x[:1], x, x[-1:], x[-1:]]); return torch.cat([x, (p[4:] - p[:-4]) / 4 + (p[3:-1] - p[1:-3]) / 8], 1)


class Hmm:
    """States: 0 = silence, then `states` for each unit (phones, or whole words)."""
    def __init__(self, units='phones', states=3, spell=None):
        d = spell or (O.phone_dict() if units == 'phones' else {w: [w] for w in O.WORDS}); u = sorted({p for w in d.values() for p in w}); n = states if units == 'phones' else 3 * states
        self.spell = {w: [1 + u.index(p) * n + k for p in d[w] for k in range(n)] for w in d}; self.n = 1 + len(u) * n
        self.a, self.b = O.Trie(G.WORDS[:3], self.spell), O.Trie(G.WORDS[:2:-1], {w: v[::-1] for w, v in self.spell.items()}); self.order = O.Grammar('words').order
        self.stay = torch.full((self.n,), 0.5).double()                                # p(stay in the state)

    @classmethod
    def load(cls, file):
        d = torch.load(file); h = cls(d['c']['units'], d['c']['states']); h.w, h.mu, h.var, h.stay = d['w'], d['mu'], d['var'], d['stay']; return h

    # --- the emission: self.w (S, M) log weights, self.mu, self.var (S, M, D)
    def parts(self, x):
        """(T, D) -> (T, S, M) log densities with weights."""
        p = 1 / self.var; c = self.w - .5 * (self.var.log().sum(-1) + self.mu.shape[-1] * math.log(2 * math.pi) + (self.mu ** 2 * p).sum(-1))
        S, M, D = self.mu.shape; return (c.reshape(-1) + x @ (self.mu * p).reshape(-1, D).T - .5 * (x ** 2) @ p.reshape(-1, D).T).view(-1, S, M)

    def emit(self, x): return self.parts(x).logsumexp(-1)

    def path(self, text): return [0] + [s for w in text for s in self.spell[w]] + [0]

    def align(self, e, path):
        """(T, S) log densities, a list of states -> log p(video | text), p(place in the path | frame) of size (T, len(path))."""
        T, N = len(e), len(path); y = e[:, path]; st = self.stay[path].log(); go = torch.log1p(-self.stay[path]); f = y.new_full((T, N), -INF); f[0, :2] = y[0, :2]        # silence at the start may be absent
        for t in range(1, T): f[t] = y[t] + torch.logaddexp(f[t - 1] + st, torch.cat([f.new_tensor([-INF]), (f[t - 1] + go)[:-1]]))
        b = y.new_full((T, N), -INF); b[-1, -2:] = 0                                                                                                              # and at the end
        for t in range(T - 2, -1, -1): z = y[t + 1] + b[t + 1]; b[t] = torch.logaddexp(z + st, torch.cat([z[1:], f.new_tensor([-INF])]) + go)
        L = torch.logsumexp(f[-1, -2:], 0); return L, (f + b - L).exp()

    def occupied(self, e, texts, weights):
        """(T, S) log densities, several sentences with weights -> p(state | frame), summed over the sentences: `align` for all of them at once."""
        P = [self.path(t) for t in texts]; T, N = len(e), max(map(len, P)); n = torch.tensor([len(p) for p in P]); path = torch.tensor([p + [0] * (N - len(p)) for p in P]); real = torch.arange(N)[None] < n[:, None]; no = e.new_full((len(P), 1), -INF)
        y = e[:, path].masked_fill(~real, -INF); st = self.stay[path].log(); go = torch.log1p(-self.stay[path]); f = y.new_full(y.shape, -INF); f[0, :, :2] = y[0, :, :2]; b = f.new_full(f.shape, -INF); k = torch.arange(len(P)); b[-1, k, n - 1] = 0; b[-1, k, n - 2] = 0
        for t in range(1, T): f[t] = y[t] + torch.logaddexp(f[t - 1] + st, torch.cat([no, (f[t - 1] + go)[:, :-1]], 1))
        for t in range(T - 2, -1, -1): z = y[t + 1] + b[t + 1]; b[t] = torch.logaddexp(z + st, torch.cat([z[:, 1:], no], 1) + go)
        L = torch.logaddexp(f[-1, k, n - 1], f[-1, k, n - 2]); ok = L > -INF; g = (f + b - L[None, :, None])[:, ok].exp() * torch.as_tensor(weights).to(e)[ok][None, :, None]
        return torch.zeros_like(e).index_add_(1, path[ok].flatten(), g.flatten(1))

    def half(self, tr, e, out):
        """Per frame and full sequence: log weight of being in its last state (out: and of leaving it after this frame)."""
        lab, par = tr.label, tr.parent; T = len(e); y = e[:, lab]; st = self.stay[lab].log(); go = torch.log1p(-self.stay[lab]); f = y.new_full((len(lab),), -INF); f[0] = y[0, 0]; first = par == 0; first[0] = False
        f[first] = y[0, first]; res = [f]; stay, leave = (st, go[par]) if out else (st, go)                    # backward in time the leaving is paid by the state that comes earlier
        for t in range(1, T):
            m = f[par] + leave; m[0] = -INF; f = y[t] + torch.logaddexp(f + stay, m); res.append(f)
        r = torch.stack(res)[:, tr.ends]; return r + go[tr.ends] if out else r

    def scores(self, e):
        """(T, S) log densities -> (64, 1000) log p(video | sentence)."""
        f = self.half(self.a, e, True)[:-1]; b = self.half(self.b, e.flip(0), False).flip(0)[1:, self.order]                    # the fourth word begins one frame later
        a, c = f.max(1).values, b.max(1).values; ok = (a > -INF) & (c > -INF)                                                                   # in the first and last frames nothing is possible yet
        f, b, a, c = f[ok], b[ok], a[ok, None], c[ok, None]; k = a + c; top = k.max(); p = (f - a).exp().T @ ((b - c).exp() * (k - top).exp()); out = p.log() + top
        i, j = torch.where(p < 1e-250)                                                                                                           # too far below the best one for that: summed in logs
        for q in range(0, len(i), 8192): out[i[q:q + 8192], j[q:q + 8192]] = (f[:, i[q:q + 8192]] + b[:, j[q:q + 8192]]).logsumexp(0)
        return out

    # --- training
    def fit(self, data, mix=(1, 2, 4, 8), each=4, floor=0.02, log=lambda *_: None):
        """data: [(T x D features, six words)]. Doubles the number of Gaussians on the way."""
        X = torch.cat([x for x, _ in data]).double(); D = X.shape[1]; v0 = X.var(0); n = torch.zeros(self.n).double(); m = torch.zeros(self.n, D).double(); q = m.clone()
        for x, t in data:
            p = self.path(t); k = torch.tensor([p[min(len(p) - 1, i * len(p) // len(x))] for i in range(len(x))]); n.index_add_(0, k, torch.ones(len(x)).double()); m.index_add_(0, k, x.double()); q.index_add_(0, k, x.double() ** 2)
        n = n.clamp(min=1); self.mu = (m / n[:, None])[:, None]; self.var = (q / n[:, None] - self.mu[:, 0] ** 2)[:, None].clamp(min=0).maximum(floor * v0); self.w = torch.zeros(self.n, 1).double()
        for M in mix:
            while self.mu.shape[1] < M:
                e = 0.2 * self.var.sqrt(); self.mu = torch.cat([self.mu - e, self.mu + e], 1); self.var = self.var.repeat(1, 2, 1); self.w = self.w.repeat(1, 2) - math.log(2)
            for i in range(each if M > 1 else 3 * each): log(M, i, self.em(data, v0 * floor))
        return self

    def em(self, data, floor):
        S, M, D = self.mu.shape; n = torch.zeros(S, M).double(); m = torch.zeros(S, M, D).double(); q = m.clone(); stay = torch.zeros(S).double(); L = 0
        for x, t in data:
            x = x.double(); l, g = self.counts(x, t); L += float(l); n += g.sum(0); y = g.reshape(len(x), -1); m += (y.T @ x).view(S, M, D); q += (y.T @ x ** 2).view(S, M, D)
            for s in self.path(t): stay[s] += 1                                                       # visits
        k = n.sum(1); ok = n > 3; N = n.clamp(min=1e-8)[..., None]; self.mu = torch.where(ok[..., None], m / N, self.mu); self.var = torch.where(ok[..., None], (q / N - (m / N) ** 2).maximum(floor), self.var)
        self.w = ((n + 1e-3) / (n + 1e-3).sum(1, keepdim=True)).log(); self.stay = (1 - stay / k.clamp(min=1e-8)).clamp(0.05, 0.98); return L / sum(len(x) for x, _ in data)

    def counts(self, x, text):
        """log p, and p(state, Gaussian | frame) (T, S, M) for a known text."""
        p = self.parts(x); e = p.logsumexp(-1); L, g = self.align(e, self.path(text)); s = torch.zeros_like(e).index_add_(1, torch.tensor(self.path(text)), g); return L, s[..., None] * (p - e[..., None]).exp()


# ------------------------------------------------------------------ one person's transform x -> A x + b
def statistics(h, xs, counts):
    """Sufficient statistics of the transform: frames, G (D, D+1, D+1), K (D, D+1)."""
    D = h.mu.shape[-1]; n, A, K = 0., torch.zeros(D, D + 1, D + 1).double(), torch.zeros(D, D + 1).double(); p = (1 / h.var).reshape(-1, D); mp = (h.mu / h.var).reshape(-1, D)
    for x, g in zip(xs, counts):
        g = g.reshape(len(x), -1); z = torch.cat([x.double(), torch.ones(len(x), 1).double()], 1); n += float(g.sum()); w = g @ p
        A += torch.einsum('ti,tj,tk->ijk', w, z, z); K += (g @ mp).T @ z
    return n, A, K


def transform(st, prior, tau, form='full', rounds=20):
    """Largest likelihood of x -> A x + b row by row (Gales 1998). prior: statistics of the training people, worth `tau` frames, which pull towards no change."""
    D = st[2].shape[0]; n, A, K = (s + tau / prior[0] * p for s, p in zip(st, prior)); W = torch.cat([torch.eye(D), torch.zeros(D, 1)], 1).double()
    if form == 'shift':
        for i in range(D): W[i, D] = (K[i, D] - A[i, D, i]) / A[i, D, D]
        return W
    if form == 'diagonal':
        for i in range(D):                                                                               # a, b with -n log a + quadratic
            j = [i, D]; a, k = A[i][j][:, j], K[i][j]; c = a[0, 0] - a[0, 1] ** 2 / a[1, 1]; d = k[0] - a[0, 1] * k[1] / a[1, 1]; s = (d + (d * d + 4 * c * n).sqrt()) / (2 * c); W[i, i] = s; W[i, D] = (k[1] - a[0, 1] * s) / a[1, 1]
        return W
    I = torch.linalg.inv(A)
    for _ in range(rounds):
        for i in range(D):
            c = torch.linalg.inv(W[:, :D]).T[i] * torch.linalg.det(W[:, :D]).sign(); c = torch.cat([c, c.new_zeros(1)]); u, v = c @ I[i] @ c, c @ I[i] @ K[i]              # row = (alpha c + k) G^-1
            r = [(-v + s * (v * v + 4 * u * n).sqrt()) / (2 * u) for s in (1, -1)]; val = [n * (a * u + v).abs().log() - .5 * a * a * u for a in r]; W[i] = (r[int(val[1] > val[0])] * c + K[i]) @ I[i]
    return W


def apply(W, x): return x.double() @ W[:, :-1].T + W[:, -1]


def gain(W, st):
    """The part of log p(video | transform) that depends on W: what `transform` makes as large as possible."""
    n, A, K = st; return n * torch.linalg.slogdet(W[:, :-1])[1] - .5 * torch.einsum('ij,ijk,ik->', W, A, W) + (W * K).sum()
