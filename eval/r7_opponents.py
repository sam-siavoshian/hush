"""Round 7, T2: discriminative readers of Lombard Grid, the opponents of the generative one. Plan: docs/research/r7_opponents.md.

Exact: log p(sentence | video) up to one constant for all 4*4*4*25*10*4 = 64,000 sentences at once, summed over all CTC alignments, with gradients
(Grammar.scores). The first three words are summed forward in time, the last three backward, and joined at every frame."""
import collections, functools, math, os, sys
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from eval import r7_grid as G

SIZES = [len(w) for w in G.WORDS]; WORDS = [w for s in G.WORDS for w in s]     # 51, all different


@functools.lru_cache(1)
def phone_dict():
    """{word: [phones]}: the commonest pronunciation in the corpus's alignments of the training people."""
    n = collections.defaultdict(collections.Counter)
    for s in G.people('train'):
        for r in G.items(s, 'all', False):
            w = []
            for p, *_ in G.phones(r['id']):
                p, _, e = p.partition('_')
                if p.upper() in ('SIL', 'SP', 'SPN'): continue
                if e in ('B', 'S') or not w: w.append([])
                w[-1].append(p)
            if len(w) == 6:
                for x, y in zip(r['text'], w): n[x][tuple(y)] += 1
    return {w: list(n[w].most_common(1)[0][0]) for w in WORDS}


class Trie:
    """Token states of all sequences of a few word slots; state 0 is the start."""
    def __init__(self, slots, spell):
        self.label, self.parent, ends = [0], [0], [0]
        for words in slots:
            new = []
            for e in ends:
                for w in words:
                    p = e
                    for t in spell[w]: self.label.append(t); self.parent.append(p); p = len(self.label) - 1
                    new.append(p)
            ends = new
        self.label, self.parent, self.ends = map(torch.tensor, (self.label, self.parent, ends))
        self.free = (self.label != self.label[self.parent]).double()              # the same token twice needs a blank between
        self.free[self.parent == 0] = 1


class Grammar:
    def __init__(self, units='words'):
        if units == 'words': spell = {w: [i + 1] for i, w in enumerate(WORDS)}
        else:
            d = phone_dict(); ph = sorted({p for w in d.values() for p in w}); spell = {w: [ph.index(p) + 1 for p in d[w]] for w in d}
        self.spell, self.n = spell, 1 + max(t for v in spell.values() for t in v); W = G.WORDS
        self.a = Trie(W[:3], spell); self.b = Trie(W[:2:-1], {w: v[::-1] for w, v in spell.items()})     # the second half is read from the end
        self.order = torch.arange(4 * 10 * 25).view(4, 10, 25).permute(2, 1, 0).reshape(-1)
        fa, fb = self.a.label[self.a.ends], self.b.label[self.b.ends][self.order]; self.join = (fa[:, None] != fb[None]).double()

    @staticmethod
    def run(tr, y):
        """y: (B, T, tokens), blank 0. -> per frame, for every full sequence: weight of ending there in its last token, in the blank after it."""
        B, T, _ = y.shape; e = y[:, :, tr.label]; bl = y[:, :, :1]; N, K = [], []
        n = y.new_zeros(B, len(tr.label)); k = torch.zeros_like(n); k = torch.cat([torch.ones_like(k[:, :1]), k[:, 1:]], 1); first = torch.ones_like(k); first[:, 0] = 0
        for t in range(T):
            m = e[:, t] * (n + k[:, tr.parent] + n[:, tr.parent] * tr.free) * first; k = bl[:, t] * (k + n); n = m
            N.append(n[:, tr.ends]); K.append(k[:, tr.ends])
        return torch.stack(N, 1), torch.stack(K, 1)

    def scores(self, logits, lens):
        """logits: (B, T, tokens), used as they are (give log-softmax for CTC). -> (B, 64, 1000) log weights: first three words, last three."""
        B, T, _ = logits.shape; x = logits.double(); top = x.max(-1, keepdim=True).values.detach(); ok = torch.arange(T)[None] < lens[:, None]
        pad = torch.full_like(x, -math.inf); pad[:, :, 0] = 0; x = torch.where(ok[..., None], x - top, pad); y = x.exp()
        n, k = self.run(self.a, y)
        i = (lens[:, None] - 1 - torch.arange(T)[None]).clamp(min=0); r = y.gather(1, i[..., None].expand_as(y)); r = torch.where(ok[..., None], r, pad.exp())
        m, _ = self.run(self.b, r); m = m[:, :, self.order]; j = (lens[:, None] - 2 - torch.arange(T)[None]); m = m.gather(1, j.clamp(min=0)[..., None].expand_as(m)) * (j >= 0)[..., None]
        s = k.transpose(1, 2) @ m + (n.transpose(1, 2) @ m) * self.join                 # the last three words begin exactly one frame later
        return s.clamp(min=1e-300).log() + (top[..., 0] * ok).sum(1)[:, None, None]


class Whole:
    """log of the sum over all 64,000 sentences at once, by a small graph instead of one state per sentence: what training against all sentences needs.
    prior: {slot: (4, words) table of log weights given the first word}, slots 1 to 5; missing = 0. Slots 2 to 5 may have (8, words): given the first word and whether the
    colour is one of the first two (blue, green) or the last two (red, white), row 2 x first word + 0 or 1. The same number as Grammar.scores(...) + spread(prior), summed."""
    def __init__(self, gram):
        self.label, self.word, starts, ends, inside = [], [], [], [], []
        for k, W in enumerate(G.WORDS):
            a, b = [], []
            for i, w in enumerate(W):
                for j, t in enumerate(gram.spell[w]):
                    n = len(self.label); self.label.append(t); self.word.append((k, i))
                    if j: inside.append((n - 1, n))
                    else: a.append(n)
                b.append(len(self.label) - 1)
            starts.append(a); ends.append(b)
        S = len(self.label); K = torch.zeros(S, S).double()
        for a, b in inside: K[a, b] = 1
        for k in range(5):
            for a in ends[k]: K[a, starts[k + 1]] = 1
        self.label = torch.tensor(self.label); self.K = K; self.N = K * (self.label[:, None] != self.label[None]) + torch.eye(S).double(); self.starts, self.ends = starts, ends

    def total(self, logits, lens, prior=None):
        B, T, _ = logits.shape; x = logits.double(); top = x.max(-1, keepdim=True).values.detach(); y = (x - top).exp(); bl = y[:, :, :1, None]; y = y[:, :, self.label]; S = len(self.label)
        R = 8 if any(len(t) == 8 for t in (prior or {}).values()) else 4; w = torch.ones(R, S).double(); r = torch.arange(R)                 # weight of entering a word, by what came before: R histories
        for k, t in (prior or {}).items(): w[:, self.starts[k]] = t.repeat_interleave(R // len(t), 0).exp()
        if R == 8: w[:, self.starts[1]] *= (torch.arange(4)[None] // 2 == r[:, None] % 2).double()                                     # each colour belongs to one history
        e = torch.zeros(R, S).double(); e[r, torch.tensor(self.starts[0])[r * 4 // R]] = 1; n = torch.zeros(B, R, S).double(); b = n.clone(); z = torch.ones(B, 1, 1).double(); log = top[..., 0] * (torch.arange(T)[None] < lens[:, None]); log = log.sum(1); out = 0
        K, N = self.K, self.N
        enter = torch.zeros(S).double(); enter[[i for a in self.starts for i in a]] = 1; I = torch.eye(S).double(); far = N - I
        for t in range(T):
            m = y[:, t, None] * (n + (b @ K + n @ far) * (1 - enter + enter * w) + z * e); b = bl[:, t] * (b + n); z = bl[:, t] * z; n = m
            c = (n.amax((1, 2), keepdim=True) + b.amax((1, 2), keepdim=True) + z).detach(); live = (t < lens).view(-1, 1, 1); n, b, z = n / c, b / c, z / c; log = log + c.view(-1).log() * live.view(-1)
            last = (n + b)[:, :, self.ends[5]].sum((1, 2)); out = out + torch.where(t == lens - 1, last, torch.zeros_like(last))
        return out.clamp(min=1e-300).log() + log


def spread(prior):
    """{slot: (4 or 8, words)} -> the (64, 1000) table that Grammar.scores is added to."""
    t = torch.zeros(*SIZES).double()
    for k, v in (prior or {}).items(): t = t + (v.view(4, 2, -1).repeat_interleave(2, 1).view([4, 4] + [SIZES[k] if j == k else 1 for j in range(2, 6)]) if len(v) == 8 else v.view([4] + [SIZES[k] if j == k else 1 for j in range(1, 6)]))
    return t.reshape(64, 1000)


def weight_of(prior, text):
    """The prior's log weight of one sentence."""
    i = [w.index(x) for w, x in zip(G.WORDS, text)]; return sum(float(t[i[0] * 2 + i[1] // 2 if len(t) == 8 else i[0], i[k]]) for k, t in (prior or {}).items())


def index(text):
    """Six words -> (row, column) in the 64 x 1000 table."""
    i = [w.index(x) for w, x in zip(G.WORDS, text)]; return i[0] * 16 + i[1] * 4 + i[2], i[3] * 40 + i[4] * 4 + i[5]


def split(s):
    """(..., 64, 1000) -> (..., 4, 4, 4, 25, 10, 4)."""
    return s.reshape(*s.shape[:-2], *SIZES)


# ------------------------------------------------------------------ networks: (B, T, D) -> (B, T, tokens)
class Norm(nn.BatchNorm1d):
    def forward(self, x): return super().forward(x.transpose(1, 2)).transpose(1, 2)


class Conv(nn.Module):
    """x + f(x): one depth-wise convolution over `k` frames and a small mixing layer."""
    def __init__(self, d, k, drop):
        super().__init__(); self.norm = Norm(d); self.c = nn.Conv1d(d, d, k, padding=k // 2, groups=d); self.a, self.b = nn.Linear(d, 2 * d), nn.Linear(2 * d, d); self.drop = nn.Dropout(drop)

    def forward(self, x): return x + self.drop(self.b(self.drop(F.silu(self.a(self.c(self.norm(x).transpose(1, 2)).transpose(1, 2))))))


class Attend(nn.Module):
    def __init__(self, d, drop, heads=4):
        super().__init__(); self.norm = nn.LayerNorm(d); self.h = heads; self.q = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d); self.drop = nn.Dropout(drop); self.far = nn.Parameter(torch.zeros(heads, 201))

    def forward(self, x):
        B, T, D = x.shape; q, k, v = self.q(self.norm(x)).view(B, T, 3, self.h, -1).permute(2, 0, 3, 1, 4); i = torch.arange(T)
        a = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + self.far[:, (i[None] - i[:, None]).clamp(-100, 100) + 100]
        return x + self.drop(self.o((self.drop(a.softmax(-1)) @ v).transpose(1, 2).reshape(B, T, D)))


class Reader(nn.Module):
    """kind conv | gru | conformer; sight: frames seen to each side (conv only), the front end's own 2 not counted."""
    def __init__(self, out, dim=64, kind='conv', d=128, layers=4, k=9, drop=0.2):
        super().__init__(); self.kind = kind; self.inp = nn.Linear(dim, d); self.drop = nn.Dropout(drop); self.person = nn.Identity()
        if kind == 'gru': self.net = nn.GRU(d, d // 2, layers, batch_first=True, bidirectional=True, dropout=drop)
        else: self.net = nn.Sequential(*[m for _ in range(layers) for m in ([Conv(d, k, drop)] if kind == 'conv' else [Attend(d, drop), Conv(d, k, drop)])])
        self.norm = Norm(d); self.out = nn.Linear(d, out); self.sight = layers * (k // 2) if kind == 'conv' else None

    def forward(self, x):
        x = self.drop(self.inp(x)); x = self.net(x); x = x[0] if self.kind == 'gru' else x
        return self.out(self.drop(F.silu(self.norm(x))))
