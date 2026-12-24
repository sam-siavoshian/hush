"""p(lip features | phonemes, person): a neural hidden Markov model with an exact sum over all alignments (docs/research/r7_open.md)."""
import re
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

PHONES = 'AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split()
PAD, PAUSE = 0, 1                                             # phoneme i is number i + 2
CODE = {p: i + 2 for i, p in enumerate(PHONES)}; V = len(PHONES) + 2; MOVES = 4
RULES = [('TION', 'SH AH N'), ('IGH', 'AY'), ('TCH', 'CH'), ('OUGH', 'AO'), ('CH', 'CH'), ('SH', 'SH'), ('TH', 'TH'), ('PH', 'F'), ('CK', 'K'), ('NG', 'NG'), ('WH', 'W'), ('QU', 'K W'),
         ('EE', 'IY'), ('EA', 'IY'), ('OO', 'UW'), ('OU', 'AW'), ('OW', 'OW'), ('AI', 'EY'), ('AY', 'EY'), ('OA', 'OW'), ('OI', 'OY'), ('OY', 'OY'), ('AU', 'AO'), ('ER', 'ER'), ('IR', 'ER'), ('UR', 'ER'),
         ('AR', 'AA R'), ('OR', 'AO R')] + list(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'AE,B,K,D,EH,F,G,HH,IH,JH,K,L,M,N,AA,P,K,R,S,T,AH,V,W,K S,Y,Z'.split(',')))
NAMES = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'EY,B IY,S IY,D IY,IY,EH F,JH IY,EY CH,AY,JH EY,K EY,EH L,EH M,EH N,OW,P IY,K Y UW,AA R,EH S,T IY,Y UW,V IY,D AH B AH L Y UW,EH K S,W AY,Z IY'.split(',')))
_dict = None


def word(w):
    """Phonemes of one word: CMUdict, its parts, spelled-out letters without a vowel, else letter rules."""
    global _dict
    if _dict is None:
        import cmudict
        _dict = {k: [re.sub(r'\d', '', p) for p in v[0]] for k, v in cmudict.dict().items() if v}
    w = w.upper().strip("'")
    if w.lower() in _dict: return _dict[w.lower()]
    for end, more in (("'S", ['Z']), ('S', ['Z']), ("'LL", ['L']), ("'D", ['D']), ("'RE", ['R']), ("'VE", ['V']), ('ING', ['IH', 'NG']), ('ED', ['D'])):
        if w.endswith(end) and w[:-len(end)].lower() in _dict: return _dict[w[:-len(end)].lower()] + more
    w = re.sub('[^A-Z]', '', w)
    if len(w) <= 5 and not re.search('[AEIOUY]', w): return [p for c in w for p in NAMES[c].split()]
    out, i = [], 0
    if len(w) > 2 and w[-1] == 'E' and w[-2] not in 'AEIOU': w = w[:-1]
    while i < len(w):
        for a, b in RULES:
            if w.startswith(a, i): out += b.split(); i += len(a); break
    return [p for j, p in enumerate(out) if not j or p != out[j - 1]]


def phones(text):
    """Numbers of a sentence's states: a pause at the ends and between words, phonemes between."""
    from eval.r6_wildvsr import spelled
    out = [PAUSE]
    for w in spelled(text).split():
        p = [CODE[x] for x in word(w)]
        if p: out += p + [PAUSE]
    return out


class Explain(nn.Module):
    def __init__(self, k=32, hidden=256, ar=2, person=16, states=1, drop=0.1, context=None):
        super().__init__(); self.k, self.ar, self.states = k, ar, states; d = 96
        self.phone = nn.Embedding(V, d, padding_idx=PAD); self.part = nn.Embedding(states, d)
        a, b = (2, 2) if context is None else (context * states, 0)          # how far a state looks: 4 states, or so many phonemes (whole text = clip learned by heart)
        self.c1, self.c2 = nn.Conv1d(d, hidden, 2 * a + 1, padding=a), nn.Conv1d(hidden, hidden, 2 * b + 1, padding=b); self.drop = nn.Dropout(drop)
        self.move = nn.Linear(hidden, MOVES)
        self.person = nn.Sequential(nn.Linear(2 * k, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, person)) if person else None
        n = ar * k + person; self.past = nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden)) if n else None
        self.mix = nn.Linear(hidden, hidden); self.out = nn.Linear(hidden, 2 * k); self.skip = nn.Linear(ar * k, k, bias=False) if ar else None
        for l in (self.out, self.skip):
            if l is not None: nn.init.zeros_(l.weight)
        nn.init.zeros_(self.out.bias); nn.init.zeros_(self.move.weight); self.move.bias.data = torch.tensor([0., .5, -.5, -1.5])

    def text(self, y):
        """(B,N) numbers -> (B, N*states, hidden), and the mask of real states"""
        y = y.repeat_interleave(self.states, 1); p = torch.arange(y.shape[1]) % self.states; real = (y != PAD)
        h = (self.phone(y) + self.part(p)).transpose(1, 2) * real[:, None]; h = self.drop(F.gelu(self.c1(h))) * real[:, None]
        return (h + self.drop(F.gelu(self.c2(h)))).transpose(1, 2), real

    def grid(self, x, xl, y, stats=None):
        """log p(frame t | state n, frames before, person): (B,T,N); the log chances of the moves; the mask of states"""
        B, T, K = x.shape; h, real = self.text(y); past = [F.pad(x, (0, 0, i + 1, 0))[:, :T] for i in range(self.ar)]; c = list(past)
        if self.person is not None:
            if stats is None:
                on = (torch.arange(T)[None] < xl[:, None])[..., None].float(); n = on.sum(1); m = (x * on).sum(1) / n; stats = torch.cat([m, (((x - m[:, None]) ** 2 * on).sum(1) / n + 1e-4).log()], 1)
            c.append(self.person(stats)[:, None].expand(-1, T, -1))
        u = self.mix(h)[:, None]
        if self.past is not None: u = u + self.past(torch.cat(c, -1))[:, :, None]
        m, v = self.out(F.gelu(u if self.past is not None else u.expand(-1, T, -1, -1))).split(K, -1); v = 5 * torch.tanh(v / 5)        # variance between e^-5 and e^5
        if self.skip is not None: m = m + self.skip(torch.cat(past, -1))[:, :, None]
        e = -.5 * ((x[:, :, None] - m) ** 2 * (-v).exp() + v + np.log(2 * np.pi)).sum(-1)
        return e, self.move(h).log_softmax(-1), real

    def forward(self, x, xl, y, stats=None, near=None):
        """log p(x | y) of every clip, summed over all alignments. A path starts in one of the first two states and ends in one of the last two of the text.
        near (B,T,N): only alignments through these states count (a start for training)"""
        e, mv, real = self.grid(x, xl, y, stats); e = e if near is None else e.masked_fill(~near, -1e30); return forward_sum(e, mv, real, xl, self.states)


def ends(real, states):
    N = real.shape[1]; n = real.sum(1); i = torch.arange(N)[None]; s = torch.zeros(1, N).masked_fill(i > states, -1e30)
    return s, torch.zeros(len(n), N).masked_fill((i < n[:, None] - 1 - states) | (i >= n[:, None]), -1e30)


def forward_sum(e, mv, real, xl, states=1, best=False):
    B, T, N = e.shape; e = e.masked_fill(~real[:, None], -1e30); s, f = ends(real, states); a = s - np.log(1 + states) + e[:, 0]; keep = [a]
    tr = torch.stack([F.pad(mv[:, :N - j, j], (j, 0), value=-1e30) for j in range(MOVES)])          # chance of arriving in n by a move of j
    for t in range(1, T):
        c = torch.stack([F.pad(a[:, :N - j], (j, 0), value=-1e30) for j in range(MOVES)]) + tr
        a = (c.max(0)[0] if best else torch.logsumexp(c, 0)) + e[:, t]; keep.append(a)
    a = torch.stack(keep, 1); last = a[torch.arange(B), xl - 1] + f
    return (last.max(1)[0], a, tr) if best else torch.logsumexp(last, 1)


@torch.no_grad()
def align(model, x, y):
    """Best state of every frame of one clip (T,K), and its phoneme."""
    xl = torch.tensor([len(x)]); e, mv, real = model.grid(x[None], xl, y[None]); _, a, tr = forward_sum(e, mv, real, xl, model.states, True); f = ends(real, model.states)[1]
    n = int((a[0, -1] + f[0]).argmax()); path = [n]
    for t in range(len(x) - 1, 0, -1):
        c = [float(a[0, t - 1, n - j] + tr[j, 0, n]) if n >= j else -1e30 for j in range(MOVES)]; n -= int(np.argmax(c)); path.append(n)
    path = np.array(path[::-1]); return path, y.numpy()[path // model.states]


def rough(lp, y):
    """Which state each frame is near, from a phoneme reader's log chances lp (2T,V; two steps a frame, 0 = blank) for the states y: the reader's best path
    gives every phoneme a moment, a frame belongs to the nearest moment; a pause lies halfway between its neighbours."""
    y = np.asarray(y); at = np.flatnonzero(y > PAUSE); z = np.zeros(2 * len(at) + 1, int); z[1::2] = y[at]; S, N = len(lp), len(z); a = np.full(N, -np.inf); a[:2] = lp[0, z[:2]]; back = np.zeros((S, N), np.int8)
    jump = np.zeros(N, bool); jump[3::2] = z[3::2] != z[1:-2:2]
    for t in range(1, S):
        c = np.stack([a, np.r_[-np.inf, a[:-1]], np.where(jump, np.r_[-np.inf, -np.inf, a[:-2]], -np.inf)]); back[t] = c.argmax(0); a = c.max(0) + lp[t, z]
    n = N - 1 if a[-1] >= a[-2] else N - 2
    if not np.isfinite(a[n]): return None
    path = [n]
    for t in range(S - 1, 0, -1): n -= int(back[t, n]); path.append(n)
    path = np.array(path[::-1]); when = np.array([np.flatnonzero(path == 2 * i + 1).mean() for i in range(len(at))]) / 2
    return np.interp(np.arange(S // 2) + .25, when, at)


def pad(xs, ys):
    return nn.utils.rnn.pad_sequence(xs, True), torch.tensor([len(x) for x in xs]), nn.utils.rnn.pad_sequence(ys, True)


@torch.no_grad()
def scores(model, x, texts):
    """log p(video | text) of several sentences for one video"""
    model.eval(); ys = [torch.tensor(t) for t in texts]; X, L, Y = pad([x] * len(ys), ys); return model(X, L, Y).double().numpy()
