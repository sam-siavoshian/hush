"""Round 7, T2: a generative lip reader, p(video features | text, person), with exact likelihood (a neural hidden Markov model).

A sentence is a chain of states (a few per phone, optional silence between words). In every frame the chain stays, steps or skips one state, and the
state explains the frame: x_t ~ p(x_t | state, the last W frames, person z). The past is there because neighbouring frames are nearly the same picture;
counted as independent, they would make the model far too sure of itself.

  log p(x | text, z)          forward algorithm over all alignments
  log sum_text p(text) p(x | text, z)     the same over the whole grammar at once: words of a slot run side by side, so all 64,000 sentences are
                                          summed exactly in one pass
  p(word in slot i | x, z)    exact: the derivative of that sum with respect to log p(word); reading takes the likeliest word in every slot

States know only their own word (phone, neighbours inside the word, place in the phone), otherwise the sum over sentences would not split into slots.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

LEX = dict(BIN='b ih n', LAY='l ey', PLACE='p l ey s', SET='s eh t', BLUE='b l uw', GREEN='g r iy n', RED='r eh d', WHITE='w ay t', AT='ae t', BY='b ay', IN='ih n', WITH='w ih dh',
           A='ey', B='b iy', C='s iy', D='d iy', E='iy', F='eh f', G='jh iy', H='ey ch', I='ay', J='jh ey', K='k ey', L='eh l', M='eh m', N='eh n', O='ow', P='p iy', Q='k y uw', R='aa',
           S='eh s', T='t iy', U='y uw', V='v iy', X='eh k s', Y='w ay', Z='z eh d', ZERO='z ia r ow', ONE='w ah n', TWO='t uw', THREE='th r iy', FOUR='f ao', FIVE='f ay v', SIX='s ih k s',
           SEVEN='s eh v n', EIGHT='ey t', NINE='n ay n', AGAIN='ax g eh n', NOW='n aw', PLEASE='p l iy z', SOON='s uw n')
INF = 1e30      # an impossible step: finite, because the derivative of a sum of nothing but -inf is not a number


class Graph:
    """All sentences of a slot grammar as one state graph. slots: [[word, ...], ...]; sub: states per phone."""
    def __init__(self, slots, lex=LEX, sub=2):
        ph = sorted({p for w in lex.values() for p in w.split()}); self.phone = {p: i + 1 for i, p in enumerate(ph)}   # 0: word edge
        self.slots, rows, self.words = slots, [], []                 # rows: (phone, left, right, place in phone); words: (slot, k, first state, last state)
        for i, s in enumerate(slots):
            for k, w in enumerate(s):
                p = [self.phone[x] for x in lex[w].split()]; a = len(rows)
                for j, x in enumerate(p):
                    rows += [(x, p[j - 1] if j else 0, p[j + 1] if j + 1 < len(p) else 0, u) for u in range(sub)]
                self.words.append((i, k, a, len(rows) - 1))
        self.n_word_states, self.n_sil = len(rows), len(slots) + 1   # silence before, between and after the words
        sil = len(self.phone) + 1
        rows += [(sil + (g > 0) + (g == len(slots)), 0, 0, 0) for g in range(self.n_sil)]
        self.n_phones = sil + 3; self.rows = torch.tensor(rows); self.S = len(rows); self.sub = sub
        W = len(self.words); self.slot_of = torch.tensor([w[0] for w in self.words])
        self.first, self.last = torch.tensor([w[2] for w in self.words]), torch.tensor([w[3] for w in self.words])
        self.word_at = {(w[0], slots[w[0]][w[1]]): n for n, w in enumerate(self.words)}
        self.word_of = torch.full((self.S,), -1)
        for n, w in enumerate(self.words): self.word_of[w[2]:w[3] + 1] = n
        self.uniform = -torch.log(torch.tensor([float(len(slots[w[0]])) for w in self.words]))

    def arcs(self, move, sil_in, sil_stay, word_logp):
        """move: (word states, 3) log-probabilities to stay, step, skip; sil_in: (gaps, 2) log p(no silence), log p(silence); sil_stay: (gaps, 2) stay, leave;
        word_logp: (words,). -> init (S,), A (S, S), final (S,): log-probabilities; final: of ending the video after this state."""
        word_logp = word_logp.to(move.dtype); S, n = self.S, self.n_word_states; A = move.new_full((S, S), -INF); i = torch.arange(n)
        last = self.last[self.word_of[:n]]; A[i, i] = move[:, 0]
        a = i[i + 1 <= last]; A[a, a + 1] = move[a, 1]; a = i[i + 2 <= last]; A[a, a + 2] = move[a, 2]
        out = torch.where(i == last, torch.logsumexp(move[:, 1:], 1), torch.where(i + 1 == last, move[:, 2], move.new_full((n,), -INF)))   # leaving the word
        init, final = move.new_full((S,), -INF), move.new_full((S,), -INF); g0 = self.n_word_states
        for g in range(self.n_sil): A[g0 + g, g0 + g] = sil_stay[g, 0]
        for g in range(self.n_sil):                                  # gap g lies before slot g
            enter = [w for w in range(len(self.words)) if self.words[w][0] == g]; leave = i[self.slot_of[self.word_of[:n]] == g - 1]; leave = leave[out[leave] > -INF]
            f = self.first[enter]; p = word_logp[enter]
            if g == 0: init[f] = sil_in[0, 0] + p; init[g0] = sil_in[0, 1]
            else: A[leave, g0 + g] = out[leave] + sil_in[g, 1]
            if len(enter):
                A[g0 + g, f] = sil_stay[g, 1] + p
                if g: A[leave[:, None], f[None]] = out[leave][:, None] + sil_in[g, 0] + p[None]
            else: final[leave] = out[leave] + sil_in[g, 0]; final[g0 + g] = sil_stay[g, 1]
        return init, A, final

    def states(self, sentence):
        """Indices of the states of one sentence (its words and all silences)."""
        w = [self.word_at[i, x] for i, x in enumerate(sentence)]
        return torch.cat([torch.arange(self.first[k], self.last[k] + 1) for k in w] + [torch.arange(self.n_word_states, self.S)])


def forward(init, A, final, e, T):
    """log p of each video. init, final: (B, S), A: (B, S, S) or (S, S), e: (B, T, S) log emissions, T: (B,) lengths."""
    a = init + e[:, 0]; out = []
    A = A.expand(len(e), -1, -1)
    for t in range(1, e.shape[1] + 1):
        out.append(torch.logsumexp(a + final, 1))
        if t < e.shape[1]: a = torch.logsumexp(a[:, :, None] + A, 1) + e[:, t]
    return torch.stack(out, 1)[torch.arange(len(e)), T - 1]


class Reader(nn.Module):
    """dim: numbers a frame; window: past frames an emission may look at; mix: Gaussians; full: one learned square matrix first (a shared full covariance);
    far: slot whose word every state of the sentence knows (None: a state knows only its own word). It makes the model able to learn a rule between far words;
    the sum over sentences stays exact: one pass for each word of that slot."""
    def __init__(self, graph, dim=64, hidden=128, emb=64, window=5, mix=1, z=16, full=False, drop=0.0, far=None):
        super().__init__(); self.far = far
        if far is not None: self.e_far = nn.Embedding(len(graph.slots[far]), hidden); nn.init.normal_(self.e_far.weight, std=.1)
        self.g, self.dim, self.window, self.mix = graph, dim, window, mix
        self.e_phone, self.e_left, self.e_right, self.e_place = nn.Embedding(graph.n_phones, emb), nn.Embedding(graph.n_phones, emb), nn.Embedding(graph.n_phones, emb), nn.Embedding(graph.sub, emb)
        self.text = nn.Sequential(nn.Linear(emb, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.past = nn.Sequential(nn.Dropout(drop), nn.Linear(window * (dim + 1), hidden), nn.SiLU(), nn.Linear(hidden, hidden)) if window else None
        self.carry = nn.Linear(window * (dim + 1), dim) if window else None        # the plain linear forecast from the past
        self.person = nn.Linear(z, hidden, bias=False); self.nz = z
        self.out = nn.Linear(hidden, mix * (2 * dim + 1)); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        if mix > 1: nn.init.normal_(self.out.weight, std=.01); nn.init.normal_(self.out.bias, std=.1)
        self.L = nn.Parameter(torch.eye(dim)) if full else None
        self.moves = nn.Linear(hidden, 3); self.sil_in = nn.Parameter(torch.zeros(graph.n_sil, 2)); self.sil_stay = nn.Parameter(torch.zeros(graph.n_sil, 2))

    def state_vectors(self):
        r = self.g.rows; place = self.e_place(r[:, 3])
        return self.text(self.e_phone(r[:, 0]) + self.e_left(r[:, 1]) + self.e_right(r[:, 2]) + place)

    def arcs(self, h, word_logp):
        n = self.g.n_word_states
        return self.g.arcs(F.log_softmax(self.moves(h[:n]), 1), F.log_softmax(self.sil_in, 1), F.log_softmax(self.sil_stay, 1), word_logp)

    def history(self, x):
        """(B, T, dim) -> (B, T, window * (dim + 1)): the last frames before each frame, each with a flag 'exists'."""
        f = torch.cat([x, torch.ones_like(x[..., :1])], -1); f = F.pad(f, (0, 0, self.window, 0))
        return torch.cat([f[:, k:k + x.shape[1]] for k in range(self.window)], -1)

    def emissions(self, x, h, z):
        """x: (B, T, dim); h: (B, S, hidden) state vectors; z: (B, nz). -> (B, T, S) log densities."""
        jac = 0.0
        if self.L is not None: x = x @ self.L.T; jac = torch.linalg.slogdet(self.L)[1]
        u = h[:, None] + self.person(z)[:, None, None]; base = 0.0
        if self.window: q = self.history(x); u = u + self.past(q)[:, :, None]; base = self.carry(q)[:, :, None, None]
        o = self.out(F.silu(u)); K, D = self.mix, self.dim; o = o.expand(-1, x.shape[1], -1, -1) if o.shape[1] == 1 else o
        o = o.view(*o.shape[:3], K, 2 * D + 1); mean, ls = base + o[..., :D], 3 * torch.tanh(o[..., D:2 * D] / 3)            # log scale within +-3
        lp = -0.5 * (((x[:, :, None, None] - mean) * torch.exp(-ls)) ** 2 + 2 * ls + math.log(2 * math.pi)).sum(-1)
        return (lp[..., 0] if K == 1 else torch.logsumexp(lp + F.log_softmax(o[..., -1], -1), -1)) + jac

    def loglik(self, x, T, sentences, z):
        """log p(x | text, z) for a batch; sentences: lists of words."""
        idx = [self.g.states(s) for s in sentences]; n = max(map(len, idx)); h = self.state_vectors()
        init, A, final = self.arcs(h, x.new_zeros(len(self.g.words)))
        pad = torch.stack([F.pad(i, (0, n - len(i)), value=0) for i in idx]); ok = torch.stack([torch.arange(n) < len(i) for i in idx])
        no = lambda v, m: v.masked_fill(~m, -INF)
        v = h[pad] if self.far is None else h[pad] + self.e_far(torch.tensor([self.g.slots[self.far].index(s[self.far]) for s in sentences]))[:, None]
        return forward(no(init[pad], ok), no(A[pad[:, :, None], pad[:, None]], ok[:, :, None] & ok[:, None]), no(final[pad], ok), self.emissions(x, v, z).masked_fill(~ok[:, None], 0.), T)

    def total(self, x, T, z, word_logp=None, pair=None):
        """log sum over all sentences of p(text) p(x | text, z). word_logp: (words,) or (B, words), default uniform in every slot.
        pair: (slot a, slot b, table of log p(word of b | word of a) - log p(word of b)), a prior that ties b to a; with `far` a must be that slot.
        Several such ties of the same slot a: a list of them."""
        h = self.state_vectors(); lp = self.g.uniform.to(x.dtype) if word_logp is None else word_logp; lp = lp.expand(len(x), -1); ties = [] if pair is None else pair if isinstance(pair, list) else [pair]; a = ties[0][0] if ties else self.far
        if a is None: return self.sweep(self.emissions(x, h.expand(len(x), -1, -1), z), h, T, lp)
        assert self.far in (None, a) and all(t[0] == a for t in ties); out = []; e = self.emissions(x, h.expand(len(x), -1, -1), z) if self.far is None else None
        for k, w in enumerate(self.g.slots[a]):                      # one pass for each word of slot a
            other = (self.g.slot_of == a) & (torch.arange(lp.shape[1]) != self.g.word_at[a, w]); q = torch.where(other, torch.full_like(lp, -INF), lp)
            for _, b, tab in ties: q = q + torch.zeros(lp.shape[1], dtype=lp.dtype).index_put((torch.tensor([self.g.word_at[b, v] for v in self.g.slots[b]]),), tab[k].to(lp.dtype))
            ek = e if self.far is None else self.emissions(x, (h + self.e_far.weight[k]).expand(len(x), -1, -1), z); out.append(self.sweep(ek, h, T, q))
        return torch.logsumexp(torch.stack(out), 0)

    def sweep(self, e, h, T, lp):
        """The forward sum over the whole grammar, using its shape (stay, step, skip inside a word; one door between slots) instead of a full square of moves. lp: (B, words)."""
        g, n, B = self.g, self.g.n_word_states, len(e); m = F.log_softmax(self.moves(h[:n]), 1); si, ss = F.log_softmax(self.sil_in, 1), F.log_softmax(self.sil_stay, 1); i = torch.arange(n); last = g.last[g.word_of[:n]]
        no = m.new_full((n,), -INF); out = torch.where(i == last, torch.logsumexp(m[:, 1:], 1), torch.where(i + 1 == last, m[:, 2], no)); first = g.first[g.word_of[:n]]
        step, skip = torch.where(i >= first + 1, m[(i - 1).clamp(min=0), 1], no), torch.where(i >= first + 2, m[(i - 2).clamp(min=0), 2], no); K = g.n_sil - 1; slot = g.slot_of[g.word_of[:n]]
        away = m.new_full((n, K), -INF).index_put((i, slot), m.new_zeros(n)); isfirst = i == first; w = g.word_of[:n]; enter = torch.where(isfirst, lp[:, w], no)       # (B, n): log p(word) at its first state
        def doors(a, s):                                              # what waits before slot 0..K: (words' way in, silence's way in); slot K is the end
            left = torch.logsumexp((a + out)[:, :, None] + away, 1); left = torch.cat([left.new_full((B, 1), -INF), left], 1)       # (B, K+1): left the slot before the gap
            return torch.logaddexp(left + si[:, 0], s + ss[:, 1]), left + si[:, 1]
        a, s = torch.where(slot == 0, enter + si[0, 0], no) + e[:, 0, :n], torch.cat([si[0, 1].expand(B, 1), m.new_full((B, K), -INF)], 1) + e[:, 0, n:]; ends = []
        for t in range(1, e.shape[1] + 1):
            into, sil = doors(a, s); ends.append(into[:, K])
            if t < e.shape[1]:
                b = torch.stack([a + m[:, 0], F.pad(a, (1, 0))[:, :n] + step, F.pad(a, (2, 0))[:, :n] + skip, into[:, slot] + enter]); a = torch.logsumexp(b, 0) + e[:, t, :n]
                s = torch.logaddexp(s + ss[:, 0], sil) + e[:, t, n:]
        return torch.stack(ends, 1)[torch.arange(B), T - 1]

    def total_square(self, x, T, z):
        """The same sum the plain way (for the tests)."""
        h = self.state_vectors(); init, A, final = self.arcs(h, self.g.uniform); return forward(init.expand(len(x), -1), A, final.expand(len(x), -1), self.emissions(x, h.expand(len(x), -1, -1), z), T)

    def word_posterior(self, x, T, z, pair=None):
        """(B, words): exact p(word in its slot | x, z), through the derivative."""
        lp = self.g.uniform.to(x.dtype).repeat(len(x), 1).requires_grad_(True)
        with torch.enable_grad(): t = self.total(x, T, z.expand(len(x), -1), lp, pair).sum()
        return torch.autograd.grad(t, lp)[0]

    def read(self, x, T, z, pair=None):
        p = self.word_posterior(x, T, z, pair); r = []
        for q in p: r.append([s[int(q[self.g.slot_of == i].argmax())] for i, s in enumerate(self.g.slots)])
        return r, p

    @torch.no_grad()
    def sample(self, sentence, z, gen=None, longest=400):
        """Draw a video (its features) for a sentence: walk through the states, draw every frame from its own past."""
        i = self.g.states(sentence); h = self.state_vectors(); init, A, final = self.arcs(h, h.new_zeros(len(self.g.words))); v = h[i][None]
        if self.far is not None: v = v + self.e_far.weight[self.g.slots[self.far].index(sentence[self.far])]
        init, A, final = init[i], A[i][:, i], final[i]; pick = lambda lp: int(torch.multinomial(torch.softmax(lp.double(), 0), 1, generator=gen)); s, x, D = pick(init), h.new_zeros(0, self.dim), self.dim
        back = None if self.L is None else torch.linalg.inv(self.L)
        while True:
            y = torch.cat([x, x.new_zeros(1, D)])[None]; y = y if self.L is None else y @ self.L.T; u = v[:, s:s + 1] + self.person(z)[:, None]; base = 0.
            if self.window: q = self.history(y)[:, -1:]; u = u + self.past(q); base = self.carry(q)[0, 0]
            o = self.out(F.silu(u)).view(self.mix, 2 * D + 1); k = pick(o[:, -1]); f = base + o[k, :D] + torch.exp(3 * torch.tanh(o[k, D:2 * D] / 3)) * torch.randn(D, generator=gen, dtype=h.dtype)
            x = torch.cat([x, (f if back is None else f @ back.T)[None]]); step = torch.cat([A[s], final[s:s + 1]]); n = pick(step)
            if n == len(i) or len(x) >= longest: return x
            s = n
