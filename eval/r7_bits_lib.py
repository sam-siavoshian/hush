"""Word probabilities of a lip reader with the video, and with the video taken away (docs/research/r7_bits.md).

A Reader hides which model it is: encode(crops) -> memory, logp(memory, rows) -> log-probabilities after each row of pieces.
A word is its pieces plus "a new word (or the end) comes next"; the first piece of a word is taken given that a new word starts."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
NEG = -1e9


class Reader:
    lm = None
    def finish(self, symbols, end):
        self.end = end; self.start = torch.tensor([s.startswith('\u2581') for s in symbols] + [False] * (self.size - len(symbols)))
        self.stop = self.start.clone(); self.stop[end] = True; self.symbols = symbols

    def split(self, text):
        """Pieces of each word of the text, in order."""
        out = []
        for t in self.ids(text):
            if self.start[t] or not out: out.append([])
            out[-1].append(int(t))
        return out

    def pieces(self, word):
        """All pieces of one word."""
        return [t for w in self.split(word) for t in w]

    def word(self, ids):
        return '' if ids == [self.end] else ''.join(self.symbols[i] for i in ids).replace('\u2581', '').upper()


class HushReader(Reader):
    """which: 0 the main model, 1 the second one."""
    def __init__(self, which=0):
        from hush.adapt import Tokenizer
        from hush.ensemble import SECOND_MODEL
        from hush.recognizer import Recognizer
        r = Recognizer(beam=2, second_model=SECOND_MODEL if which else None, quantize=False)
        self.rec, self.m, self.tok = r, r.models()[which], Tokenizer(r.token_list); self.size = len(r.token_list)
        self.finish(r.token_list, self.size - 1)
        self.lm = r.beam_search.scorers['lm']

    def ids(self, text): return self.tok(text)
    def pieces(self, word): return super().pieces('TO MORROW' if word.upper() == 'TOMORROW' else word.upper())      # as their training text has it
    def encode(self, crops): return self.m.encoder(self.rec.normalize(crops).unsqueeze(0), None)[0]

    def logp(self, mem, rows, lm=False):
        from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
        L = max(map(len, rows)) + 1; x = torch.tensor([[self.end] + r + [self.end] * (L - 1 - len(r)) for r in rows]); mask = subsequent_mask(L).unsqueeze(0)
        if lm:
            h, _ = self.lm.encoder(self.lm.embed(x), mask.expand(len(x), L, L)); return self.lm.decoder(h).log_softmax(-1)
        return self.m.decoder(x, mask, mem.expand(len(x), -1, -1), None)[0].log_softmax(-1)

    def ctc(self, mem): return self.m.ctc.log_softmax(mem)[0]


class FlareReader(Reader):
    def __init__(self, path):
        from hush.flare import EOS, Flare
        self.m = Flare.load(path); self.size = len(self.m.symbols); self.finish(self.m.symbols, EOS)

    def ids(self, text): return self.m.tokens(text)
    def encode(self, crops): return self.m.encode(self.m.normalize(crops), None)

    def logp(self, mem, rows, lm=False):
        L = max(map(len, rows)) + 1; x = torch.tensor([[self.end] + r + [self.end] * (L - 1 - len(r)) for r in rows])
        return self.m.decoder(x, self.m.decoder.memory(mem.expand(len(x), -1, -1)))[0].log_softmax(-1)


def reader(name):
    return FlareReader(os.environ['FLARE']) if name == 'flare' else HushReader(int(name == 'second'))


def words_after(rd, mem, prefixes, words, lm=False):
    """log p(word i | prefix i, a new word starts), (N,)."""
    lp = rd.logp(mem, [p + w for p, w in zip(prefixes, words)], lm); out = []
    for b, (p, w) in enumerate(zip(prefixes, words)):
        n = len(p); s = lp[b, n, w[0]] - lp[b, n][rd.stop].logsumexp(0)
        for k in range(1, len(w)): s = s + lp[b, n + k, w[k]]
        if w != [rd.end]: s = s + lp[b, n + len(w)][rd.stop].logsumexp(0)
        out.append(s)
    return torch.stack(out).double()


def first_choice(rd, mems, prefixes, logw=None, most=8, lm=False):
    """The most likely next word after each prefix, piece by piece; several memories are averaged with weights logw (N, K)."""
    N = len(prefixes); got = [[] for _ in range(N)]; open_ = list(range(N)); logw = torch.zeros(N, len(mems)).double() if logw is None else logw.clone()
    for step in range(most):
        rows = [prefixes[b] + got[b] for b in open_]; at = torch.tensor([len(r) for r in rows])
        lp = torch.stack([rd.logp(m, rows, lm)[torch.arange(len(rows)), at].double() for m in mems], 1)      # (n, K, V)
        W = logw[open_].log_softmax(1)
        if step == 0: lp = (lp - lp[..., rd.stop].logsumexp(-1, keepdim=True)).masked_fill(~rd.stop, NEG)
        mix = (lp + W[..., None]).logsumexp(1); keep = []
        for j, b in enumerate(open_):
            if step and mix[j, rd.stop].logsumexp(0) >= mix[j, ~rd.stop].max(): continue
            t = int((mix[j] if step == 0 else mix[j].masked_fill(rd.stop, NEG)).argmax()); got[b].append(t); logw[b] += lp[j, :, t]
            if t != rd.end: keep.append(b)
        open_ = keep
        if not open_: break
    return got


def ctc_prefix(lp, ids):
    """log p(the CTC output starts with ids[:n]) for n = 0..len(ids). lp (T, V)."""
    lp = np.asarray(lp, np.float64); T = len(lp); blank = lp[:, 0]; out = [0.0]
    nb, b = np.full(T + 1, -np.inf), np.concatenate([[0.0], np.cumsum(blank)])       # paths that have written exactly the first n pieces, last frame non-blank / blank
    for n, c in enumerate(ids):
        can = b[:-1] if n and ids[n - 1] == c else np.logaddexp(b[:-1], nb[:-1])
        new = can + lp[:, c]; out.append(float(np.logaddexp.reduce(new)))
        nb2, b2 = np.full(T + 1, -np.inf), np.full(T + 1, -np.inf)
        for t in range(T):
            nb2[t + 1] = np.logaddexp(new[t], nb2[t] + lp[t, c]); b2[t + 1] = np.logaddexp(b2[t], nb2[t]) + blank[t]
        nb, b = nb2, b2
    return np.array(out)


# ---------------------------------------------------------------- many words after every prefix at once
def _net(rd):
    if getattr(rd, 'net', None) is None:
        if isinstance(rd, FlareReader):
            from hush.flare_search import FlareNet
            rd.net = FlareNet(rd.m.decoder)
        else:
            from hush.beam import network
            rd.net = network(rd.m.decoder)
        assert rd.net is not None
    return rd.net


def _embed(net, tokens, pos):
    """Like net.embed, for pieces at different places."""
    net.embed(tokens[:1], int(pos.max()))      # makes the table of places long enough
    if hasattr(net, 'places'): return net.dec.embed_tokens.weight[tokens] + net.places[pos]
    emb, pe = net.dec.embed[0], net.dec.embed[1]; return emb(tokens) * pe.xscale + pe.pe[0, pos]


def words_table(rd, mem, W, lists):
    """W: the pieces of each word of a sentence. lists[i]: words (as pieces) to try after W[0..i-1].
    -> list of arrays: log p(word | words before, a new word starts), as words_after gives, but every shared piece is computed once."""
    net = _net(rd); line = [t for w in W for t in w]; at = np.cumsum([0] + [len(w) for w in W]).tolist()
    tokens, pos = [rd.end] + line, list(range(len(line) + 1)); up = [-1] + list(range(len(line)))        # nodes 0..n: the true sentence
    node, level = {}, [list(range(len(tokens)))]
    for i, L in enumerate(lists):                      # one node per different beginning of a word
        for w in L:
            if w == [rd.end]: continue
            for k in range(1, len(w) + 1): node.setdefault((i, tuple(w[:k])), None)
    deep = {}
    for i, w in node: deep.setdefault(len(w), []).append((i, w))
    for d in sorted(deep):
        new = []
        for i, w in deep[d]:
            node[i, w] = len(tokens); new.append(len(tokens)); up.append(at[i] if d == 1 else node[i, w[:-1]]); tokens.append(w[-1]); pos.append(at[i] + d)
        level.append(new)
    T, P = torch.tensor(tokens), torch.tensor(pos); see = torch.zeros(len(tokens), len(tokens), dtype=torch.bool)
    for n in range(len(tokens)):
        if up[n] >= 0: see[n] = see[up[n]]
        see[n, n] = True
    net.start(mem[0]); stop = torch.empty(len(tokens)).double(); keep = {}; want = {}
    for (i, w) in node: want.setdefault(at[i] if len(w) == 1 else node[i, w[:-1]], set()).add(w[-1])
    ends = {at[i] for i, L in enumerate(lists) if [rd.end] in L}
    for nodes in level:
        if not nodes: continue
        a, b = nodes[0], nodes[-1] + 1; mask = torch.zeros(b - a, b).masked_fill_(~see[a:b, :b], -math.inf); x = _embed(net, T[a:b], P[a:b])
        for l in net.layers: x = l.step(x, mask, None)
        for c in range(a, b, 256):
            lp = torch.log_softmax(net.out(net.norm(x[c - a:c - a + 256])).double(), -1); stop[c:min(c + 256, b)] = lp[:, rd.stop].logsumexp(-1)
            for n in range(c, min(c + 256, b)):
                for t in want.get(n, ()): keep[n, t] = float(lp[n - c, t])
                if n in ends: keep[n, rd.end] = float(lp[n - c, rd.end])
    net.stop(); out = []
    for i, L in enumerate(lists):
        r = []
        for w in L:
            s, n = -float(stop[at[i]]), at[i]
            if w == [rd.end]: r.append(s + keep[n, rd.end]); continue
            for k in range(len(w)): s += keep[n, w[k]]; n = node[i, tuple(w[:k + 1])]
            r.append(s + float(stop[n]))
        out.append(np.array(r))
    return out
