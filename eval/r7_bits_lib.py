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
