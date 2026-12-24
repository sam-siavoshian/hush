"""Exact scores of whole sentences under everything the beam search adds up (docs/research/r6_lattice.md).

The beam search builds sentences word piece by word piece. A sentence that is already written down can be scored in one
parallel pass instead: both attention decoders, both CTC layers and the language model, on the encoder outputs that are
already there. Used to judge sentences the search never tried, and to re-read the rest of a sentence after the user has
fixed a word. No model is loaded here: it borrows the recognizer's.
"""
import torch
import torch.nn.functional as F

BATCH = 32


class SentenceScorer:
    def __init__(self, rec):
        self.rec = rec
        self.eos = len(rec.token_list) - 1
        lm = rec.beam_search.scorers['lm']; self.lm = getattr(lm, 'lm', lm)   # without a personal language model on top
        self.second = rec.second_weight if rec.voting else 0.0
        c = rec.cfg
        d, k = 1.0 - c['ctc_weight'], c['ctc_weight']
        self.weights = dict(d1=d * (1 - self.second), d2=d * self.second, c1=k * (1 - self.second), c2=k * self.second, lm=c['lm_weight'])
        self.sentences = 0   # scored so far (for timing reports)

    @torch.no_grad()
    def set_input(self, enc):
        """enc: what Recognizer.encode returned, (first, second) or the first model's output alone."""
        e1, e2 = enc if isinstance(enc, tuple) else (enc, None)
        self.inputs = [('1', self.rec.model, e1)] + ([('2', self.rec.model2, e2)] if e2 is not None and self.second else [])
        self.ctc_lp = {n: m.ctc.log_softmax(e.unsqueeze(0))[0] for n, m, e in self.inputs}   # (frames, pieces)

    def _batch(self, toks):
        n, L = len(toks), max(map(len, toks)) + 1
        inp = torch.full((n, L), self.eos, dtype=torch.long); tgt = inp.clone(); valid = torch.zeros(n, L, dtype=torch.bool)
        for i, t in enumerate(toks):
            k = len(t)
            if k:
                x = torch.tensor(t, dtype=torch.long); inp[i, 1:k + 1] = x; tgt[i, :k] = x
            valid[i, :k + 1] = True
        return inp, tgt, valid, torch.ones(L, L, dtype=torch.bool).tril().unsqueeze(0)

    def _states(self, inp, mask):
        """Last hidden states per scorer and the layer that turns them into scores over word pieces."""
        n = inp.size(0)
        for name, m, e in self.inputs:
            dec = m.decoder
            x = dec.embed(inp)
            x = dec.decoders(x, mask, e.unsqueeze(0).expand(n, *e.shape), None)[0]
            yield 'd' + name, (dec.after_norm(x) if dec.normalize_before else x), dec.output_layer
        x = self.lm.embed(inp)
        yield 'lm', self.lm.encoder(x, mask.expand(n, -1, -1))[0], self.lm.decoder

    @torch.no_grad()
    def ctc(self, toks):
        """log P(sentence) under each CTC layer. Only the columns of the pieces that occur are used."""
        flat = torch.tensor([x for t in toks for x in t], dtype=torch.long)
        used, idx = torch.unique(flat, return_inverse=True)
        lens = torch.tensor([len(t) for t in toks]); n = len(toks)
        cols = torch.cat([torch.zeros(1, dtype=torch.long), used])
        out = {}
        for name, _, _ in self.inputs:
            lp = self.ctc_lp[name][:, cols]
            loss = F.ctc_loss(lp.unsqueeze(1).expand(-1, n, -1), idx + 1, torch.full((n,), lp.size(0), dtype=torch.long), lens, reduction='none')
            out['c' + name] = [-v if v < 1e8 else -1e4 for v in loss.tolist()]
        return out

    @torch.no_grad()
    def score(self, toks):
        """toks: lists of word pieces without <eos>. Per sentence a dict: d1, d2, lm (log-probability per piece, <eos>
        last), c1, c2 (whole sentence)."""
        out = [None] * len(toks)
        order = sorted(range(len(toks)), key=lambda i: len(toks[i]))
        self.sentences += len(toks)
        for a in range(0, len(order), BATCH):
            ix = order[a:a + BATCH]; part = [toks[i] for i in ix]
            inp, tgt, valid, mask = self._batch(part)
            res = [dict() for _ in ix]
            for name, h, head in self._states(inp, mask):
                lp = head(h[valid]).log_softmax(-1).gather(1, tgt[valid].unsqueeze(1))[:, 0]
                for r, v in zip(res, lp.split([len(t) + 1 for t in part])): r[name] = v.numpy().copy()
            for name, vals in self.ctc(part).items():
                for r, v in zip(res, vals): r[name] = v
            for i, r in zip(ix, res): out[i] = r
        return out

    @torch.no_grad()
    def distributions(self, toks):
        """For one sentence: {scorer: (len + 1, pieces) log-probabilities of every piece at every position}."""
        inp, _, _, mask = self._batch([toks])
        return {name: head(h[0]).log_softmax(-1) for name, h, head in self._states(inp, mask)}

    def total(self, s, w=None):
        """The beam search's score of a scored sentence."""
        w = w or self.weights
        return float(sum(v * (s[k].sum() if k in ('d1', 'd2', 'lm') else s[k]) for k, v in w.items() if v and k in s))
