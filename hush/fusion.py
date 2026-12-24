"""A small language model that has read the text before the cursor, inside the beam search.

`--context` lets the language model (Qwen2.5-0.5B) pick among 10 finished sentences. Here (`--context-search`) it scores words while
the search is still running, so that a word the context makes likely can survive (docs/research/r6_fusion.md).

The two vocabularies differ (5,000 lip-reading pieces, 150,000 LLM tokens), so scores are given per word:
  * a finished word gets the LLM's exact log-probability after the context and the words before it;
  * an unfinished word ("CONF...") gets an upper bound, the total probability of all LLM tokens that start with these
    letters or are a beginning of them. It can only fall while the word grows, so no hypothesis gets a free ride.
Every word is scored twice, after the context and after a neutral text (`plain`). Only a weighted difference enters the
beam, so a word counts mostly for how much likelier the context makes it, and little for being common.

WordTree keeps all hypotheses in ONE sequence of the LLM: the context is read once, each new word is appended once, and
an attention mask lets a word see only the context and its own predecessors. Shared beginnings cost nothing extra.
"""
import re
import time
import bisect
import numpy as np
import torch

LOG0 = -30.0          # floor of a word's or prefix's log-probability
WORDY = re.compile(r" ?[A-Za-z']+")


class Lexicon:
    """What the tokenizer's tokens spell: which tokens begin with some letters, and which spell a word."""
    def __init__(self, tok, token_list, vocab_size):
        strings = [tok.decode([i]) for i in range(min(len(tok), vocab_size))]
        wordy = sorted((s.lower(), i) for i, s in enumerate(strings) if WORDY.fullmatch(s))
        other = [i for i, s in enumerate(strings) if s and s.isascii() and not WORDY.fullmatch(s)]
        eot = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids('<|endoftext|>')} if i is not None and i < vocab_size]
        self.tok, self.fold, self.n_wordy = tok, [s for s, _ in wordy], len(wordy)
        self.order = [i for _, i in wordy] + sorted(set(other) | set(eot))   # the English part of the vocabulary
        self.row = {t: k for k, t in enumerate(self.order)}
        self.exact = {}                                                       # spelled letters -> rows
        for k, s in enumerate(self.fold): self.exact.setdefault(s, []).append(k)
        self.pieces = [(k, p[1:].lower()) for k, p in enumerate(token_list) if p.startswith('▁')]
        self.starts = {sp: self._table(sp) for sp in (True, False)}
        self._chains, self._ranges = {}, {}

    def _table(self, space):
        lo, hi, pi, pk = [], [], [], []
        for k, (_, s) in enumerate(self.pieces):
            s = (' ' if space else '') + s
            a, b, pre = self.span(s, False)
            lo.append(a); hi.append(b); pi += [k] * len(pre); pk += pre
        return tuple(torch.tensor(v, dtype=torch.long) for v in (lo, hi, pi, pk))

    def span(self, s, keep=True):
        """Rows of the tokens that begin with s, as a range, and rows of the tokens that are a proper beginning of s."""
        r = self._ranges.get(s) if keep else None
        if r is None:
            a = bisect.bisect_left(self.fold, s); b = bisect.bisect_left(self.fold, s + '\x7f')
            pre = [k for n in range(1, len(s)) for k in self.exact.get(s[:n], ())]
            r = (a, b, pre)
            if keep: self._ranges[s] = r
        return r

    def chains(self, w, space):
        """Token sequences (as the tokenizer writes them) of a word in lower case and capitalised, when they take
        more than one token, and rows of the single tokens that spell it."""
        key = (w, space); c = self._chains.get(key)
        if c is None:
            pre = ' ' if space else ''; low = w.lower()
            multi = []
            for v in dict.fromkeys((low, low.capitalize())):
                ids = self.tok(pre + v, add_special_tokens=False)['input_ids']
                if len(ids) > 1 and all(t in self.row for t in ids): multi.append(ids)
            c = self._chains[key] = (self.exact.get(pre + low, []), multi)
        return c


class WordTree:
    def __init__(self, lm, tok, token_list, max_nodes=6000):
        self.lm = lm
        emb = lm.get_input_embeddings().weight
        self.lex = Lexicon(tok, token_list, emb.shape[0])
        self.device, self.dtype, self.E = emb.device, emb.dtype, lm.get_output_embeddings().weight.detach()
        self.order = torch.tensor(self.lex.order, device=self.device)
        self.n_vocab = len(token_list)
        self.piece_ids = torch.tensor([k for k, _ in self.lex.pieces])
        self.max_nodes = max_nodes
        self.n_forward = self.n_tokens = 0
        self.clear()

    def clear(self):
        from transformers import DynamicCache
        self.cache, self.n = DynamicCache(), 0
        self.vis = np.zeros((256, 256), bool)       # which positions of the one sequence each position may see
        self.pos, self.space, self.child = [], [], {}
        self.h, self.logz, self.start, self.ends = {}, {}, {}, {}
        self._pre = {}

    # ---- the LLM
    def _grow(self, n):
        if n > len(self.vis):
            m = max(n, 2 * len(self.vis)); v = np.zeros((m, m), bool); v[:len(self.vis), :len(self.vis)] = self.vis; self.vis = v

    @torch.no_grad()
    def _run(self, toks, keep):
        """Append tokens (their rows of self.vis and self.pos are set) and read the LLM's output at the kept ones."""
        n0, n1 = self.n, self.n + len(toks)
        mask = torch.from_numpy(self.vis[n0:n1, :n1].copy())[None, None].to(self.device)
        o = self.lm.model(input_ids=torch.tensor([toks], device=self.device), attention_mask=mask, past_key_values=self.cache,
                          position_ids=torch.tensor([self.pos[n0:n1]], device=self.device), use_cache=True)
        self.n = n1; self.n_forward += 1; self.n_tokens += len(toks)
        if not keep: return
        h = o.last_hidden_state[0, [k - n0 for k in keep]]
        lg = (h.to(self.E.dtype) @ self.E.T).index_select(1, self.order).float().cpu()
        z = torch.logsumexp(lg, 1)
        p = (lg - z[:, None]).exp()
        nw = self.lex.n_wordy
        cum = torch.cat([torch.zeros(len(p), 1, dtype=torch.float64), p[:, :nw].double().cumsum(1)], 1)
        ends = p[:, nw:].sum(1).clamp_min(1e-13).log()
        h = h.float().cpu()
        for j, k in enumerate(keep):
            lo, hi, pi, pk = self.lex.starts[self.space[k]]
            m = (cum[j, hi] - cum[j, lo]).float()
            m.index_add_(0, pi, p[j, pk])
            s = torch.full((self.n_vocab,), LOG0); s[self.piece_ids] = m.clamp(1e-13, 1.0).log()
            self.h[k], self.logz[k], self.start[k], self.ends[k] = h[j], float(z[j]), s.numpy(), float(ends[j])

    def root(self, text):
        """Read a text; returns the node after it."""
        bos = self.lex.tok.bos_token or '<|endoftext|>'
        ids = self.lex.tok(bos + text, add_special_tokens=False)['input_ids']
        n0 = self.n; n1 = n0 + len(ids); self._grow(n1)
        for k in range(n0, n1): self.vis[k, n0:k + 1] = True
        self.pos += list(range(len(ids))); self.space += [True] * (len(ids) - 1) + [bool(text)]
        self._run(ids, [n1 - 1])
        return n1 - 1

    def mark(self):
        return self.n

    def rewind(self, n):
        """Forget everything appended after mark() returned n (the next sentence, same context), also what a call that
        failed half-way left behind."""
        have = self.cache.get_seq_length()
        if have > n: self.cache.crop(n - have)    # minus the number of positions to drop
        self.vis[n:] = False; self.vis[:, n:] = False
        self.n = n; self.pos, self.space = self.pos[:n], self.space[:n]
        self.child = {k: v for k, v in self.child.items() if v < n}
        for d in (self.h, self.logz, self.start, self.ends):
            for k in [k for k in d if k >= n]: del d[k]
        self._pre = {}

    # ---- scores
    def _rows(self, node, rows):
        return (self.E[self.order[rows]].float().cpu() @ self.h[node]) - self.logz[node]

    def prefix(self, node, s):
        """Upper bound on log P(the next word begins with the letters s)."""
        key = (node, s); v = self._pre.get(key)
        if v is None:
            a, b, pre = self.lex.span((' ' if self.space[node] else '') + s.lower())
            rows = list(range(a, b)) + pre
            v = max(LOG0, min(0.0, float(torch.logsumexp(self._rows(node, rows), 0)))) if rows else LOG0
            self._pre[key] = v
        return v

    def _plan(self, node, w):
        """(rows of single tokens and their scores, the multi-token spelling to follow or None)."""
        key = (node, w, 'plan'); v = self._pre.get(key)
        if v is None:
            single, multi = self.lex.chains(w, self.space[node])
            rows = single + [self.lex.row[c[0]] for c in multi]
            s = self._rows(node, rows).tolist() if rows else []
            ones, firsts = s[:len(single)], s[len(single):]
            chain = None
            if firsts:
                j = max(range(len(firsts)), key=firsts.__getitem__)
                if not ones or firsts[j] > max(ones): chain = (multi[j], firsts[j])
            v = self._pre[key] = (single, ones, chain)
        return v

    def _child(self, parent, t, toks, keep):
        """The node after token t; a new one is put on the list of tokens to read."""
        c = self.child.get((parent, t))
        if c is None:
            c = self.n + len(toks); self._grow(c + 1)
            self.vis[c] = self.vis[parent]; self.vis[c, c] = True
            self.pos.append(self.pos[parent] + 1); self.space.append(True)
            self.child[(parent, t)] = c; toks.append(t); keep.append(c)
        return c

    def prepare(self, wants):
        """wants: (node, word, also_after). Runs the LLM once on every token still missing, so that word() - and with
        also_after, start() and prefix() after the word - can be answered."""
        toks, keep = [], []
        for node, w, after in wants:
            single, ones, chain = self._plan(node, w)
            if chain is not None:
                for t in chain[0][:-1] if not after else chain[0]: node = self._child(node, t, toks, keep)
            elif single and after:
                self._child(node, self.lex.order[single[max(range(len(ones)), key=ones.__getitem__)]], toks, keep)
        if toks: self._run(toks, keep)

    def prefetch(self, starts, sentences):
        """Read whole sentences after each node of `starts` in one go, spelled the usual way. Only saves time: what the
        LLM turns out to want spelled differently is read when it is asked for."""
        toks, keep = [], []
        for start in starts:
            for words in sentences:
                node = start
                for j, w in enumerate(words):
                    v = w.lower(); v = v.capitalize() if j == 0 or v == 'i' or v.startswith("i'") else v
                    for t in self.lex.tok((' ' if j or self.space[start] else '') + v, add_special_tokens=False)['input_ids']:
                        node = self._child(node, t, toks, keep)
        if toks: self._run(toks, keep)

    def sentence(self, node, words):
        """log P(words, end | what node has read)."""
        total = 0.0
        for w in words:
            self.prepare([(node, w, True)]); lp, node = self.word(node, w); total += lp
        return total + self.ends[node]

    def word(self, node, w):
        """(log P(w | what node has read), node after w or None if it was not prepared)."""
        key = (node, w); v = self._pre.get((key, 'w'))
        if v is not None and v[1] is not None: return v
        single, ones, chain = self._plan(node, w)
        if chain is not None:
            ids, lp = chain; k = node
            for a, b in zip(ids, ids[1:]):
                k = self.child[(k, a)]; lp += float(self._rows(k, [self.lex.row[b]])[0])
            parts, end = ones + [lp], self.child.get((k, ids[-1]))
        elif single:
            j = max(range(len(ones)), key=ones.__getitem__)
            parts, end = ones, self.child.get((node, self.lex.order[single[j]]))
        else:
            parts, end = [LOG0], node            # letters the tokenizer cannot spell: no opinion, keep reading from here
        v = self._pre[(key, 'w')] = (max(LOG0, min(0.0, float(np.logaddexp.reduce(parts)))), end)
        return v


class OutOfTime(Exception):
    """The search with context has used up its time: the sentence of the search without it stays."""


class Fusion:
    """Scores for the hypotheses of one sentence. A state is (node after the context's reading of the finished words, the
    same for the neutral reading, their two log-probabilities, words begun, letters of the unfinished word or None).

        total = w_ctx * log P(words | context) + w_plain * log P(words | neutral text) + w_word * words

    K, margin: only the K best continuations of a step, no more than margin worse than the best one, are looked at.
    beam: hypotheses kept by the search with context (None: as many as the search without it).
    min_gain, earlier [(gain, words), ...], sure: see fits().
    seconds: the most fits() and the search with context may take together; after that fits() says no and step() raises
    OutOfTime. Looked at between two calls of the LLM, so it can be passed by the length of one.
    """
    def __init__(self, tree, pieces, ctx, plain, w_ctx=0.7, w_plain=-0.5, w_word=0.0, w_end=1.0, K=60, weights=None, margin=float('inf'), min_gain=None, earlier=(), sure=None, beam=None, seconds=None):
        self.weights = weights or {}        # of the beam's other scorers while this one is in use, e.g. {'lm': 0.2}
        self.tree, self.ctx, self.plain = tree, ctx, plain
        self.w_ctx, self.w_plain, self.w_word, self.w_end = w_ctx, w_plain, w_word, w_end
        self.min_gain, self.earlier, self.gain, self.guess = min_gain, earlier, None, []
        self.sure, self.beam, self.seconds, self.until = sure, beam, seconds, None
        self.K, self.margin = K, margin
        self.pieces, self.eos = pieces, len(pieces) - 1
        self.starts = [p.startswith('▁') for p in pieces]

    def late(self):
        return self.until is not None and time.perf_counter() > self.until

    def fits(self, text, confidence=None):
        """Is this context worth a second search? text: the first guess of a search without it, and how sure that is
        (hush.quality.confidence); surer than `sure`, it stays. Else True if the LLM finds the guess
        clearly likelier after the context than after the neutral text: by more than min_gain (log-probability per word).
        One short sentence says little, so the gains of the `earlier` sentences of the same text count too; min_gain is
        (what one sentence alone, or with one before it, has to show; what is enough with more before it)."""
        self.until = None if self.seconds is None else time.perf_counter() + self.seconds
        self.guess = text.split()
        if self.min_gain is None: return True
        if not self.guess or self.late() or (self.sure is not None and confidence is not None and confidence >= self.sure): return False
        self.measure()
        gains, counts = zip(self.gain, *self.earlier)
        return sum(gains) > self.min_gain[len(gains) > 2] * sum(counts) and not self.late()

    def measure(self):
        """How much likelier the context makes the first guess: (log-probability, words)."""
        self.tree.prefetch([self.ctx, self.plain], [self.guess])
        self.gain = (self.tree.sentence(self.ctx, self.guess) - self.tree.sentence(self.plain, self.guess), len(self.guess))

    def start(self):
        return (self.ctx, self.plain, 0.0, 0.0, 0, None)

    def value(self, a, b, words):
        return self.w_ctx * a + self.w_plain * b + self.w_word * words

    def step(self, states, cands):
        """states: of the running hypotheses. cands: (index of the hypothesis, next piece, score of everything but the
        LLM, not used here). Returns the LLM's totals for the extended hypotheses and a function j -> state of candidate j."""
        if self.late(): raise OutOfTime
        t = self.tree; ends = sorted({k for k, p, _ in cands if self.starts[p] or p == self.eos})
        wants = []
        for k in ends:
            nc, np_, _, _, _, pend = states[k]
            if pend: wants += [(nc, pend, True), (np_, pend, True)]
        if wants: t.prepare(wants)
        after = {}
        for k in ends:
            nc, np_, a, b, n, pend = states[k]
            if pend:
                (la, nc), (lb, np_) = t.word(nc, pend), t.word(np_, pend)
                a, b = a + la, b + lb
            after[k] = (nc, np_, a, b, n)
        new, ab = [], []
        for k, p, _ in cands:
            if p == self.eos:
                nc, np_, a, b, n = after[k]
                new.append((nc, np_, a, b, n, None))
                ab.append((a + self.w_end * t.ends[nc], b + self.w_end * t.ends[np_], n))
            elif self.starts[p]:
                nc, np_, a, b, n = after[k]
                new.append((nc, np_, a, b, n + 1, self.pieces[p][1:]))
                ab.append((a + float(t.start[nc][p]), b + float(t.start[np_][p]), n + 1))
            else:
                nc, np_, a, b, n, pend = states[k]
                pend = (pend or '') + self.pieces[p]; n = max(n, 1)
                new.append((nc, np_, a, b, n, pend))
                ab.append((a + t.prefix(nc, pend), b + t.prefix(np_, pend), n))
        return [self.value(*x) for x in ab], new.__getitem__


class ContextReader:
    """What the app holds: the LLM with the last ~100 words read, ready to score the next sentence."""
    SETTINGS = dict(w_ctx=0.85, w_plain=-0.55, K=40, margin=6.0, min_gain=(0.6, 0.4), sure=-0.2, seconds=3.0, weights={'lm': 0.0})     # all chosen on LRS3 clips 0-199
    # what the context is measured against: everyday text without a subject
    NEUTRAL = ("I think that is the main point. We talked about it for a while, and then we moved on. There are a few more things "
               "we have to do. It was a good day, and I'm glad you could be here.")

    def __init__(self, lm, tok, rec, **settings):
        from hush.beam import FastBeamSearch
        if not (rec.fast_search and FastBeamSearch.supports(rec.beam_search, rec.device)):
            raise RuntimeError('only with hush/beam.py')
        if getattr(rec, 'plm', None) is not None:
            raise RuntimeError('not tried together with a personal language model')
        self.rec, token_list = rec, rec.token_list
        self.tree, self.token_list = WordTree(lm, tok, token_list), token_list
        self.settings = dict(self.SETTINGS, **settings)
        self.plain = self.tree.root(self.NEUTRAL); self.base = self.tree.mark()
        self.text = self.node = self.last = None
        self.earlier = []

    EARLIER = 4       # so many sentences before this one have a say in whether the context fits
    @staticmethod
    def goes_on(old, new):
        """Is `new` the text before the cursor after more was written at the end of `old`?"""
        old, new = old.split(), new.split(); tail = old[-5:]
        return bool(tail) and any(new[i:i + len(tail)] == tail for i in range(len(new) - len(tail) + 1))

    def _remember(self, text):
        """What the last sentence said about the context, before the context is replaced by `text`."""
        was = self.last[0] if self.last else self.text; gain = None
        if text == was: return                       # the same sentence once more, or nothing was typed: it counts once
        if self.last and was and self.goes_on(was, text):
            f = self.last[1]
            if f.gain is None and f.guess:           # there was no need or no time to ask while you waited
                self.tree.rewind(self.ready); f.measure()
            gain = f.gain
        self.earlier = (self.earlier + ([gain] if gain else []))[-self.EARLIER:] if was and self.goes_on(was, text) else []
        self.last = None

    def prime(self, context):
        """Read the context now (e.g. right after a sentence is typed), so that the next search need not wait for it."""
        from hush.llm import NBestRescorer
        text = NBestRescorer.last_words(context or '')
        self._remember(text)
        if text != self.text:
            self.tree.rewind(self.base)
            self.text, self.node = text, self.tree.root(text) if text else None
            self.ready = self.tree.mark()

    def fusion(self, context):
        """The Fusion for the next sentence, or None without context: then the search is the plain one."""
        self.prime(context)
        if self.node is None: return None
        self.tree.rewind(self.ready)
        f = Fusion(self.tree, self.token_list, self.node, self.plain, earlier=tuple(self.earlier), **self.settings)
        self.last = (self.text, f)
        return f
