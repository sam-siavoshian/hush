"""Personal language model: your own text as a second prior inside the beam search.

EXPERIMENTAL, off by default, behind the hidden flag `--personal-lm`. Measured on LRS3 (docs/research/personal_lm.md):
text on the subject being dictated took 1.5 points off the word error rate (461 test clips), text of an unrelated
talk added 0.9, and a large mixed folder changed nothing. Do not make it a default.

The video cannot tell look-alike words apart; only a prior can. The built-in language model learned from TED talks.
This adds counts of word-piece sequences (1 to `order` pieces) from text you wrote: what Hush typed for you
before, and any text files in ~/.hush/writing/. At each step of the beam search the built-in model's probability
of the next piece is mixed with those counts, lowest order first:

    p_k(piece | history) = (1 - l_k) * p_{k-1}(piece | history) + l_k * count_k(history, piece) / count_k(history)
    l_k = min(cap_k, count_k(history) / (count_k(history) + alpha_k)),        p_0 = the built-in model

so a history you never wrote leaves the built-in model untouched (as does the end of the sentence), and no amount
of text can push its share below 1 - cap. The beam then uses  log p_0 + gain * (log p_N - log p_0)  where it used
log p_0  (same weight, 0.3). With boost_only (the default) p_N is divided by the built-in model's remaining share,
so a piece you never wrote after this history keeps its score exactly and only pieces you did write gain.
Costs a dictionary lookup per hypothesis and step. Measured in docs/research/personal_lm.md (eval/plm_*.py).
"""
import os, glob, threading
import torch
from espnet.nets.scorer_interface import BatchScorerInterface
from hush.bias import SPM

HOME = os.path.expanduser('~/.hush')
WRITING_DIR = os.path.join(HOME, 'writing')
MAX_WORDS = 300000     # of imported writing: the newest files win
DEFAULTS = dict(order=4, alpha1=500.0, alpha=2.0, cap1=0.3, cap=0.3, gain=1.0, boost_only=True)   # tuned on LRS3 split A (eval/plm_tune.py)


class PersonalLM:
    def __init__(self, token_list, spm_path=SPM, **kw):
        import sentencepiece as spm
        cfg = dict(DEFAULTS, **kw)
        self.order, self.gain, self.boost_only = int(cfg['order']), float(cfg['gain']), bool(cfg['boost_only'])
        self.alpha = [float(cfg['alpha1'])] + [float(cfg['alpha'])] * (self.order - 1)
        self.cap = [float(cfg['cap1'])] + [float(cfg['cap'])] * (self.order - 1)
        self.sp = spm.SentencePieceProcessor(model_file=spm_path)
        self.idx = {t: i for i, t in enumerate(token_list)}
        self.n_vocab, self.eos = len(token_list), len(token_list) - 1
        self.counts = {}    # history (tuple of 0..order-1 piece ids) -> {piece id: count}
        self.total = {}     # history -> sum of its counts
        self.n_pieces = 0
        self._lock = threading.Lock()   # the app adds a typed sentence while the next one may be decoding
        self._mix = {}      # history of order-1 pieces -> (share left to the lower orders, piece ids, weights)
        self._uni = None

    def __len__(self):
        return self.n_pieces

    def pieces(self, text):
        """Runs of piece ids for a text; a piece the model does not have (e.g. a digit) ends a run."""
        from hush.adapt import normalize_text
        runs, run = [], []
        for p in self.sp.encode(normalize_text(text), out_type=str):
            i = self.idx.get(p)
            if i is None:
                if run: runs.append(run)
                run = []
            else:
                run.append(i)
        if run: runs.append(run)
        return runs

    def add(self, text, sign=1):
        """Count the piece sequences of a text (sign=-1 takes them out again, e.g. a sentence that was corrected).
        Sequences never run from one added text into the next."""
        runs = self.pieces(text)
        with self._lock:
            for run in runs:
                self.n_pieces += sign * len(run)
                for j, t in enumerate(run):
                    for k in range(min(self.order, j + 1)):
                        h = tuple(run[j - k:j])
                        c = self.counts.setdefault(h, {})
                        c[t] = c.get(t, 0) + sign
                        self.total[h] = self.total.get(h, 0) + sign
                        if c[t] <= 0: del c[t]
                        if self.total[h] <= 0:
                            self.counts.pop(h, None); self.total.pop(h, None)
            self._mix = {}; self._uni = None

    def remove(self, text):
        self.add(text, -1)

    def _lam(self, k, total):
        return min(self.cap[k], total / (total + self.alpha[k]))

    def token_delta(self, history, tok, logp):
        """log p_N(tok | history) - log p_0, for one piece whose built-in log-probability is logp (for n-best
        re-scoring and tests; the beam search uses fuse)."""
        import math
        if tok == self.eos: return 0.0
        p0 = p = math.exp(logp); keep = 1.0
        for k in range(min(self.order, len(history) + 1)):
            h = tuple(history[len(history) - k:])
            n = self.total.get(h)
            if not n: break     # a longer history cannot have been seen either
            lam = self._lam(k, n); keep *= 1 - lam
            p = (1 - lam) * p + lam * self.counts[h].get(tok, 0) / n
        if self.boost_only: p /= keep
        return self.gain * (math.log(max(p, 1e-30)) - math.log(max(p0, 1e-30)))

    def _single(self):
        """Single-piece counts as a dense vector, with their share: p_1 = (1 - l_1) * p_0 + dense."""
        if self._uni is None:
            n = self.total.get((), 0); lam = self._lam(0, n) if n else 0.0
            u = torch.zeros(self.n_vocab)
            if n:
                c = self.counts[()]
                u[torch.tensor(list(c), dtype=torch.long)] = torch.tensor(list(c.values()), dtype=torch.float32) * (lam / n)
            self._uni = (lam, u / (1 - lam) if self.boost_only else u)
        return self._uni

    def _mixture(self, history):
        """Orders 2 and up folded into one sparse update for this history: p_N = keep * p_1 + weights at pieces."""
        m = self._mix.get(history)
        if m is None:
            keep, acc = 1.0, {}
            for k in range(1, min(self.order, len(history) + 1)):
                h = history[len(history) - k:]
                n = self.total.get(h)
                if not n: break     # a longer history cannot have been seen either
                lam = self._lam(k, n)
                keep *= 1 - lam
                for t in acc: acc[t] *= 1 - lam
                for t, c in self.counts[h].items():
                    acc[t] = acc.get(t, 0.0) + lam * c / n
            if self.boost_only:     # pieces you did not write after this history keep their score
                z = keep * (1 - self._single()[0])
                acc = {t: v / z for t, v in acc.items()}; keep = 1.0
            if len(self._mix) > 20000: self._mix = {}
            m = self._mix[history] = (keep, torch.tensor(list(acc), dtype=torch.long), torch.tensor(list(acc.values()), dtype=torch.float32))
        return m

    def fuse(self, logp, ys):
        """logp: (n, vocab) built-in log-probabilities of the next piece for prefixes ys (n, length, starting with
        <sos>). Returns the fused log-probabilities."""
        if not self.n_pieces:
            return logp
        n = self.order - 1
        hist = ys[:, 1:][:, -n:].tolist() if n else [[]] * len(ys)
        keep, lens, cols, vals = [], [], [], []
        with self._lock:
            lam, uni = self._single()
            for h in hist:
                k, i, v = self._mixture(tuple(h))
                keep.append(k); lens.append(len(i))
                if len(i): cols.append(i); vals.append(v)
        p = logp.float().exp()
        if not self.boost_only:
            k = torch.tensor(keep).unsqueeze(1)
            p *= (1 - lam) * k; uni = uni * k
        p += uni
        if cols:
            rows = torch.repeat_interleave(torch.arange(len(hist)), torch.tensor(lens))
            p.index_put_((rows, torch.cat(cols)), torch.cat(vals), accumulate=True)
        out = p.clamp_min_(1e-30).log_().to(logp.dtype)
        if self.gain != 1.0:
            out = logp + self.gain * (out - logp)
        out[:, self.eos] = logp[:, self.eos]    # where a sentence ends is not learned from running text
        return out


class FusedLM(torch.nn.Module, BatchScorerInterface):
    """The beam search's language model with a PersonalLM mixed in. Stands where the built-in one stood."""
    def __init__(self, lm, plm):
        super().__init__()
        self.lm, self.plm = lm, plm

    def init_state(self, x):
        return self.lm.init_state(x)

    def batch_init_state(self, x):
        return self.lm.batch_init_state(x)

    def select_state(self, state, i, new_id=None):
        return self.lm.select_state(state, i, new_id)

    def final_score(self, state):
        return self.lm.final_score(state)

    def score(self, y, state, x):
        logp, state = self.lm.score(y, state, x)
        return self.plm.fuse(logp.unsqueeze(0), y.unsqueeze(0))[0], state

    def batch_score(self, ys, states, xs):
        logp, states = self.lm.batch_score(ys, states, xs)
        return self.plm.fuse(logp, ys), states


def attach(beam_search, plm):
    """Put plm into a beam search's language model (in place); plm=None takes it out again."""
    lm = beam_search.scorers.get('lm')
    if lm is None:
        return False
    base = lm.lm if isinstance(lm, FusedLM) else lm
    new = FusedLM(base, plm) if plm is not None else base
    for d in (beam_search.scorers, beam_search.full_scorers, beam_search.nn_dict):
        if 'lm' in d: d['lm'] = new
    return plm is not None


def history_texts(home=HOME):
    """Sentences Hush already keeps from normal use: what it typed with confidence (auto/), your corrections
    (calib/fix_*; not the training prompts, which are not your words) and --keep-history records."""
    import json
    out = []
    for pat in ('auto/auto_*.txt', 'calib/fix_*.txt'):
        for f in sorted(glob.glob(os.path.join(home, pat))):
            try: out.append(open(f, encoding='utf-8').read())
            except (OSError, UnicodeError): pass
    have = {t.strip().rstrip('.?!') for t in out}   # with --keep-history a sentence is in auto/ and history/: count it once
    for f in sorted(glob.glob(os.path.join(home, 'history', '*.json'))):
        try: t = json.load(open(f, encoding='utf-8'))['text']
        except Exception: continue
        if isinstance(t, str) and t.strip().rstrip('.?!') not in have: out.append(t)
    return [t for t in out if t and t.strip()]


def writing_texts(folder=WRITING_DIR, max_words=MAX_WORDS):
    """Lines of the plain-text files (.txt, .md) in the writing folder, newest file first, up to max_words."""
    files = [f for ext in ('*.txt', '*.md') for f in glob.glob(os.path.join(folder, '**', ext), recursive=True)]
    out, n = [], 0
    for f in sorted(files, key=lambda f: -os.path.getmtime(f)):
        try: lines = open(f, encoding='utf-8', errors='ignore').read().splitlines()
        except OSError: continue
        for line in lines:
            if n >= max_words: return out
            if line.strip():
                out.append(line); n += len(line.split())
    return out


def load_personal(token_list, home=HOME, writing=None, **kw):
    """PersonalLM from the history Hush keeps and the writing folder. Returns (plm, words of history, of writing)."""
    plm = PersonalLM(token_list, **kw)
    hist, wr = history_texts(home), writing_texts(writing or os.path.join(home, 'writing'))
    for t in hist + wr:
        plm.add(t)
    return plm, sum(len(t.split()) for t in hist), sum(len(t.split()) for t in wr)
