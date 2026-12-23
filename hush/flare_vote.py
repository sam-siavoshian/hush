"""FLARE votes beside Hush's main model (python -m hush.app --flare; off by default, experimental).

FLARE (hush/flare.py) spells with other word pieces, so it cannot vote inside Hush's beam search. Instead both read the
sentence and list their best candidates; each then scores the other's, and the sentence with the best sum wins:
Hush's score + WEIGHT x FLARE's log-probability. It reads the same mouth crops Hush keeps already; no face picture is used.
With --flare the second Hush model stays out: it added nothing beside FLARE, and memory and time stay about as today.
A personal model must have been trained with FLARE (hush.adapt --flare) for it to vote; anything that goes wrong here ends
in today's path, never in no text. Measured in docs/research/r6_flare.md. The weights come from the authors' page (hush/flare_get.py);
its licence section says what is known about using them.
"""
import os
import re
import subprocess
import sys
import torch
import torch.nn.functional as F
from hush.flare import EOS, Flare

WEIGHT = 0.9   # as much as Hush's two attention decoders together: an equal vote, not a tuned number
KEEP = 10      # candidates taken from each side
MEMORY = 2.5   # GB that must be free before the weights are loaded (they take 1.6)
TRAINING = 6.0 # GB more that personal training needs for a while (measured: 5.6 with clips of up to 8 seconds)


def free_memory():
    """GB of memory that programs can still get, or None if this system does not say."""
    try:
        if sys.platform == 'darwin':
            out = subprocess.run(['vm_stat'], capture_output=True, text=True, timeout=5).stdout
            page = int(re.search(r'page size of (\d+)', out)[1]); n = lambda k: int(re.search(rf'Pages {k}:\s+(\d+)', out)[1])
            return page * (n('free') + n('inactive') + n('speculative') + n('purgeable')) / 1e9
        return int(re.search(r'MemAvailable:\s+(\d+)', open('/proc/meminfo').read())[1]) / 1e6
    except Exception:
        return None


def give_back():
    """Return freed memory to the system (Linux keeps it in the process otherwise)."""
    import gc
    gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()      # what Hush's own training kept on the Mac GPU
    if sys.platform.startswith('linux'):
        import ctypes
        try: ctypes.CDLL('libc.so.6').malloc_trim(0)
        except Exception: pass


def open_voter(path='auto', quantize=False, say=print):
    """The voter for --flare [FILE], or None after saying why not. 'auto': the authors' weights, downloaded the first time."""
    try:
        if path == 'auto':
            from hush import flare_get
            path = f'{flare_get.HOME}/large/flare.pt'
            if not os.path.exists(path):
                say("FLARE is not here yet. Fetching it once from its authors' page (1.7 GB, 0.8 GB of it kept in ~/.hush/flare).\n"
                    'Part of its training video was for research only: docs/research/r6_flare.md, "licences".')
                flare_get.get('large')
        free = free_memory()
        if free is not None and free < MEMORY:
            raise MemoryError(f'needs {MEMORY} GB of free memory, there is {free:.1f} GB')
        return FlareVoter(path, quantize=quantize)
    except (Exception, KeyboardInterrupt) as e:
        say(f'FLARE is not used ({e or type(e).__name__}); Hush reads as usual'); return None

ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = '_ _ twenty thirty forty fifty sixty seventy eighty ninety'.split()
ORDINAL = dict(one='first', two='second', three='third', five='fifth', eight='eighth', nine='ninth', twelve='twelfth')


def say(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + (' ' + ONES[n % 10] if n % 10 else '')
    if n < 1000: return ONES[n // 100] + ' hundred' + (' ' + say(n % 100) if n % 100 else '')
    for size, name in ((10 ** 9, 'billion'), (10 ** 6, 'million'), (1000, 'thousand')):
        if n >= size: return say(n // size) + ' ' + name + (' ' + say(n % size) if n % size else '')


def year(n):
    if not (1100 <= n < 2000 or 2010 <= n < 2100): return say(n)
    a, b = divmod(n, 100)
    return say(a) + (' hundred' if b == 0 else (' oh ' if b < 10 else ' ') + say(b))


def _ending(n, s):
    w = (year(n) if 1000 <= n < 10000 else say(n)).split()
    if s == 's': w[-1] = w[-1][:-1] + 'ies' if w[-1].endswith('y') else w[-1] + ('es' if w[-1].endswith('x') else 's')
    else: w[-1] = ORDINAL.get(w[-1], w[-1][:-1] + 'ieth' if w[-1].endswith('y') else w[-1] + 'th')
    return ' '.join(w)


def as_hush_writes(text):
    """FLARE's spelling (lower case, digits: '50 of us') -> that of Hush's models ('FIFTY OF US', 'TO MORROW')."""
    t = text.lower().replace('\u2019', "'").replace(',', '').replace('%', ' percent ')
    t = re.sub(r'(\d{1,12})(st|nd|rd|th|s)\b', lambda m: _ending(int(m[1]), m[2]), t)
    t = re.sub(r'\d{1,12}', lambda m: ' ' + (year(int(m[0])) if len(m[0]) == 4 else say(int(m[0]))) + ' ', t)
    t = re.sub(r"[^a-z0-9' ]+", ' ', t).upper()
    return re.sub(r'\bTOMORROW\b', 'TO MORROW', ' '.join(t.split()))


class HushScores:
    """The score Hush's own beam search would give a complete sentence (decoders, CTC, language model, your words)."""
    def __init__(self, rec):
        from hush.adapt import Tokenizer
        self.rec, self.tok, self.eos = rec, Tokenizer(rec.token_list), len(rec.token_list) - 1

    def _attention(self, model, enc, x, y, keep, mask):
        lp = model.decoder(x, mask, enc.unsqueeze(0).expand(len(x), *enc.shape), None)[0].log_softmax(-1)
        return (lp.gather(2, y[..., None])[..., 0] * keep).sum(1)

    def _ctc(self, model, enc, ids):
        lp = model.ctc.log_softmax(enc.unsqueeze(0)).transpose(0, 1)
        n = torch.tensor([len(i) for i in ids]); T = lp.shape[0]
        v = -F.ctc_loss(lp.expand(T, len(ids), lp.shape[-1]), torch.tensor([t for i in ids for t in i]), torch.full((len(ids),), T), n, blank=0, reduction='none')
        return torch.where(torch.isfinite(v), v, torch.full_like(v, -1e4))

    def _words(self, bias, ids):
        """What hush/bias.py adds along the sentence for the user's own words."""
        out = []
        for i in ids:
            state, s = (0, 0), 0.
            for t in i + [self.eos]:
                s += float(bias._scores(state)[t]); state = bias._step(state, t)
            out.append(s)
        return torch.tensor(out)

    def __call__(self, enc, texts):
        from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
        rec, bs = self.rec, self.rec.beam_search
        ids = [self.tok(t) for t in texts]; L = max(map(len, ids)) + 1
        x = torch.tensor([[self.eos] + i + [self.eos] * (L - 1 - len(i)) for i in ids])
        y = torch.tensor([i + [self.eos] * (L - len(i)) for i in ids])
        keep = torch.arange(L)[None] <= torch.tensor([[len(i)] for i in ids]); mask = subsequent_mask(L).unsqueeze(0)
        e = enc if isinstance(enc, tuple) else (enc,); s = {}
        for m, n, v in zip(rec.models(), ('', '2'), e):
            s['decoder' + n], s['ctc' + n] = self._attention(m, v, x, y, keep, mask), self._ctc(m, v, ids)
        if bs.weights.get('lm') and 'lm' in bs.scorers:
            lm = bs.scorers['lm']; h, _ = lm.encoder(lm.embed(x), mask.expand(len(ids), L, L))
            s['lm'] = (lm.decoder(h).log_softmax(-1).gather(2, y[..., None])[..., 0] * keep).sum(1)
        if 'vocab' in bs.scorers: s['vocab'] = self._words(bs.scorers['vocab'], ids)
        if bs.weights.get('length_bonus'): s['length_bonus'] = torch.tensor([float(len(i)) for i in ids])
        total = sum(bs.weights.get(k, 0) * v for k, v in s.items())
        return [dict(score=float(total[b]), scores={k: float(v[b]) for k, v in s.items()}, ntok=len(ids[b])) for b in range(len(ids))]


class _Streamed(torch.nn.Module):
    """FLARE's front-end as hush/stream.py calls it: like Hush's own, a row needs two frames on each side."""
    def __init__(self, model):
        super().__init__(); self.model = model

    def frontend(self, x):               # (1, 1, T, 88, 88) -> (1, T, 768)
        return self.model.frontend(x[:, 0])


class FlareVoter:
    active = True       # False while a personal model is loaded that was trained without FLARE
    learned = {}        # what personal training changed (hush/flare_train.py)
    together = True     # read beside Hush, on half of the cores each, instead of after it

    def __init__(self, path, weight=WEIGHT, beam=20, keep=KEEP, quantize=False):
        from hush.flare_search import FlareNet
        self.path, self.model, self.weight, self.beam, self.keep = path, Flare.load(path), weight, beam, keep
        self.judge, self.stream, self.threads = None, _Streamed(self.model), None
        for p in self.model.parameters(): p.requires_grad_(False)
        if quantize:
            from hush.recognizer import _quantize
            _quantize(self.model.decoder)
        self.net = FlareNet(self.model.decoder)

    def original(self):
        """function: name -> that tensor as shipped, read from the file."""
        disk = torch.load(self.path, map_location='cpu', weights_only=True, mmap=True)['model']
        return lambda k: disk[k].float()

    def check_room(self):
        """Raises MemoryError if there is too little free memory for personal training."""
        give_back(); free = free_memory()
        if free is not None and free < TRAINING:
            raise MemoryError(f'training it needs {TRAINING:.0f} GB of free memory, there is {free:.1f} GB')

    def learn(self, pairs, first=None, seed=0):
        """Personal training (hush.adapt). Leaves the trained voter in place and returns its part of the personal model."""
        from hush.flare_train import learn
        self.check_room(); self.personal({})
        small = learn(self.model, pairs, self.original(), first, seed, log=lambda s: print(s, flush=True))
        small = {k: v.half() for k, v in small.items()}      # 16 bits: a small file
        self.learned = {k: v for k, v in self.model.state_dict().items() if not k.startswith('decoder.')}      # all of it moved: put the
        self.personal(small); give_back()                     # compressed form in, so that what is checked is what is saved
        return small

    def personal(self, learned):
        """Load what personal training learned, or {} to go back to the original. Raises ValueError if it does not fit."""
        from hush.flare_train import apply, check
        check(self.model, learned)
        original = self.original()
        apply(self.model, {(k[:-2] if k[-2:] == '.a' else k): original(k[:-2] if k[-2:] == '.a' else k) for k in self.learned if k[-2:] != '.b'})
        apply(self.model, learned, original)
        self.learned = learned

    @torch.no_grad()
    def listen(self, crops, features=None):
        """FLARE's encoder output (1, T, D) and its own best sentences [(text, pieces, score)] for these crops."""
        m, rows = self.model, features(self.stream) if features is not None else None   # made while the person was still speaking
        f = m.encode(m.normalize(crops), None) if rows is None else m.encode_features(rows.unsqueeze(0), None)
        return self.hear(f)

    @torch.no_grad()
    def hear(self, f):
        """The second half of listen(): from the encoder output on."""
        from hush.flare_search import search
        return f, [(self.model.text(i), len(i), s) for _, i, s in search(self.net, f[0], self.beam, self.keep)]

    def beside(self, crops, features, job):
        """(listen(crops, features), job()), side by side where there are cores for it."""
        return self._both(lambda: self.listen(crops, features), job)

    def _both(self, one, other):
        cores = torch.get_num_threads()
        if cores < 4 or not self.together:
            r = other(); return one(), r
        if self.threads is None or self.threads.threads != cores // 2:
            from hush.beam import Threads
            self.threads = Threads(1, cores // 2)
        torch.set_num_threads(cores // 2)
        try:
            return self.threads.run([one, other])
        finally:
            torch.set_num_threads(cores)

    @torch.no_grad()
    def __call__(self, rec, enc, hyps, heard, nbest=10):
        """hyps: Hush's own list, from its encoder output enc. heard: what listen() returned for the same crops.
        Returns the common list in the same format, best first."""
        judge = self.judge = self.judge if self.judge is not None and self.judge.rec is rec else HushScores(rec)
        m, own, (f, list_) = self.model, {h['text']: h for h in hyps[:self.keep] if h['text']}, heard
        new = {}                                                   # Hush's spelling -> FLARE's own, best first
        for t, _, _ in list_:
            if 0 < len(judge.tok(as_hush_writes(t))) <= f.shape[1]: new.setdefault(as_hush_writes(t), t)
        extra = [t for t in new if t not in own]; texts = list(own) + extra
        if not texts:
            return hyps
        forms = [(t, v) for t in texts for v in sorted({t, new.get(t, t), t.replace('TO MORROW', 'TOMORROW')})]
        s, added = self._both(lambda: m.score(f, [v for _, v in forms])[0], lambda: judge(enc, extra) if extra else [])
        own.update({t: dict(text=t, **h) for t, h in zip(extra, added)})
        best = {}
        for (t, _), x in zip(forms, s): best[t] = max(x, best.get(t, float('-inf')))
        out = [dict(h, score=h['score'] + self.weight * best[t], scores=dict(h['scores'], flare=best[t])) for t, h in own.items()]
        return sorted(out, key=lambda h: -h['score'])[:nbest]
