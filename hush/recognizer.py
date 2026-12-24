"""Auto-AVSR VSR model wrapper that returns an n-best list with per-scorer scores."""
import os, json, argparse, time
from functools import partial
import numpy as np
import torch
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from pipelines.model import get_beam_search_decoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, 'benchmarks', 'LRS3')

LET_FLARE_LEARN = 'To change that: close other programs (6 GB of free memory) and train again with python -m hush.train --fit --flare'


class Recognizer:
    timing = {}  # seconds per stage of the last sentence
    fast_search = True  # hush/beam.py; False: espnet's beam search
    no_loops = False    # drop sentences that go round in circles (hush/beam.py loop_ends; fast search only)
    flare = None        # optional voter with word pieces of its own (hush/flare_vote.py)
    flare_path = ''     # where to load it from when a personal model brings a part for it
    three = False       # --three-models: the second model stays beside FLARE (hush/three.py)
    second_path = ''    # the second model, if FLARE took its place: loaded when a personal model has a part for it and none for FLARE
    depth = None  # candidates need only be right down to so many points below the best (hush/beam.py); None: all
    small_conformers = False  # with 8-bit decoders: the conformer layers of the encoders in 8 bits too
    encoders_together = True  # both encoders at once, on half of the cores each
    _fast = _enc_threads = None
    fusion = None  # a hush.fusion.Fusion: a second search with the text before the cursor (hush/beam.py only)
    weights_version = 0
    auto_lm = False
    base, _base, _published = '', {}, {}   # starting weights (hush/webcam_base.py); class defaults, as for plm
    plm = None  # optional personal language model (hush/plm.py); a class default, so objects built without __init__ work
    def __init__(self, model_path=f'{B}/models/LRS3_V_WER19.1/model.pth', model_conf=f'{B}/models/LRS3_V_WER19.1/model.json',
                 lm_path=f'{B}/language_models/lm_en_subword/model.pth', lm_conf=f'{B}/language_models/lm_en_subword/model.json',
                 beam=40, ctc_weight=0.1, lm_weight=None, penalty=0.0, device='cpu', adapter_path=None,
                 vocabulary=None, vocab_weight=1.0, second_model=None, second_weight=0.5, fast=True, quantize=False, flare=None,
                 base_adapter=None):
        args = json.load(open(model_conf)); args = args if isinstance(args, dict) else args[2]
        self.train_args = argparse.Namespace(**args)
        self.accel = None  # optional faster encoder engines (hush/accel.py); see enable_accel
        self.weights_version = 0  # changes whenever encoder weights change (adapters): hush/stream.py checks it
        units = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
        self.token_list = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
        self.device = device
        self.model = E2E(len(self.token_list), self.train_args)
        self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        # optional second model voting in the beam search (hush/ensemble.py): fewer errors on hard sentences
        self.model2, self.second_weight = None, second_weight
        if second_model and os.path.exists(second_model):
            try:
                from hush.ensemble import load_second_model
                self.model2 = load_second_model(second_model, len(self.token_list), self.train_args)
            except Exception as e:
                print(f'Second model not used ({e}); continuing with one model')
                self.model2 = None
        self.voting = self.model2 is not None  # off while a personal model trained for the first model only is loaded
        # optional other starting weights for some layers (hush/webcam_base.py). They go in before the originals are remembered, so
        # training on a person starts from them and unload_adapter comes back to them. _published: what they replaced.
        self.base, self._base, self._published = '', {}, {}
        if base_adapter: self._load_base(base_adapter)
        # original weights of every parameter an adapter replaced, to swap adapters cleanly
        self._orig, self._orig2, self._small = {}, {}, {}
        self.adapter_loaded = False
        self.beam_search = None
        if adapter_path and os.path.exists(adapter_path):
            self.load_adapter(adapter_path)
        # On Apple Silicon the conformer encoder is fast on the GPU, but beam search (many tiny ops) is faster on CPU.
        self.enc_device = device
        self.device = 'cpu' if device == 'mps' else device
        for m in self.models():
            m.to(self.device).eval()
            if device == 'mps':
                m.encoder.to('mps')
        if flare is not None: self.flare = flare      # a voter beside the beam search (hush/flare_vote.py)
        self.auto_lm = lm_weight is None   # then set_vocabulary chooses it
        self.cfg = dict(beam=beam, ctc_weight=ctc_weight, lm_weight=lm_weight, penalty=penalty)
        self.quantize = quantize and self.device == 'cpu'
        if fast:  # same results, ~2x faster decoding (hush/fast.py)
            from hush.fast import speed_up
            for m in self.models():
                speed_up(m)
        if self.quantize:
            for m in self.models():
                _quantize(m.decoder)
        self.lm_files = (lm_path, lm_conf)
        self.set_vocabulary(vocabulary or [], vocab_weight)

    def enable_accel(self, verbose=False, warm=False, explore=True):
        """Let hush/accel.py run the encoders with the fastest engine that reproduces PyTorch here (ONNX Runtime,
        Core ML, or the Mac GPU on fixed lengths). With explore, measured per model on first use; without it, only
        an engine that `python -m hush.accel_bench` / `hush.accel check` recorded. Plain PyTorch otherwise."""
        try:
            from hush.accel import Accel
            self.accel = Accel(verbose, explore)
            for m in self.models():
                self.accel.backend(m.encoder)
                if warm:
                    self.accel.warm(m.encoder)
        except Exception as e:
            if verbose: print('Faster encoder engines not used:', e)
            self.accel = None
        return self.accel is not None and any(self.accel.chosen.get(id(m.encoder)) is not None for m in self.models())

    def _weights_changed(self):
        self.weights_version += 1
        if self.accel is not None:
            self.accel.weights_changed([m.encoder for m in self.models()])

    def set_vocabulary(self, words, weight=1.0):
        """(Re)build the beam search, favoring the given words/phrases (see hush/bias.py). Empty list: no bias."""
        c = self.cfg
        if self.auto_lm:
            # How much the search's language model counts. Where the lips are hard to see, a strong one writes fluent words that
            # were not said (docs/research/r6_lm_weight.md). 0.15 was tested with two voters (two models, or one and FLARE);
            # one alone did worse with it.
            c['lm_weight'] = self._auto_lm()
        self._words, self._weight = words, weight
        if self.voting:
            from hush.ensemble import build_beam_search
            self.vocab = None; extra = {}
            if words:
                from hush.bias import VocabularyBias
                self.vocab = VocabularyBias(words, self.token_list, weight)
                if len(self.vocab): extra['vocab'] = (self.vocab, 1.0)
            self.beam_search, self._set_second = build_beam_search(self, self.model2, self.second_weight, extra)
            self.beam_search.to(self.device).eval()
            self._quantize_lm()
            return
        bs = get_beam_search_decoder(self.model, self.token_list, *self.lm_files, c['penalty'], c['ctc_weight'], c['lm_weight'], c['beam'])
        self.vocab = None
        if words:
            from espnet.nets.batch_beam_search import BatchBeamSearch
            from hush.bias import VocabularyBias
            self.vocab = VocabularyBias(words, self.token_list, weight)
            if len(self.vocab):
                bs = BatchBeamSearch(beam_size=bs.beam_size, vocab_size=bs.n_vocab, weights=dict(bs.weights, vocab=1.0),
                                     scorers=dict(bs.scorers, vocab=self.vocab), sos=bs.sos, eos=bs.eos,
                                     token_list=bs.token_list, pre_beam_score_key='decoder')
        self.beam_search = bs
        self.beam_search.to(self.device).eval()
        self._quantize_lm()

    def _quantize_lm(self):
        if self.quantize and 'lm' in self.beam_search.scorers:
            _quantize(self.beam_search.scorers['lm'])
        if self.plm is not None:
            self.set_personal_lm(self.plm)

    def set_personal_lm(self, plm):
        """Mix a hush.plm.PersonalLM into the beam search's language model (None: take it out). Opt-in."""
        from hush.plm import attach
        self.plm = plm
        attach(self.beam_search, plm)

    def models(self):
        return [self.model] + ([self.model2] if self.model2 is not None else [])

    def _load_base(self, path):
        """Copy a file of hush/webcam_base.py over the published weights. An unusable file changes nothing."""
        from hush.webcam_base import name, read
        try:
            sd = read(path)
            for key, m in (('main', self.model), ('second', self.model2)):
                if m is not None: _check(m, sd[key])
            self.base, self._base = name(path), sd
        except Exception as e:
            print(f'Hush starts from the published models ({path}: {e})'); return False
        for key, m in (('main', self.model), ('second', self.model2)):
            if m is not None: self._start(key, m)
        return True

    def _start(self, key, model):
        self._published[key] = {}
        _swap_in(model, self._base[key], self._published[key])

    def load_adapter(self, path):
        """Load (or replace) a personal adapter saved by hush.adapt. Returns False and keeps the current weights if
        the file is unusable. An adapter holds the first model's trained weights ('main') and, when training covered
        both models, the second's ('second'); an older file is the first model's weights alone. With a second model
        loaded but no weights for it, the two models stop voting: on 3 speakers a personal first model voting with
        an untrained second one was worse (15.1% of words wrong) than the personal model alone (14.3%)."""
        try:
            sd = torch.load(path, map_location='cpu')
            main, second, flare = (sd['main'], sd.get('second'), sd.get('flare')) if isinstance(sd.get('main'), dict) else (sd, None, None)
            _check(self.model, main)
            if second is not None and (not flare or self.three and self._room_for_three()): self._bring_second()
            if second is not None and self.model2 is not None:
                _check(self.model2, second)
            if sd.get('base', '') != self.base:     # made from another start: layers it does not have go back to the published ones
                main = {**self._published.get('main', {}), **main}
                if second is not None: second = {**self._published.get('second', {}), **second}
        except Exception as e:
            print(f'Ignoring personal adapter {path}: {e}. Re-run: python -m hush.train --fit')
            return False
        _swap_in(self.model, main, self._orig)
        if self.model2 is not None:
            _swap_in(self.model2, second or {}, self._orig2)
            self._set_voting(second is not None)
            if second is None and flare and self.three:
                print('The second model does not vote: this personal model was made for the main model and FLARE.')
            if second is None and not flare:
                print('Your personal model was trained for one model, so Hush uses that one alone. '
                      'Train again (python -m hush.train --fit) to use both.')
        self._personal_flare(flare)
        self._weights_changed()
        self.adapter_loaded = True
        if self.three:
            from hush.three import who
            print('Reading with', who(self))
        return True

    def _room_for_three(self):
        from hush.three import room_for_second
        return self.model2 is not None or not self.second_path or room_for_second()

    def _personal_flare(self, learned):
        """FLARE's part of a personal model. Without one (or with an empty one: it was not trained) FLARE does not vote. Beside trained
        Hush models an untrained FLARE did no harm to four people at good cameras, but it did to four at home webcams
        (37.3% of words wrong against 34.7% without it; docs/research/r6_flare.md)."""
        if learned and self.flare is None and self.flare_path:  # trained while the app ran without FLARE
            from hush.flare_vote import open_voter
            self.flare = open_voter(self.flare_path, self.quantize)
        if self.flare is None:
            return self.let_flare_vote(False)
        try:
            self.flare.personal(learned or {}); self.let_flare_vote(bool(learned))
            if not learned: print('FLARE does not vote: it was not trained on you, and beside a trained Hush it can do harm. ' + LET_FLARE_LEARN)
        except Exception as e:
            print(f'FLARE does not vote ({e})'); self.let_flare_vote(False)

    def _bring_second(self):
        """Load the second model after all (second_path), as __init__ does."""
        if self.model2 is not None or not self.second_path: return
        from hush.ensemble import load_second_model
        from hush.fast import speed_up
        m = load_second_model(self.second_path, len(self.token_list), self.train_args)
        if self._base: _check(m, self._base['second']); self._start('second', m)
        m = m.to(self.device).eval()
        speed_up(m)
        if self.quantize: _quantize(m.decoder)
        if self.enc_device == 'mps': m.encoder.to('mps')
        self.model2 = m

    def unload_adapter(self):
        """Back to the original weights (and two-model voting, if a second model is loaded)."""
        _swap_in(self.model, {}, self._orig)
        if self.model2 is not None:
            _swap_in(self.model2, {}, self._orig2)
            self._set_voting(True)
        if self.flare is not None:
            self.flare.personal({}); self.let_flare_vote(True)
        self._weights_changed()
        self.adapter_loaded = False

    def _auto_lm(self):
        return 0.15 if self.voting or (self.flare is not None and self.flare.active) else 0.3

    def let_flare_vote(self, on):
        """FLARE joins or leaves the vote (False also when it is gone). The search is built again if its language model now
        counts differently."""
        if self.flare is not None:
            self.flare.active = on
        if self.auto_lm and self.beam_search is not None and self.cfg['lm_weight'] != self._auto_lm():
            self.set_vocabulary(self._words, self._weight)

    def _set_voting(self, on):
        if on != self.voting:
            self.voting = on
            if self.beam_search is not None:
                self.set_vocabulary(self._words, self._weight)

    @staticmethod
    def normalize(crops):
        """(T,96,96) uint8 -> (1,T,88,88) float, normalized exactly like Auto-AVSR's VideoTransform."""
        x = torch.as_tensor(crops).float() / 255.0
        T, H, W = x.shape
        t, l = (H - 88) // 2, (W - 88) // 2
        x = x[:, t:t + 88, l:l + 88]
        x = (x - 0.421) / 0.165
        return x.unsqueeze(0)

    def tokens_to_text(self, yseq):
        toks = [self.token_list[int(i)] for i in yseq[1:]]
        return ''.join(t for t in toks if t not in ('<eos>', '<blank>')).replace('▁', ' ').strip()

    @torch.no_grad()
    def encode(self, crops, tta=False, features=None):
        """Encoder output, or (output, second model's output) when a second model is loaded.
        features: optional function encoder -> its front-end output for these crops ((T, 512), computed while the
        take was recorded, hush/stream.py) or None; only the conformer layers then run here."""
        if tta:  # test-time augmentation: average encoder features of the clip and its mirror image
            a, b = self.encode(crops, features=features), self.encode(np.ascontiguousarray(np.asarray(crops)[:, :, ::-1]))
            return tuple(0.5 * (x + y) for x, y in zip(a, b)) if isinstance(a, tuple) else 0.5 * (a + b)
        self.timing = {}
        x = self.normalize(crops)
        if not self.voting:
            return self._run_encoder(self.model, x, features)
        both = [partial(self._run_encoder, m, x, features) for m in (self.model, self.model2)]
        cores = torch.get_num_threads()
        plain = all(next(m.encoder.parameters()).device.type == 'cpu' and (self.accel is None or self.accel.backend(m.encoder) is None)
                    for m in self.models())
        if cores < 2 or not plain or not self.encoders_together:
            return tuple(f() for f in both)
        # Side by side on half of the cores each: as fast as one after the other on an idle machine, a third faster in
        # the app, where the camera thread keeps a core busy. Always the same way, not whichever is faster now: the
        # number of threads changes the last digits (5e-7), and 8-bit decoders turn that into other near-ties.
        if self._enc_threads is None or self._enc_threads.threads != cores // 2:
            from hush.beam import Threads
            self._enc_threads = Threads(1, cores // 2)
        torch.set_num_threads(cores // 2)
        try:
            return tuple(self._enc_threads.run(both))
        finally:
            torch.set_num_threads(cores)

    def _run_encoder(self, model, x, features=None):
        t = time.perf_counter()
        try:
            return self._encoder(model, x, features)
        finally:
            self.timing['encoder 1' if model is self.model else 'encoder 2'] = time.perf_counter() - t

    def _conformer(self, model):
        """model.encoder, or with small_conformers a copy whose conformer layers have 8-bit weights. The original stays as
        it is (training, personal models and hush/accel.py use it); the copy is made again when weights change."""
        if not (self.small_conformers and self.quantize):
            return model.encoder
        made = self._small.get(id(model))
        if made is None or made[0] != self.weights_version:
            import copy
            e = copy.copy(model.encoder); e._modules = dict(model.encoder._modules)
            e.encoders = copy.deepcopy(model.encoder.encoders); _quantize(e.encoders, per_channel=True)
            made = self._small[id(model)] = (self.weights_version, e)
        return made[1]

    def _encoder(self, model, x, features=None):
        if self.accel is not None:
            out = self.accel.run(model.encoder, x[0])
            if out is not None:
                return out.to(self.device)
        dev = next(model.encoder.parameters()).device  # the chosen engine may keep an encoder on the Mac GPU
        t = time.perf_counter()
        f = features(model.encoder) if features is not None and dev.type == 'cpu' else None
        self.timing['front end ' + ('1' if model is self.model else '2')] = time.perf_counter() - t
        if f is not None:
            from hush.stream import encoder_tail
            return encoder_tail(self._conformer(model), f.unsqueeze(0)).squeeze(0).to(self.device)
        try:
            enc, _ = (self._conformer(model) if dev.type == 'cpu' else model.encoder)(x.to(dev).unsqueeze(0), None)
        except Exception as e:  # e.g. an op missing on MPS: fall back to CPU for good
            if dev.type == 'cpu':
                raise
            print(f'GPU encode failed ({e}); using CPU')
            self.enc_device = 'cpu'
            for m in self.models():
                m.encoder.to('cpu')
            enc, _ = model.encoder(x.cpu().unsqueeze(0), None)
        return enc.squeeze(0).to(self.device)

    def fast_engine(self):
        """hush/beam.py set up for the current beam search, or None where it does not know every scorer."""
        bs = self.beam_search
        if not (self.fast_search and self.device == 'cpu'):
            return None
        from hush.beam import FastBeamSearch
        if self._fast is None or self._fast[0] is not bs or self._fast[1] != [self.weights_version, self.no_loops, *bs.scorers.values()]:
            self._fast = (bs, [self.weights_version, self.no_loops, *bs.scorers.values()], FastBeamSearch(bs, self.token_list, self.no_loops) if FastBeamSearch.supports(bs) else None)
        return self._fast[2]

    def _search(self, enc, nbest, fusion=None):
        """Beam search with hush/beam.py (same answer, less work) where it knows every scorer, else espnet's."""
        fast = self.fast_engine()
        if fast is None:
            return self.beam_search(enc)
        both = self.flare is not None and self.flare.active      # FLARE may prefer a sentence far down Hush's list: keep it whole
        fast.depth = float('inf') if self.depth is None or both else self.depth
        return fast(enc, nbest, fusion=fusion)

    @torch.no_grad()
    def decode(self, enc, nbest=10):
        if isinstance(enc, tuple):
            if self.voting:
                self._set_second(enc[1])
            enc = enc[0]
        t = time.perf_counter()
        hyps = self._search(enc, nbest)
        self.timing['search'] = time.perf_counter() - t
        if self.fusion is not None:         # a second look with the text before the cursor, if that text helps
            try:
                from hush.fusion import OutOfTime
                from hush.quality import confidence
                first = hyps[0] if hyps else None
                sure = confidence(dict(scores=first.scores, ntok=len(first.yseq) - 2)) if first and 'decoder' in first.scores else None
                if self.fusion.fits(self.tokens_to_text(first.yseq.tolist()) if first else '', sure):
                    hyps = self._search(enc, nbest, self.fusion) or hyps
            except OutOfTime:
                self.timing['context stopped'] = self.fusion.seconds
            except Exception as e:
                print('Search with context failed, keeping the search without it:', e)
            self.timing['context'] = time.perf_counter() - t - self.timing['search']
        seen, out = set(), []
        for h in hyps:
            text = self.tokens_to_text(h.yseq.tolist())
            if text in seen: continue
            seen.add(text)
            out.append(dict(text=text, score=float(h.score), scores={k: float(v) for k, v in h.scores.items()}, ntok=len(h.yseq) - 2,
                            toks=[int(i) for i in h.yseq[1:] if int(i) != len(self.token_list) - 1]))
            if len(out) >= nbest: break
        return out

    def warm_up(self):
        """Pay the one-time costs before the first sentence: threads, caches, and finding out which way of using the
        cores is fast with what this computer is doing now (hush/beam.py: Pace), which can take seconds on a busy one."""
        for _ in range(4):
            self(np.zeros((40, 96, 96), np.uint8), nbest=1)
            pace = getattr(self._fast[2] if self._fast else None, 'pace', None)
            if pace is None or pace.decided():
                break

    def describe(self):
        """The last reading in one line, for a report of a slow one: seconds per stage and how the work was done."""
        out = [f'{k} {v:.1f}s' for k, v in self.timing.items()]
        fast = self._fast[2] if self.fast_search and self._fast else None
        if fast is not None:
            s = fast.stats
            out.append(f'{s["steps"]} steps, {s["split"]} of them split over the cores (longest step {s["longest"]:.2f}s)')
        else:
            out.append('old search')
        engines = {getattr(self.accel.chosen.get(id(m.encoder)), 'name', None) if self.accel is not None else None for m in self.models()}
        out.append('encoders ' + '/'.join(sorted(e or 'PyTorch' for e in engines)) + f' on {next(self.model.encoder.parameters()).device.type}')
        return ', '.join(out + [f'{torch.get_num_threads()} threads, {8 if self.quantize else 32}-bit'])

    def __call__(self, crops, nbest=10, tta=False, features=None):
        def read(n=nbest):
            self.last_enc = self.encode(crops, tta, features)   # kept so the rest can be read again after a word fix (hush/refix.py)
            return self.decode(self.last_enc, n)
        if self.flare is None or not self.flare.active:
            return read()
        self.last_enc, own = None, []
        try:
            heard, _ = self.flare.beside(crops, features, lambda: own.extend(read(max(nbest, self.flare.keep))))
            return self.flare(self, self.last_enc, own, heard, nbest)
        except Exception as e:  # never lose a sentence over the extra voter
            print(f'FLARE stops voting ({type(e).__name__}: {e})'); self.flare = None
            try:
                self.let_flare_vote(False)
            except Exception as e:
                print(f'The search stays as it is ({e})')
            return own[:nbest] or read()

    @torch.no_grad()
    def read_on(self, enc, words, rest=(), nbest=40):
        """The n-best list of a sentence whose first words are settled (hush/refix.py), and the score of the sentence
        as it stands (words + rest). enc: last_enc of that sentence. ([], None) when a settled word cannot be written
        in the model's word pieces."""
        from hush.adapt import normalize_text, Tokenizer
        from hush.refix import PrefixReader
        if getattr(self, '_tok', None) is None:
            self._tok = Tokenizer(self.token_list)
        text, whole = normalize_text(' '.join(words)), normalize_text(' '.join([*words, *rest]))
        toks = [int(t) for t in self._tok(text)]
        if self.tokens_to_text([0] + toks) != text:
            return [], None
        reader = PrefixReader(self)       # borrows everything: nothing to keep in step with vocabulary and adapters
        hyps = reader.read(enc, toks, nbest)
        now = next((h['score'] for h in hyps if h['text'] == whole), None)      # read again: no need to score it apart
        return hyps, reader.score(enc, [int(t) for t in self._tok(whole)]) if now is None else now

def _check(model, sd):
    own = model.state_dict()
    bad = [k for k, v in sd.items() if k not in own or own[k].shape != v.shape]
    if bad or not sd:
        raise ValueError(f'{len(bad)} parameters do not match this model')


@torch.no_grad()
def _swap_in(model, sd, orig):
    """Restore every parameter an earlier adapter replaced (kept in orig), then copy in sd."""
    own = model.state_dict()
    for k, v in orig.items():
        own[k].copy_(v)
    for k, v in sd.items():
        if k not in orig:
            orig[k] = own[k].detach().clone()
        own[k].copy_(v.to(own[k].device))


_Q8_OK = None


def _q8_works():
    """Try 8-bit linear layers on a tiny layer first, so a PyTorch build without them never half-converts a model."""
    global _Q8_OK
    if _Q8_OK is None:
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if torch.backends.quantized.engine == 'none' and 'qnnpack' in torch.backends.quantized.supported_engines:
                    torch.backends.quantized.engine = 'qnnpack'  # Apple Silicon / ARM
                m = torch.ao.quantization.quantize_dynamic(torch.nn.Sequential(torch.nn.Linear(8, 8)), {torch.nn.Linear}, dtype=torch.qint8)
                with torch.no_grad():
                    _Q8_OK = bool(torch.isfinite(m(torch.randn(2, 8))).all())
        except Exception as e:
            print('8-bit mode unavailable here, using full precision:', e)
            _Q8_OK = False
    return _Q8_OK


def _quantize(module, per_channel=False):
    """8-bit weights for the linear layers of a module (CPU). Measured on 200 hard sentences with two models:
    0.94 s instead of 1.6 s per sentence, 22.1% vs 22.3% of words wrong (eval/speed_eval.py)."""
    if _q8_works():
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            q = torch.ao.quantization
            q.quantize_dynamic(module, {torch.nn.Linear: q.per_channel_dynamic_qconfig} if per_channel else {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
