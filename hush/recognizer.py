"""Auto-AVSR VSR model wrapper that returns an n-best list with per-scorer scores."""
import os, json, argparse
import numpy as np
import torch
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from pipelines.model import get_beam_search_decoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, 'benchmarks', 'LRS3')


class Recognizer:
    def __init__(self, model_path=f'{B}/models/LRS3_V_WER19.1/model.pth', model_conf=f'{B}/models/LRS3_V_WER19.1/model.json',
                 lm_path=f'{B}/language_models/lm_en_subword/model.pth', lm_conf=f'{B}/language_models/lm_en_subword/model.json',
                 beam=40, ctc_weight=0.1, lm_weight=0.3, penalty=0.0, device='cpu', adapter_path=None,
                 vocabulary=None, vocab_weight=1.0):
        args = json.load(open(model_conf)); args = args if isinstance(args, dict) else args[2]
        self.train_args = argparse.Namespace(**args)
        units = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
        self.token_list = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
        self.device = device
        self.model = E2E(len(self.token_list), self.train_args)
        self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        self._orig = {}  # original weights of every parameter an adapter replaced, to swap adapters cleanly
        self.adapter_loaded = False
        if adapter_path and os.path.exists(adapter_path):
            self.load_adapter(adapter_path)
        # On Apple Silicon the conformer encoder is fast on the GPU, but beam search (many tiny ops) is faster on CPU.
        self.enc_device = device
        self.device = 'cpu' if device == 'mps' else device
        self.model.to(self.device).eval()
        if device == 'mps':
            self.model.encoder.to('mps')
        self.cfg = dict(beam=beam, ctc_weight=ctc_weight, lm_weight=lm_weight, penalty=penalty)
        self.lm_files = (lm_path, lm_conf)
        self.set_vocabulary(vocabulary or [], vocab_weight)

    def set_vocabulary(self, words, weight=1.0):
        """(Re)build the beam search, favoring the given words/phrases (see hush/bias.py). Empty list: no bias."""
        c = self.cfg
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

    def load_adapter(self, path):
        """Load (or replace) a personal adapter saved by hush.adapt. Returns False and keeps the current weights if
        the file is unusable."""
        try:
            sd = torch.load(path, map_location='cpu')
            own = self.model.state_dict()
            bad = [k for k, v in sd.items() if k not in own or own[k].shape != v.shape]
            if bad or not sd:
                raise ValueError(f'{len(bad)} parameters do not match this model')
        except Exception as e:
            print(f'Ignoring personal adapter {path}: {e}. Re-run: python -m hush.adapt')
            return False
        with torch.no_grad():
            for k, v in self._orig.items():  # back to the original model first
                own[k].copy_(v)
            for k, v in sd.items():
                if k not in self._orig:
                    self._orig[k] = own[k].detach().clone()
                own[k].copy_(v.to(own[k].device))
        self.adapter_loaded = True
        return True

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
    def encode(self, crops, tta=False):
        if tta:  # test-time augmentation: average encoder features of the clip and its mirror image
            return 0.5 * (self.encode(crops) + self.encode(np.ascontiguousarray(np.asarray(crops)[:, :, ::-1])))
        x = self.normalize(crops).to(self.enc_device)
        try:
            enc, _ = self.model.encoder(x.unsqueeze(0), None)
        except Exception as e:  # e.g. an op missing on MPS: fall back to CPU for good
            if self.enc_device == 'cpu':
                raise
            print(f'GPU encode failed ({e}); using CPU')
            self.enc_device = 'cpu'; self.model.encoder.to('cpu')
            enc, _ = self.model.encoder(x.cpu().unsqueeze(0), None)
        return enc.squeeze(0).to(self.device)

    @torch.no_grad()
    def decode(self, enc, nbest=10):
        hyps = self.beam_search(enc)
        seen, out = set(), []
        for h in hyps:
            text = self.tokens_to_text(h.yseq.tolist())
            if text in seen: continue
            seen.add(text)
            out.append(dict(text=text, score=float(h.score), scores={k: float(v) for k, v in h.scores.items()}, ntok=len(h.yseq) - 2))
            if len(out) >= nbest: break
        return out

    def __call__(self, crops, nbest=10, tta=False):
        return self.decode(self.encode(crops, tta), nbest)
