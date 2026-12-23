"""The beam search's own language model (Auto-AVSR lm_en_subword: 16-layer transformer over 5000 word pieces),
outside the beam: sentence log-probabilities, and loading/saving fine-tuned copies.

    from eval.r6_corrector_lm import BeamLM
    lm = BeamLM(); lm.logprob(['HOW ARE YOU', 'WHO ARE YOU'])   # log P(pieces + end) per sentence
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
import sentencepiece as spm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LM_PTH = f'{ROOT}/benchmarks/LRS3/language_models/lm_en_subword/model.pth'
LM_CONF = f'{ROOT}/benchmarks/LRS3/language_models/lm_en_subword/model.json'


def token_list():
    f = f'{ROOT}/pipelines/tokens/unigram5000_units.txt'
    return ['<blank>'] + [w.split()[0] for w in open(f).read().splitlines()] + ['<eos>']


def load_lm(path=LM_PTH):
    from espnet.asr.asr_utils import get_model_conf, torch_load
    from espnet.nets.lm_interface import dynamic_import_lm
    args = get_model_conf(LM_PTH, LM_CONF)
    cls = dynamic_import_lm(getattr(args, 'model_module', 'default'), args.backend)
    lm = cls(len(token_list()), args)
    torch_load(path, lm)
    return lm.eval()


class BeamLM:
    def __init__(self, path=LM_PTH, lm=None):
        self.tl = token_list(); self.idx = {t: i for i, t in enumerate(self.tl)}
        self.eos = len(self.tl) - 1
        self.sp = spm.SentencePieceProcessor(model_file=f'{ROOT}/models/spm/unigram5000.model')
        self.lm = lm if lm is not None else load_lm(path)

    def ids(self, text):
        return [self.idx.get(p, self.idx.get('<unk>', 1)) for p in self.sp.encode(text.upper(), out_type=str)]

    def batch(self, texts):
        seqs = [self.ids(t) for t in texts]
        L = max(map(len, seqs)) + 1
        x = torch.zeros(len(seqs), L, dtype=torch.long); y = torch.zeros(len(seqs), L, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s) + 1] = torch.tensor([self.eos] + s); y[i, :len(s) + 1] = torch.tensor(s + [self.eos])
        return x, y, seqs

    def logprob(self, texts, bs=64):
        """Sum of log P over the sentence's pieces and the end of sentence (natural log)."""
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                x, y, _ = self.batch(texts[i:i + bs])
                emb = self.lm.embed(x)
                h, _ = self.lm.encoder(emb, self.lm._target_mask(x))
                lp = torch.log_softmax(self.lm.decoder(h).float(), -1).gather(2, y[..., None])[..., 0] * (x != 0)
                out += lp.sum(1).tolist()
        return np.array(out)
