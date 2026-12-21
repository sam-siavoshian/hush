"""Third-model candidates for Hush (eval/third_*.py): loading, scoring whole sentences, own beam search, statistics.

Two publicly released lip-reading models that are trained differently from Hush's two Auto-AVSR models:

  braven  BRAVEn Large with self-training (Haliassos et al. 2024, github.com/ahaliassos/raven, code MIT; the weights
          file carries no licence of its own). ResNet-18 front end + 24-layer transformer, 9-layer decoder, 494 M
          parameters, 1,049 unigram word pieces. Self-supervised on LRS3+VoxCeleb2+AVSpeech, then fine-tuned with
          pseudo-labels. 20.9% WER on LRS3 test reported. File: Google Drive link in the RAVEn README.
  raven   RAVEn Large with self-training (same repository, architecture and word pieces as braven; the earlier
          pre-training method, LRS3+VoxCeleb2 only). 24.4% WER on LRS3 test reported.
  visper  ViSpeR base VSR (Narayan et al. 2024, github.com/YasserdahouML/visper, huggingface.co/tiiuae/visper,
          CC BY-NC: research evaluation only, never bundled or downloaded by the app). The Auto-AVSR conformer
          (same shape as Hush's models, 288 M parameters with its 21,460 multilingual word pieces), trained from
          scratch on five languages; English part = LRS3 + VoxCeleb2-en, 1,759 h.

Both take what Hush's models take: 25 fps, grey, 96x96 mouth crop -> centre 88x88, (x/255 - 0.421) / 0.165
(raven/conf/data, visper/datamodule/transforms.py), so hush.recognizer.Recognizer.normalize is used unchanged.

Memory: weights are file-backed (torch.load(mmap=True) + load_state_dict(assign=True)) and the module is built on the
'meta' device, so nothing is allocated twice. Checkpoints are loaded with weights_only=True (they cannot run code).
"""
import os, sys, json, itertools, argparse
from types import SimpleNamespace
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
import torch.nn.functional as F

M3 = '/home/user/data/models3'
PATHS = {
    'braven': f'{M3}/braven_large_st/vsr_prelrs3vox2avs_large_ftlrs3vox2avs_selftrain_braven.pth',
    'raven': f'{M3}/raven_large_st/vsr_prelrs3vox2_large_ftlrs3vox2_selftrain.pth',
    'visper': f'{M3}/visper/visper_vsr_base.pth',
    'simon': f'{M3}/simon_lrs3/model_avg_10.pth',
}
VISPER_SRC = f'{M3}/visper_src'          # git clone of github.com/YasserdahouML/visper (only its tokenizer files are read)
SPLITS = {'A': 0, 'B': 300}              # tune on A (clips 0-199), report on B (clips 300-499)
OUT = f'{M3}/scores'
ROI = '/home/user/data/roi/lrs3'         # per-clip crops of the 661 LRS3 test rows of p0.parquet (eval/roi_lrs3_cache.py)


def ids(split):
    """A, B as everywhere in eval/; C = the 261 test clips in neither (200-299 and 500-660): a confirmation set that
    no setting was ever tuned on (eval/third_hush_c.py makes Hush's lists for it)."""
    if split == 'C': return list(range(200, 300)) + list(range(500, 661))
    return list(range(SPLITS[split], SPLITS[split] + 200))


def clips(split, n=None):
    labels = json.load(open(f'{ROI}/labels.json'))
    return [(i, np.load(f'{ROI}/{i}.npy'), labels[i].upper().strip()) for i in ids(split)[:n]]


def hush_lists(split):
    """Hush's cached candidate lists: eval/mbr_nbest.py for A and B, eval/third_hush_c.py for C."""
    return read_jsonl(f'/home/user/data/mbr/nbest_{SPLITS[split]}_200.jsonl' if split in SPLITS else f'{OUT}/nbest_{split}.jsonl')


def hush_encodings(split):
    """{clip id: (encoder output of model 1, of model 2)}"""
    if split in SPLITS:
        e = torch.load(f'/home/user/data/enc2_cache_{SPLITS[split]}_200.pt', mmap=True, weights_only=True)
        return {SPLITS[split] + k: (e['e1'][k], e['e2'][k]) for k in range(len(e['e1']))}
    return torch.load(f'{OUT}/enc_{split}.pt', weights_only=True)


def _teacher_forced(decoder, ys_in, ys_out, enc, subsequent_mask):
    """Sum of log p(ys_out | ys_in, enc) over positions where ys_out >= 0. enc (T, D)."""
    B, L = ys_in.shape
    mask = subsequent_mask(L).unsqueeze(0)
    lp = decoder(ys_in, mask, enc.unsqueeze(0).expand(B, *enc.shape), None)[0].log_softmax(-1)
    keep = ys_out >= 0
    return (lp.gather(2, ys_out.clamp(min=0).unsqueeze(-1)).squeeze(-1) * keep).sum(1)


def _ctc_ll(ctc, enc, ids):
    lp = ctc.log_softmax(enc.unsqueeze(0)).transpose(0, 1)            # (T, 1, V)
    T, B = lp.shape[0], len(ids)
    flat = torch.tensor([x for t in ids for x in t], dtype=torch.long)
    ll = -F.ctc_loss(lp.expand(T, B, lp.shape[-1]), flat, torch.full((B,), T, dtype=torch.long),
                     torch.tensor([len(t) for t in ids]), blank=0, reduction='none', zero_infinity=False)
    return torch.where(torch.isfinite(ll), ll, torch.full_like(ll, -1e4))


def _load(model, path):
    """Strict, file-backed load into a module built on the 'meta' device."""
    sd = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(sd, assign=True)
    for mod in model.modules():                    # cached positional encodings are plain attributes: rebuild on first use
        for k, v in list(vars(mod).items()):
            if isinstance(v, torch.Tensor) and v.device.type == 'meta': setattr(mod, k, None)
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.device.type == 'meta']
    assert not left, f'not in the checkpoint: {left[:5]}'
    for p in model.parameters(): p.requires_grad_(False)
    from hush.fast import speed_up                 # video keys/values of the decoder computed once per sentence (exact)
    return speed_up(model.eval())


class _Base:
    @torch.no_grad()
    def score(self, enc, texts, batch=64):
        """Per text: attention-decoder log-probability (with <eos>), CTC log-likelihood, number of word pieces."""
        att, ctc, ntok = [], [], []
        for s in range(0, len(texts), batch):
            ids = [self.encode_text(t) for t in texts[s:s + batch]]
            pre = self.prefix
            B, L = len(ids), max(len(i) for i in ids) + 1 + len(pre)
            ys_in = torch.full((B, L), self.eos, dtype=torch.long); ys_out = torch.full((B, L), -1, dtype=torch.long)
            for b, t in enumerate(ids):
                seq = pre + t
                ys_in[b, 1:len(seq) + 1] = torch.tensor(seq, dtype=torch.long)
                ys_out[b, len(pre):len(seq)] = torch.tensor(t, dtype=torch.long); ys_out[b, len(seq)] = self.eos
            att += _teacher_forced(self.model.decoder, ys_in, ys_out, enc, self.subsequent_mask).tolist()
            ctc += _ctc_ll(self.model.ctc, enc, [pre + t if t else pre + [self.eos] for t in ids]).tolist()
            ntok += [len(t) for t in ids]
        return att, ctc, ntok

    def ctc_greedy(self, enc):
        ids = self.model.ctc.log_softmax(enc.unsqueeze(0))[0].argmax(-1).tolist()
        return self.decode_ids([k for k, _ in itertools.groupby(ids) if k != 0])


class Braven(_Base):
    name = 'braven'
    CONF = dict(idim=512, adim=1024, aheads=16, eunits=4096, elayers=24, transformer_frontend='conv3d',
                transformer_input_layer='vanilla_linear', dropout_rate=0.1, transformer_attn_dropout_rate=0.1,
                transformer_encoder_attn_layer_type='rel_mha', macaron_style=False, use_cnn_module=False,
                cnn_module_kernel=31, zero_triu=False, a_upsample_ratio=1, relu_type='swish', ddim=1024, dheads=16,
                dunits=4096, dlayers=9, lsm_weight=0.1, transformer_length_normalized_loss=False, rel_pos_type='latest',
                layerscale=True, init_values=0.1, ff_bn_pre=True, post_norm=False, gamma_zero=False, gamma_init=0.1,
                mask_init_type=None, ctc_type='builtin', drop_path=0.1, mtlalpha=0.1)   # raven conf: resnet_transformer_large

    def __init__(self, path=None, name='braven'):
        self.name = name
        from eval.third_ravennet.nets.pytorch_backend.e2e_asr_transformer import E2E
        from eval.third_ravennet.nets.pytorch_backend.transformer.mask import subsequent_mask
        from eval import usr2_tok                      # RAVEn, BRAVEn and USR share the unigram1000 units file
        self.tok, self.subsequent_mask = usr2_tok, subsequent_mask
        self.eos, self.prefix = len(usr2_tok.TOKENS) - 1, []
        with torch.device('meta'):
            self.model = E2E(len(usr2_tok.TOKENS), SimpleNamespace(**self.CONF))
        _load(self.model, path or PATHS[name])

    def encode_text(self, t): return self.tok.encode(t)
    def decode_ids(self, ids): return self.tok.decode(ids)

    @torch.no_grad()
    def encode(self, crops):
        from hush.recognizer import Recognizer
        return self.model.encoder(Recognizer.normalize(crops), None)[0].squeeze(0)

    @torch.no_grad()
    def nbest(self, enc, beam=10, n=10, ctc_weight=0.1):
        """Own beam search as in raven/conf/decode (decoder + 0.1 CTC, no LM) except the beam size."""
        from eval.third_ravennet.nets.batch_beam_search import BatchBeamSearch
        if getattr(self, '_bs', None) is None or self._bs.beam_size != beam:
            self._bs = BatchBeamSearch(beam_size=beam, vocab_size=self.eos + 1, weights=dict(decoder=1 - ctc_weight, ctc=ctc_weight),
                                       scorers=self.model.scorers(), sos=self.eos, eos=self.eos, token_list=self.tok.TOKENS,
                                       pre_beam_score_key='decoder')
        out = []
        for h in self._bs(x=enc, maxlenratio=0.0, minlenratio=0.0):
            t = self.decode_ids(h.yseq.tolist()[1:])
            if t not in out: out.append(t)
            if len(out) >= n: break
        return out


class Visper(_Base):
    name = 'visper'
    LANG_EN = 2      # visper/infer.py LANG_TOKEN['english']; the decoder is fed <sos> <en> and CTC targets start with <en>

    def __init__(self, path=None, case='lower'):   # English transcripts were lower-cased in training (eval/third_sanity.py)
        import sentencepiece
        from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
        from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
        from hush.recognizer import B
        self.subsequent_mask, self.case = subsequent_mask, case
        self.spm = sentencepiece.SentencePieceProcessor(model_file=f'{VISPER_SRC}/spm/unigram/unigram.model')
        units = open(f'{VISPER_SRC}/spm/unigram/unigram_units.txt', encoding='utf8').read().splitlines()
        self.tokens = ['<blank>'] + [u.split()[0] for u in units] + ['<eos>']
        self.idx = {t: i for i, t in enumerate(self.tokens)}
        self.eos, self.prefix = len(self.tokens) - 1, [self.LANG_EN]
        args = json.load(open(f'{B}/models/LRS3_V_WER19.1/model.json')); args = args if isinstance(args, dict) else args[2]
        with torch.device('meta'):                     # ViSpeR base has the shape of Hush's models; only the vocabulary differs
            self.model = E2E(len(self.tokens), argparse.Namespace(**args))
        _load(self.model, path or PATHS['visper'])

    def encode_text(self, t):
        t = t.lower() if self.case == 'lower' else t.upper()
        return [self.idx.get(p, self.idx['<unk>']) for p in self.spm.EncodeAsPieces(t)]

    def decode_ids(self, ids):
        return ''.join(self.tokens[i] for i in ids if 6 < i < self.eos or i == 1).replace('\u2581', ' ').replace('<unk>', '').strip().upper()

    @torch.no_grad()
    def encode(self, crops):
        from hush.recognizer import Recognizer
        return self.model.encoder(Recognizer.normalize(crops).unsqueeze(0), None)[0].squeeze(0)

    @torch.no_grad()
    def nbest(self, enc, beam=10, n=10, ctc_weight=0.1):
        """Own beam search as in visper/lightning_vsr.py (decoder + 0.1 CTC, no LM), started from <sos> <en>."""
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.scorers.ctc import CTCPrefixScorer
        if getattr(self, '_bs', None) is None or self._bs.beam_size != beam:
            bs = BatchBeamSearch(beam_size=beam, vocab_size=self.eos + 1, weights=dict(decoder=1 - ctc_weight, ctc=ctc_weight),
                                 scorers=dict(decoder=self.model.decoder, ctc=CTCPrefixScorer(self.model.ctc, self.eos)),
                                 sos=self.eos, eos=self.eos, token_list=self.tokens, pre_beam_score_key='decoder')
            plain = bs.init_hyp

            def init_hyp(x):
                h = plain(x)
                return type(h)(yseq=torch.tensor([[self.eos, self.LANG_EN]], device=x.device), score=h.score, length=torch.tensor([2]),
                               scores=h.scores, states=h.states)
            bs.init_hyp = init_hyp
            self._bs = bs
        out = []
        for h in self._bs(enc):
            t = self.decode_ids(h.yseq.tolist()[2:])
            if t not in out: out.append(t)
            if len(out) >= n: break
        return out


class AutoAvsr(_Base):
    """Any checkpoint with the architecture and 5,000 word pieces of Hush's own models (could vote inside the beam).
    'simon' = huggingface.co/simonlesaumon/lrs3-lipreader-visual-only (CC BY-NC 4.0, community model trained on the
    LRS3 trainval split with the Auto-AVSR code; no test WER published)."""
    def __init__(self, path=None, name='simon'):
        import sentencepiece
        from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
        from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
        from hush.recognizer import B, ROOT
        from hush.ensemble import map_keys
        self.name, self.subsequent_mask = name, subsequent_mask
        self.spm = sentencepiece.SentencePieceProcessor(model_file=os.path.join(ROOT, 'models', 'spm', 'unigram5000.model'))
        units = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
        self.tokens = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
        self.idx = {t: i for i, t in enumerate(self.tokens)}
        self.eos, self.prefix = len(self.tokens) - 1, []
        args = json.load(open(f'{B}/models/LRS3_V_WER19.1/model.json')); args = args if isinstance(args, dict) else args[2]
        self.model = E2E(len(self.tokens), argparse.Namespace(**args))
        sd = torch.load(path or PATHS[name], map_location='cpu', weights_only=True, mmap=True)
        self.model.load_state_dict(map_keys(sd), assign=True)
        self.model.eval()

    def encode_text(self, t):
        return [self.idx.get(p, self.idx['<unk>']) for p in self.spm.encode(t.upper(), out_type=str)]

    def decode_ids(self, ids):
        return ''.join(self.tokens[i] for i in ids if 0 < i < self.eos).replace('\u2581', ' ').strip()

    @torch.no_grad()
    def encode(self, crops):
        from hush.recognizer import Recognizer
        return self.model.encoder(Recognizer.normalize(crops).unsqueeze(0), None)[0].squeeze(0)

    @torch.no_grad()
    def nbest(self, enc, beam=10, n=10, ctc_weight=0.1):
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.scorers.ctc import CTCPrefixScorer
        if getattr(self, '_bs', None) is None or self._bs.beam_size != beam:
            self._bs = BatchBeamSearch(beam_size=beam, vocab_size=self.eos + 1, weights=dict(decoder=1 - ctc_weight, ctc=ctc_weight),
                                       scorers=dict(decoder=self.model.decoder, ctc=CTCPrefixScorer(self.model.ctc, self.eos)),
                                       sos=self.eos, eos=self.eos, token_list=self.tokens, pre_beam_score_key='decoder')
        out = []
        for h in self._bs(enc):
            t = self.decode_ids(h.yseq.tolist()[1:])
            if t not in out: out.append(t)
            if len(out) >= n: break
        return out


def load(name, **kw):
    return dict(braven=Braven, raven=Braven, visper=Visper, simon=AutoAvsr)[name](name=name, **kw) if name != 'visper' else Visper(**kw)


def read_jsonl(p):
    out = {}
    if os.path.exists(p):
        for l in open(p):
            try: r = json.loads(l)
            except ValueError: continue          # torn last line after a crash
            out[r['i']] = r
    return out


# ---------- statistics ----------
def word_errors(ref, hyp):
    from hush.trainer import word_errors as we
    return we(ref, hyp)


def wer(refs, hyps):
    return sum(word_errors(r, h) for r, h in zip(refs, hyps)) / max(1, sum(len(r.split()) for r in refs))


def paired(refs, base, new, n_boot=10000, seed=0):
    """WER of new minus WER of base in points, 95% paired bootstrap interval over sentences, sentences better / worse."""
    eb = np.array([word_errors(r, h) for r, h in zip(refs, base)], dtype=float)
    en = np.array([word_errors(r, h) for r, h in zip(refs, new)], dtype=float)
    nw = np.array([len(r.split()) for r in refs], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(refs), size=(n_boot, len(refs)))
    d = (en[idx].sum(1) - eb[idx].sum(1)) / nw[idx].sum(1) * 100
    return dict(wer=en.sum() / nw.sum() * 100, delta=(en.sum() - eb.sum()) / nw.sum() * 100, lo=float(np.percentile(d, 2.5)),
                hi=float(np.percentile(d, 97.5)), better=int((en < eb).sum()), worse=int((en > eb).sum()))
