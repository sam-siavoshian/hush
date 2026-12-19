"""USR 2.0 (Haliassos et al. 2026, github.com/ahaliassos/usr2, MIT) video-only model for N-best rescoring.
The model code is vendored, unchanged except for import paths, in eval/usr2net/. Only the video path is used:
Conv3d ResNet front end -> transformer encoder -> CTC (ctc_v) and attention decoder (out_layer_v)."""
import os, sys, time
from types import SimpleNamespace
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.usr2net.nets.pytorch_backend.e2e_asr_transformer import E2E
from eval.usr2net.nets.pytorch_backend.transformer.mask import subsequent_mask
from eval import usr2_tok

CONFIGS = {  # conf/model/backbone/resnet_transformer_*.yaml
    'base': dict(adim=512, aheads=8, eunits=2048, elayers=12, dlayers=6),
    'baseplus': dict(adim=768, aheads=12, eunits=3072, elayers=12, dlayers=6),
    'large': dict(adim=1024, aheads=16, eunits=4096, elayers=24, dlayers=9),
    'huge': dict(adim=1280, aheads=16, eunits=5120, elayers=32, dlayers=9),
}
ODIM = 1049


def build(size):
    c = dict(CONFIGS[size]); c.update(odim=ODIM, idim=512, ddim=c['adim'], dheads=c['aheads'], dunits=c['eunits'], gamma_init=0.1)
    return E2E(ODIM, SimpleNamespace(**c))


def clean_state_dict(sd):
    """Same prefix handling as usr2/demo.py:load_model, plus unwrapping {'state_dict': ...} / {'model': ...}."""
    for k in ('state_dict', 'model', 'model_state_dict'):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    if any(k.startswith('_orig_mod.') for k in sd):
        sd = {k.replace('_orig_mod.', '', 1): v for k, v in sd.items()}
    if any(k.startswith('model.backbone.') for k in sd):
        sd = {k.replace('model.backbone.', '', 1): v for k, v in sd.items() if k.startswith('model.backbone.')}
    return sd


def strip_checkpoint(src, dst, size, fp16=True):
    """Keep only the model weights (optionally fp16) so the original download can be deleted."""
    sd = clean_state_dict(torch.load(src, map_location='cpu', weights_only=False, mmap=True))
    model = build(size)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    keep = set(model.state_dict())
    out = {k: (v.half() if fp16 and v.is_floating_point() else v).clone() for k, v in sd.items() if k in keep}
    torch.save(out, dst)
    return missing, unexpected


class USR:
    def __init__(self, path, size, threads=4, drop_audio=True):
        self.model = build(size)
        if path is None:  # random weights: for timing only
            missing, unexpected = [], []
        else:
            sd = clean_state_dict(torch.load(path, map_location='cpu', weights_only=True, mmap=True))
            sd = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            del sd
        # audio-only / av parts are not needed for video; anything else missing is an error
        bad = [k for k in missing if not any(s in k for s in ('frontend_a', 'linear_a', 'linear_av', 'ctc_a', 'ctc_av', 'out_layer_a', 'out_layer_av'))]
        assert not bad, f'missing weights: {bad[:10]}'
        if unexpected:
            print('USR: ignoring', len(unexpected), 'unexpected keys, e.g.', unexpected[:3])
        if drop_audio:
            m = self.model
            m.encoder.frontend_a = m.encoder.linear_a = m.encoder.linear_av = None
            m.ctc_a = m.ctc_av = None
            m.decoder.out_layer_a = m.decoder.out_layer_av = None
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.eos = ODIM - 1

    @torch.no_grad()
    def encode(self, x):
        """x: (1, T, 88, 88) normalised like hush.recognizer.Recognizer.normalize -> (T, D)."""
        return self.model.encoder(xs_v=x)[0]

    @torch.no_grad()
    def score(self, enc, texts):
        """Teacher-forced attention log-prob (incl. <eos>) and CTC log-likelihood of each text given enc (T, D)."""
        ids = [usr2_tok.encode(t) for t in texts]
        B = len(ids); L = max(len(i) for i in ids) + 1
        ys_in = torch.full((B, L), self.eos, dtype=torch.long); ys_out = torch.full((B, L), -1, dtype=torch.long)
        for b, t in enumerate(ids):
            ys_in[b, 1:len(t) + 1] = torch.tensor(t, dtype=torch.long)
            ys_out[b, :len(t)] = torch.tensor(t, dtype=torch.long); ys_out[b, len(t)] = self.eos
        pad = ys_out >= 0
        tgt_mask = pad.unsqueeze(-2) & subsequent_mask(L).unsqueeze(0)
        mem = enc.unsqueeze(0).expand(B, *enc.shape)
        h, _ = self.model.decoder(ys_in, tgt_mask, mem, None)
        lp = torch.log_softmax(self.model.decoder.out_layer_v(h), -1)
        att = (lp.gather(2, ys_out.clamp(min=0).unsqueeze(-1)).squeeze(-1) * pad).sum(1)
        clp = self.model.ctc_v.log_softmax(enc.unsqueeze(0))  # (1, T, V)
        T = clp.shape[1]
        flat = torch.tensor([x for t in ids for x in t], dtype=torch.long)
        tl = torch.tensor([len(t) for t in ids]); il = torch.full((B,), T, dtype=torch.long)
        ctc = -F.ctc_loss(clp.transpose(0, 1).expand(T, B, clp.shape[-1]), flat, il, tl, blank=0, reduction='none', zero_infinity=False)
        ctc = torch.where(torch.isfinite(ctc), ctc, torch.full_like(ctc, -1e4))
        return att.tolist(), ctc.tolist(), [len(t) for t in ids]

    @torch.no_grad()
    def nbest(self, enc, beam=20, n=10, ctc_weight=0.1):
        """USR's own n-best with the repo's batch beam search (video modality, decoder + 0.1 CTC, no LM, as in
        usr2/conf/decode/default.yaml except beam). Unique texts, best first."""
        from eval.usr2net.nets.batch_beam_search import BatchBeamSearch
        sc = self.model.scorers()
        bs = BatchBeamSearch(beam_size=beam, vocab_size=ODIM, weights=dict(decoder=1 - ctc_weight, ctc=ctc_weight),
                             scorers=sc, sos=self.eos, eos=self.eos, token_list=usr2_tok.TOKENS, pre_beam_score_key='decoder')
        hyps = bs(x=enc, modality='v', maxlenratio=1.0, minlenratio=0.0)
        out = []
        for h in hyps:
            t = usr2_tok.decode(h.yseq.tolist()[1:])
            if t not in out: out.append(t)
            if len(out) >= n: break
        return out
