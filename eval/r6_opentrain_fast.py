"""Faster training step for the lip models on a CPU with 16-bit matrix units (AMX): bf16 autocast, channels-last
images and same-length batches. The loss is hush.adapt.loss_fn's (0.9 attention + 0.1 CTC), averaged over clips.

python eval/r6_opentrain_fast.py      # times it and checks it against the plain 32-bit step
"""
import os, sys, time, types
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.attention import MultiHeadedAttention
from espnet.nets.pytorch_backend.transformer.convolution import Swish
from espnet.nets.pytorch_backend.transformer.mask import target_mask


def _forward_attention(self, value, scores, mask, rtn_attn=False):
    """MultiHeadedAttention.forward_attention with the softmax in 32 bits (numpy has no bf16, which the original needs)."""
    scores = scores.float()
    if mask is not None:
        mask = mask.unsqueeze(1).eq(0)
        attn = torch.softmax(scores.masked_fill(mask, torch.finfo(torch.float32).min), -1).masked_fill(mask, 0.0)
    else:
        attn = torch.softmax(scores, -1)
    self.attn = attn.detach()
    x = torch.matmul(self.dropout(attn), value)
    x = self.linear_out(x.transpose(1, 2).contiguous().view(value.size(0), -1, self.h * self.d_k))
    return (x, attn) if rtn_attn else x


class PooledDropout(torch.nn.Module):
    """Dropout that reads its random numbers from a large pool at a random place: torch's CPU dropout draws them on one thread."""
    pool = None

    def __init__(self, p):
        super().__init__(); self.p = p
        if PooledDropout.pool is None: PooledDropout.pool = torch.rand(1 << 25)

    def forward(self, x):
        n = x.numel()
        if not self.training or self.p == 0: return x
        if n >= len(self.pool): return F.dropout(x, self.p)
        o = int(torch.randint(0, len(self.pool) - n, (1,)))
        return x * (self.pool[o:o + n].view(x.shape) > self.p).to(x.dtype).div_(1 - self.p)


def _frontend(self, xs):
    """Conv3dResNet.forward with the 5-frame 3D convolution written as a 2D one over 5 stacked frames, and 2D pooling."""
    B, C, T, H, W = xs.size(); conv, bn = self.frontend3D[0], self.frontend3D[1]
    p = F.pad(xs[:, 0], (0, 0, 0, 0, 2, 2))
    y = torch.stack([p[:, i:i + T] for i in range(5)], 2).reshape(B * T, 5, H, W).contiguous(memory_format=torch.channels_last)
    y = F.conv2d(y, conv.weight[:, 0], stride=2, padding=3)
    y = F.silu(F.batch_norm(y, bn.running_mean, bn.running_var, bn.weight, bn.bias, False, 0, bn.eps))     # statistics stay frozen
    return self.trunk(F.max_pool2d(y, 3, 2, 1)).view(B, T, -1)


def prepare(model):
    """Patch a model in place for faster bf16 training (9.1 -> 5.7 ms a frame on 4 cores for frontend+norms). Parameter
    names and results (up to rounding) stay the same."""
    for m in list(model.modules()):
        if isinstance(m, MultiHeadedAttention):
            m.forward_attention = types.MethodType(_forward_attention, m)
        if isinstance(m, Swish):
            m.forward = F.silu
        for k, c in list(m.named_children()):
            if isinstance(c, torch.nn.Dropout): setattr(m, k, PooledDropout(c.p).train(c.training))
    model.encoder.frontend.forward = types.MethodType(_frontend, model.encoder.frontend)
    model.encoder.frontend.trunk.to(memory_format=torch.channels_last)
    return model


def encode(model, x):
    """x: (B, 1, T, 88, 88), all clips of the same length."""
    return model.encoder(x, None)[0]


def losses(model, x, ys, ctc_weight=0.1, enc=None):
    """Per-batch mean loss as in hush.adapt.loss_fn, for clips of one length. ys: list of token lists."""
    with torch.autocast('cpu', dtype=torch.bfloat16):
        if enc is None:
            enc = encode(model, x)
        ylen = torch.tensor([len(y) for y in ys])
        pad = torch.full((len(ys), int(ylen.max())), model.ignore_id, dtype=torch.long)
        for i, y in enumerate(ys):
            pad[i, :len(y)] = torch.tensor(y)
        ys_in, ys_out = add_sos_eos(pad, model.sos, model.eos, model.ignore_id)
        pred, _ = model.decoder(ys_in, target_mask(ys_in, model.ignore_id), enc, None)
        ctc_out = model.ctc.ctc_lo(enc)
    logp = F.log_softmax(ctc_out.float(), -1).transpose(0, 1)
    l_ctc = F.ctc_loss(logp, pad.clamp(min=0), torch.full((len(ys),), enc.shape[1]), ylen, blank=0, zero_infinity=True,
                       reduction='none')
    l_ctc = (l_ctc / ylen).mean()      # per clip and per token, as loss_fn's default reduction gives for one clip
    l_att = model.criterion(pred.float(), ys_out)
    return ctc_weight * l_ctc + (1 - ctc_weight) * l_att, pred, enc


def clip_losses(model, x, ys, teachers=(), share=0.5, agree=0.7, ctc_weight=0.1):
    """The same loss, one value per clip (their mean equals `losses`), optionally with softer targets: where the untrained
    models, given the true words so far, name at least `agree` of the word pieces themselves (so they differ from the
    transcript only slightly), `share` of each target is their mean probability instead of the transcript's word piece."""
    n = max(len(y) for y in ys); pad = torch.full((len(ys), n), model.ignore_id, dtype=torch.long)
    for i, y in enumerate(ys): pad[i, :len(y)] = torch.tensor(y)
    ys_in, ys_out = add_sos_eos(pad, model.sos, model.eos, model.ignore_id); on = ys_out != model.ignore_id; mask = target_mask(ys_in, model.ignore_id)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        enc = encode(model, x); pred = model.decoder(ys_in, mask, enc, None)[0]; ctc_out = model.ctc.ctc_lo(enc)
    s, V = model.criterion.smoothing, pred.shape[-1]
    q = torch.full_like(pred, s / (V - 1), dtype=torch.float32).scatter_(2, ys_out.clamp(min=0).unsqueeze(2), 1 - s)
    if teachers:
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            soft = sum(m.decoder(ys_in, mask, encode(m, x), None)[0].float().softmax(-1) for m in teachers) / len(teachers)
        good = ((soft.argmax(-1) == ys_out) & on).sum(1) / on.sum(1) >= agree
        q = torch.where(good[:, None, None], (1 - share) * q + share * soft, q)
    att = ((q * (q.clamp(min=1e-12).log() - F.log_softmax(pred.float(), -1))).sum(-1) * on).sum(1)
    if model.criterion.normalize_length: att = att / on.sum() * len(ys)
    ylen = torch.tensor([len(y) for y in ys])
    ctc = F.ctc_loss(F.log_softmax(ctc_out.float(), -1).transpose(0, 1), pad.clamp(min=0), torch.full((len(ys),), enc.shape[1]), ylen, blank=0, zero_infinity=True, reduction='none') / ylen
    return ctc_weight * ctc + (1 - ctc_weight) * att


def text_scores(model, enc, ys):
    """How badly each of several texts fits one clip: attention cross-entropy per word piece. enc: (1, T, 768). One decoder pass."""
    n = max(len(y) for y in ys); pad = torch.full((len(ys), n), model.ignore_id, dtype=torch.long)
    for i, y in enumerate(ys): pad[i, :len(y)] = torch.tensor(y)
    ys_in, ys_out = add_sos_eos(pad, model.sos, model.eos, model.ignore_id)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        pred, _ = model.decoder(ys_in, target_mask(ys_in, model.ignore_id), enc.expand(len(ys), -1, -1), None)
    ce = F.cross_entropy(pred.float().transpose(1, 2), ys_out, ignore_index=model.ignore_id, reduction='none')
    return (ce.sum(1) / (ys_out != model.ignore_id).sum(1)).tolist()


if __name__ == '__main__':
    from hush.recognizer import Recognizer
    from hush.adapt import trainable_names, loss_fn, _freeze_bn
    torch.set_num_threads(4)
    m = Recognizer(device='cpu', beam=5, fast=False).model
    ys = [list(map(int, np.random.default_rng(i).integers(5, 4900, 20))) for i in range(8)]
    torch.manual_seed(0); x = torch.randn(8, 1, 100, 88, 88) * .3
    m.eval(); a = float(loss_fn(m, x[0], ys[0])); prepare(m); b = float(losses(m, x[:1], ys[:1])[0])
    print(f'loss of one clip: plain {a:.4f}, fast {b:.4f}')
    for mode in ('frontend+norms', 'norms'):
        names = [n for n in trainable_names(m, 'frontend+norms') if mode != 'norms' or 'frontend' not in n]
        for n, p in m.named_parameters(): p.requires_grad = n in names
        m.train(); _freeze_bn(m)
        for B in (1, 4, 8):
            for i in range(3):
                if i == 1: t = time.time()
                losses(m, x[:B], ys[:B])[0].backward(); m.zero_grad()
            print(f'{mode}: batch {B}: {(time.time() - t) / 2 / B:.2f} s per 4 s clip', flush=True)
