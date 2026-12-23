"""Speed-ups for decoding that do not change results.

Source attention cache: in beam search, every decoder layer attends to the video features. ESPnet recomputes the
key/value projections of all video frames for every hypothesis at every step, although they never change during a
sentence. That was ~75% of decoding time (profiled: 28 of 37 s for 12 sentences with two models). Here they are
computed once per sentence per layer and shared by all hypotheses.
"""
import math
import types
import torch


MEMORIES = 6  # videos whose projections are kept per layer: several takes of one sentence are decoded together (retake.py)


def _cached_src_attention(self, query, key, value, mask, rtn_attn=False):
    if torch.is_grad_enabled() or self.training or mask is not None or rtn_attn or key is not value:
        return self._plain_forward(query, key, value, mask, rtn_attn)
    root = key._base if key._base is not None else key  # beam search passes x.expand(n_batch, T, D)
    if key.size(0) > 1 and key.stride(0) != 0:          # a real batch of different inputs: no sharing
        return self._plain_forward(query, key, value, mask, rtn_attn)
    # which video this is: the tensor and the part of it. The entry holds root, so its id stays taken.
    name = (id(root), key.storage_offset(), tuple(key.shape[1:]))
    entry = self._mem.pop(name, None)
    if entry is None:
        mem = key[:1]
        entry = (root, self.linear_k(mem).view(1, -1, self.h, self.d_k).transpose(1, 2),
                 self.linear_v(mem).view(1, -1, self.h, self.d_k).transpose(1, 2))
        while len(self._mem) >= MEMORIES:
            self._mem.pop(next(iter(self._mem)))  # the one used longest ago
    self._mem[name] = entry
    _, k, v = entry
    n = query.size(0)
    q = self.linear_q(query).view(n, -1, self.h, self.d_k).transpose(1, 2)
    attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k), dim=-1)
    x = torch.matmul(attn, v).transpose(1, 2).contiguous().view(n, -1, self.h * self.d_k)
    return self.linear_out(x)


def speed_up(model):
    """Patch the decoder's source attention of an ESPnet E2E model in place. Parameter names stay the same."""
    for layer in getattr(model.decoder, 'decoders', []):
        att = layer.src_attn
        if getattr(att, '_plain_forward', None) is None:
            att._plain_forward = att.forward
            att._mem = {}
            att.forward = types.MethodType(_cached_src_attention, att)
    return model


def release(model):
    """Drop cached video features (call when a sentence is done, to free memory)."""
    for layer in getattr(model.decoder, 'decoders', []):
        att = layer.src_attn
        if getattr(att, '_plain_forward', None) is not None:
            att._mem = {}
