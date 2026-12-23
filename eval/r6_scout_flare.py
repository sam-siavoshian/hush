"""FLARE (Zhang et al., NeurIPS 2026, arXiv 2610.19559) as a plain PyTorch lip reader, without fairseq.

Two 96x96 grey streams at 25 fps, centre 88x88: the aligned mouth crop Hush already makes, and the whole face.
Either may be missing (None): its features are then zero, as the authors do. Re-written from the authors' MIT code
(github.com/jxzhanggg/FLARE); weights: huggingface.co/Anony94/FLARE-checkpoints (MIT), .../finetuned/checkpoint_last.pt.

    model = Flare.load('exp_22_2_large.pt', 'dict.wrd.txt', 'spm_unigram1000.model')
    enc = model.encode(lip, face); model.nbest(enc, beam=10); model.score(enc, 'some words')
"""
import math, pickle, types
import torch, torch.nn as nn, torch.nn.functional as F

BOS, PAD, EOS, UNK = 0, 1, 2, 3


class _Stub:                                             # stands in for every non-tensor class in the checkpoint
    def __init__(self, *a, **k): self.args = a
    def __setstate__(self, s): self.state = s
    def __call__(self, *a, **k): return _Stub()
    def __setitem__(self, k, v): self.__dict__.setdefault('items', {})[k] = v
    def append(self, v): self.__dict__.setdefault('items', {})[len(self.__dict__.get('items', {}))] = v
    def extend(self, vs): [self.append(v) for v in vs]
    def add(self, v): self.append(v)


class _SafeUnpickler(pickle.Unpickler):
    """Only what tensors need is resolved; any other name becomes an inert stub, so no foreign code runs."""
    OK = {('collections', 'OrderedDict'), ('torch._utils', '_rebuild_tensor_v2'), ('torch._utils', '_rebuild_parameter')}

    def find_class(self, module, name):
        if (module, name) in self.OK or (module == 'torch' and name.endswith('Storage')):
            return super().find_class(module, name)
        return _Stub


def load_weights(path):
    mod = types.ModuleType('safe_pickle'); mod.Unpickler = _SafeUnpickler; mod.load = lambda f, **k: _SafeUnpickler(f).load()
    return torch.load(path, map_location='cpu', pickle_module=mod, weights_only=False)


class RMSNorm(nn.Module):
    def __init__(self, d): super().__init__(); self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x): return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class ChanNorm(nn.Module):                               # layer norm over channels, for (N, C, ...)
    def __init__(self, d): super().__init__(); self.weight = nn.Parameter(torch.ones(d)); self.bias = nn.Parameter(torch.zeros(d))
    def forward(self, x):
        x = x - x.mean(1, keepdim=True)
        x = x / torch.sqrt(x.pow(2).mean(1, keepdim=True) + 1e-6)
        s = (-1,) + (1,) * (x.dim() - 2)
        return self.weight.view(s) * x + self.bias.view(s)


class Block(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.dwconv = nn.Conv2d(d, d, k, padding=k // 2, groups=d); self.norm = nn.LayerNorm(d, eps=1e-6)
        self.pwconv1 = nn.Linear(d, 4 * d); self.pwconv2 = nn.Linear(4 * d, d); self.gamma = nn.Parameter(torch.ones(d))

    def forward(self, x):
        y = self.norm(self.dwconv(x).permute(0, 2, 3, 1))
        return x + (self.gamma * self.pwconv2(F.gelu(self.pwconv1(y)))).permute(0, 3, 1, 2)


class Trunk(nn.Module):
    def __init__(self, dims=(96, 192, 384, 768), kernels=(7, 7, 5, 3)):
        super().__init__()
        self.downsample_layers = nn.ModuleList([nn.Identity()] + [nn.Sequential(ChanNorm(dims[i]), nn.Conv2d(
            dims[i], dims[i + 1], 2, 2, padding=int(i == 1))) for i in range(3)])
        self.stages = nn.ModuleList(nn.Sequential(Block(d, k), Block(d, k)) for d, k in zip(dims, kernels))
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)

    def forward(self, x):
        for down, stage in zip(self.downsample_layers, self.stages): x = stage(down(x))
        return self.norm(x.mean((-2, -1)))


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend3D = nn.Sequential(nn.Conv3d(1, 96, (5, 4, 4), (1, 4, 4), (2, 0, 0), bias=False), ChanNorm(96)); self.trunk = Trunk()

    def forward(self, x):                                # (B, T, H, W) -> (B, T, 768)
        y = self.frontend3D(x[:, None]); B, C, T, H, W = y.shape
        return self.trunk(y.transpose(1, 2).reshape(B * T, C, H, W)).view(B, T, -1)


class Attention(nn.Module):
    def __init__(self, d, heads, kv):
        super().__init__(); self.h, self.kv, self.hd = heads, kv, d // heads
        self.q_proj = nn.Linear(d, d); self.k_proj = nn.Linear(d, kv * self.hd); self.v_proj = nn.Linear(d, kv * self.hd)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k, v = (p(x).view(B, T, self.kv, self.hd).transpose(1, 2) for p in (self.k_proj, self.v_proj))
        rot = lambda a: a * cos + torch.cat((-a[..., self.hd // 2:], a[..., :self.hd // 2]), -1) * sin
        k, v = (a.repeat_interleave(self.h // self.kv, 1) for a in (rot(k), v))
        return self.o_proj(F.scaled_dot_product_attention(rot(q), k, v).transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__(); self.gate_proj, self.up_proj = (nn.Linear(d, 4 * d, bias=False) for _ in range(2)); self.down_proj = nn.Linear(4 * d, d, bias=False)
    def forward(self, x): return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ConvModule(nn.Module):                             # numbered like the authors' nn.Sequential
    def __init__(self, d):
        super().__init__(); dw = nn.Module(); dw.conv = nn.Conv1d(d, d, 15, groups=d)
        self.net = nn.ModuleDict({'0': RMSNorm(d), '1': nn.Linear(d, 2 * d), '4': dw, '6': RMSNorm(d), '8': nn.Linear(d, d)})

    def forward(self, x):
        n = self.net; y = F.glu(n['1'](n['0'](x)), -1).transpose(1, 2)
        return n['8'](F.silu(n['6'](n['4'].conv(F.pad(y, (7, 7))).transpose(1, 2))))


class EncLayer(nn.Module):
    def __init__(self, d, heads, kv):
        super().__init__(); self.self_attn = Attention(d, heads, kv); self.mlp1, self.mlp2, self.conv = MLP(d), MLP(d), ConvModule(d)
        self.input_layernorm1, self.input_layernorm2, self.input_layernorm3, self.post_layernorm = (RMSNorm(d) for _ in range(4))

    def forward(self, x, cos, sin):
        x = x + 0.5 * self.mlp1(self.input_layernorm1(x))
        x = x + self.self_attn(self.input_layernorm2(x), cos, sin)
        x = x + self.conv(x)
        return self.post_layernorm(x + 0.5 * self.mlp2(self.input_layernorm3(x)))


class CrossAttn(nn.Module):
    def __init__(self, d, kd, heads):
        super().__init__(); self.h = heads; self.q_proj, self.out_proj = nn.Linear(d, d), nn.Linear(d, d); self.k_proj, self.v_proj = nn.Linear(kd, d), nn.Linear(kd, d)
    def split(self, x): return x.view(x.shape[0], x.shape[1], self.h, -1).transpose(1, 2)
    def kv(self, m): return self.split(self.k_proj(m)), self.split(self.v_proj(m))
    def forward(self, x, k, v, causal=False):
        y = F.scaled_dot_product_attention(self.split(self.q_proj(x)), k.expand(len(x), -1, -1, -1), v.expand(len(x), -1, -1, -1), is_causal=causal)
        return self.out_proj(y.transpose(1, 2).flatten(2))


class DecLayer(nn.Module):
    def __init__(self, d, kd, heads, ffn):
        super().__init__(); self.self_attn, self.encoder_attn = CrossAttn(d, d, heads), CrossAttn(d, kd, heads)
        self.self_attn_layer_norm, self.encoder_attn_layer_norm, self.final_layer_norm = (nn.LayerNorm(d) for _ in range(3)); self.fc1, self.fc2 = nn.Linear(d, ffn), nn.Linear(ffn, d)

    def forward(self, x, mem, past):                     # past: earlier self-attention keys and values, or None
        y = self.self_attn_layer_norm(x); k, v = self.self_attn.kv(y)
        if past is not None: k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
        x = x + self.self_attn(y, k, v, causal=past is None and x.shape[1] > 1)
        x = x + self.encoder_attn(self.encoder_attn_layer_norm(x), *mem)
        return x + self.fc2(F.relu(self.fc1(self.final_layer_norm(x)))), (k, v)


class Flare(nn.Module):
    def __init__(self, dim, layers, heads, dec_dim, dec_layers, dec_heads, dec_ffn, vocab, kv=2):
        super().__init__(); self.dim, self.hd = dim, dim // heads
        self.frontend = Frontend(); self.proj_face, self.proj_lip = nn.Linear(768, dim), nn.Linear(768, dim)   # one front-end serves both streams
        self.layer_norm, self.post_extract_proj = nn.LayerNorm(3 * dim), nn.Linear(3 * dim, dim)
        self.enc = nn.ModuleList(EncLayer(dim, heads, kv) for _ in range(layers))
        self.embed_tokens = nn.Embedding(vocab, dec_dim); self.dec = nn.ModuleList(DecLayer(dec_dim, dim, dec_heads, dec_ffn) for _ in range(dec_layers)); self.dec_norm = nn.LayerNorm(dec_dim)
        half = dec_dim // 2; f = torch.exp(torch.arange(half).float() * -(math.log(10000) / (half - 1)))
        a = torch.arange(2100).float()[:, None] * f; self.register_buffer('pos', torch.cat((a.sin(), a.cos()), 1), persistent=False)

    @classmethod
    def load(cls, ckpt, dictionary, spm, dec_heads=4):
        import sentencepiece
        sd = load_weights(ckpt); sd = sd['model'] if 'model' in sd else sd; new = {}; w = 'encoder.w2v_model.'
        for k, v in sd.items():
            if k.startswith(w + 'feature_extractor_video_face.resnet.'): k = 'frontend.' + k.split('.resnet.')[1]
            elif k.startswith(w + 'feature_extractor_video_face.proj.'): k = 'proj_face.' + k.split('.proj.')[1]
            elif k.startswith(w + 'feature_extractor_video_lip.proj.'): k = 'proj_lip.' + k.split('.proj.')[1]
            elif k.startswith(w + 'encoder.layers.'): k = 'enc.' + k[len(w + 'encoder.layers.'):]
            elif k.startswith((w + 'layer_norm.', w + 'post_extract_proj.')): k = k[len(w):]
            elif k.startswith('decoder.layers.'): k = 'dec.' + k[len('decoder.layers.'):]
            elif k.startswith('decoder.layer_norm.'): k = 'dec_norm.' + k[len('decoder.layer_norm.'):]
            elif k == 'decoder.embed_tokens.weight': k = 'embed_tokens.weight'
            else: continue                               # pre-training heads, the unused audio input
            new[k] = v.float()
        n = lambda p: 1 + max(int(k.split('.')[1]) for k in new if k.startswith(p))
        dim, vocab, dd = new['proj_lip.weight'].shape[0], *new['embed_tokens.weight'].shape
        m = cls(dim, n('enc.'), {512: 8, 768: 12}[dim], dd, n('dec.'), dec_heads, new['dec.0.fc1.weight'].shape[0], vocab)
        m.load_state_dict(new, strict=True)
        m.pieces = ['<s>', '<pad>', '</s>', '<unk>'] + [l.rsplit(' ', 1)[0] for l in open(dictionary, encoding='utf8')]
        m.ids = {p: i for i, p in enumerate(m.pieces)}; m.sp = sentencepiece.SentencePieceProcessor(model_file=str(spm))
        return m.eval()

    @staticmethod
    def prepare(v, mean=0.421, std=0.165):               # (T, 96, 96) uint8 -> (1, T, 88, 88)
        v = torch.as_tensor(v).float(); a, b = ((s - 88) // 2 for s in v.shape[1:])
        return ((v[:, a:a + 88, b:b + 88] / 255 - mean) / std)[None]

    @torch.inference_mode()
    def encode(self, lip=None, face=None):
        T = min(len(v) for v in (lip, face) if v is not None); zero = torch.zeros(1, T, self.dim)
        f = zero if face is None else self.proj_face(self.frontend(self.prepare(face[:T])))
        l = zero if lip is None else self.proj_lip(self.frontend(self.prepare(lip[:T])))
        x = self.post_extract_proj(self.layer_norm(torch.cat((zero, f, l), -1)))
        a = torch.outer(torch.arange(T).float(), 1 / 1e6 ** (torch.arange(0, self.hd, 2).float() / self.hd)); a = torch.cat((a, a), -1)
        for layer in self.enc: x = layer(x, a.cos(), a.sin())
        return x

    def _dec(self, tok, start, mem, past):
        x = self.embed_tokens(tok) + self.pos[PAD + 1 + start:PAD + 1 + start + tok.shape[1]]; new = []
        for layer, m, p in zip(self.dec, mem, past or [None] * len(self.dec)): x, c = layer(x, m, p); new.append(c)
        return F.log_softmax(self.dec_norm(x) @ self.embed_tokens.weight.T, -1), new

    def _mem(self, enc): return [l.encoder_attn.kv(enc) for l in self.dec]

    def text(self, ids): return ''.join(self.pieces[i] for i in ids).replace('\u2581', ' ').strip()

    @torch.inference_mode()
    def score(self, enc, text):
        """Log-probability of a sentence (lower case), with the end mark."""
        ids = [self.ids.get(p, UNK) for p in self.sp.encode(text.lower(), out_type=str)] + [EOS]
        lp, _ = self._dec(torch.tensor([[EOS] + ids[:-1]]), 0, self._mem(enc), None)
        return lp[0, torch.arange(len(ids)), torch.tensor(ids)].sum().item()

    @torch.inference_mode()
    def nbest(self, enc, beam=10, lenpen=1.0):
        """[(text, log-probability, pieces)], best first by log-probability / length ** lenpen, like fairseq."""
        mem, seqs, sc, past, done = self._mem(enc), torch.full((1, 1), EOS), torch.zeros(1), None, []
        for t in range(enc.shape[1] + 1):
            lp, past = self._dec(seqs[:, -1:], t, mem, past); lp = lp[:, -1]
            lp[:, [BOS, PAD, UNK]] = -math.inf
            if t == 0: lp[:, EOS] = -math.inf
            if t == enc.shape[1]: lp[:, :EOS] = lp[:, EOS + 1:] = -math.inf   # at the length limit only the end mark is left
            top, idx = (sc[:, None] + lp).flatten().topk(2 * beam); keep = []
            for r, (s, i) in enumerate(zip(top.tolist(), idx.tolist())):
                if i % lp.shape[1] != EOS: keep.append(r)
                elif r < beam and s > -math.inf: done.append((s / (t + 1) ** lenpen, s, seqs[i // lp.shape[1], 1:].tolist()))
                if len(keep) == beam: break
            if len(done) >= beam: break
            src, tok = idx[keep] // lp.shape[1], idx[keep] % lp.shape[1]
            seqs, sc = torch.cat((seqs[src], tok[:, None]), 1), top[keep]; past = [(k[src], v[src]) for k, v in past]
        return [(self.text(q), s, len(q) + 1) for _, s, q in sorted(done, reverse=True)[:beam]]
