"""Instant personal memory (a study, not used by the app: see docs/research/r6_memory.md): learn from a corrected or confirmed sentence at once, without training.

Three parts, all fed by one pass of the two models over a clip with its true text:
  * retrieval (kNN-LM / kNN-CTC): store (decoder state before the output layer -> next piece) and, per frame, (encoder
    output -> CTC-aligned piece); while decoding, the nearest stored states vote and their vote is mixed into the
    model's distribution, only as far as they are close;
  * a closed-form addition to the output layers: ridge regression from the stored states to what the model got wrong;
  * a closed-form affine correction of the encoder output (fMLLR style), from the gradient of the sentence's loss.
The output layers of the decoder and of CTC are wrapped, so beam search and training code stay as they are.
"""
import math
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- what the models saw
def align(logp, ys, blank=0):
    """Best CTC path of the pieces ys over the frames of logp (T, V): the piece (or blank) of every frame."""
    T, S = logp.shape[0], 2 * len(ys) + 1
    lab = torch.full((S,), blank, dtype=torch.long); lab[1::2] = torch.tensor(ys)
    e = logp[:, lab].float()
    skip = torch.zeros(S, dtype=torch.bool)
    if S > 3: skip[3::2] = lab[3::2] != lab[1:-2:2]      # piece -> next, different piece without a blank between
    d = torch.full((S,), -math.inf); d[0] = e[0, 0]
    if S > 1: d[1] = e[0, 1]
    back = torch.zeros((T, S), dtype=torch.long); inf = torch.tensor([-math.inf])
    for t in range(1, T):
        c = torch.stack([d, torch.cat([inf, d[:-1]]), torch.where(skip, torch.cat([inf, inf, d[:-2]])[:S], inf)])
        m, back[t] = c.max(0); d = m + e[t]
    s = S - 1 if S == 1 or d[S - 1] >= d[S - 2] else S - 2
    path = [s]
    for t in range(T - 1, 0, -1):
        s = s - int(back[t, s]); path.append(s)
    return lab[torch.tensor(path[::-1])]


def _base(layer):
    return layer.base if isinstance(layer, Output) else layer


@torch.no_grad()
def states(model, enc, ys):
    """One pass with the true text. -> decoder states (L+1, D) and the piece that follows each (the last: <eos>);
    the CTC-aligned piece of every frame of enc (T, D)."""
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    y = torch.tensor([model.sos] + list(ys)); dec = model.decoder
    x, m = dec.embed(y.unsqueeze(0)), subsequent_mask(len(y)).unsqueeze(0)
    for layer in dec.decoders:
        x = layer(x, m, enc.unsqueeze(0), None)[0]
    h = dec.after_norm(x)[0]
    a = align(torch.log_softmax(_base(model.ctc.ctc_lo)(enc), -1), list(ys))
    return h, torch.tensor(list(ys) + [model.eos]), a


# ---------------------------------------------------------------- retrieval
class Store:
    """Keys (n, d) and the piece each one led to. Look-up is a matrix product: thousands of keys take well under 1 ms."""
    def __init__(self, dim, mean=None, proj=None):
        self.mean, self.proj = mean, proj                       # whitening: (h - mean) @ proj, then length 1
        d = proj.shape[1] if proj is not None else dim
        self.keys, self.vals = torch.zeros(0, d), torch.zeros(0, dtype=torch.long)

    def key(self, h):
        if self.mean is not None: h = h - self.mean
        if self.proj is not None: h = h @ self.proj
        return F.normalize(h.float(), dim=-1)

    def add(self, h, v):
        self.keys = torch.cat([self.keys, self.key(h)]); self.vals = torch.cat([self.vals, v])

    def look_up(self, h, k):
        """-> cosine similarity and piece of the k nearest keys, (n, k) each, nearest first."""
        sim = self.key(h) @ self.keys.T
        s, i = sim.topk(min(k, len(self.vals)), dim=-1)
        return s, self.vals[i]


class Output(torch.nn.Module):
    """Stands in for an output layer. Returns logits whose softmax is the mix of model and memory."""
    def __init__(self, base):
        super().__init__()
        self.base, self.store, self.add = base, None, None      # add: (weight (V, D), scale) of the closed-form part
        self.k, self.temp, self.lam, self.gate, self.width = 8, 0.05, 0.3, 0.6, 0.05
        self.on = True
        self.train(base.training)   # a new module starts in training mode, where the memory is off

    def forward(self, h):
        z = self.base(h)
        if not self.on or self.training: return z
        if self.add is not None: z = z + self.add(h)
        if self.store is None or not len(self.store.vals): return z
        logp = torch.log_softmax(z, -1); shape = logp.shape
        logp = logp.reshape(-1, shape[-1])
        s, v = self.store.look_up(h.reshape(-1, h.shape[-1]), self.k)
        return mix(logp, s, v, self.temp, self.lam, self.gate, self.width).reshape(shape)


def mix(logp, sim, vals, temp, lam, gate, width):
    """(1 - g) * model + g * neighbours' vote; g = lam * sigmoid((similarity of the nearest - gate) / width)."""
    g = lam * torch.sigmoid((sim[:, :1] - gate) / width)
    p = logp.exp() * (1 - g)
    p.scatter_add_(1, vals, (g * torch.softmax(sim / temp, -1)).to(p.dtype))
    return p.clamp_min(1e-30).log()


def wrap(model):
    """Put Output in place of the decoder's and CTC's output layers (once). -> (decoder output, CTC output)"""
    for owner, name in ((model.decoder, 'output_layer'), (model.ctc, 'ctc_lo')):
        if not isinstance(getattr(owner, name), Output):
            setattr(owner, name, Output(getattr(owner, name)))
    return model.decoder.output_layer, model.ctc.ctc_lo


# ---------------------------------------------------------------- closed form
class Ridge:
    """Ridge regression from features of h to a target, exact after every update (recursive least squares), so a new
    sentence costs milliseconds and the old ones need not be kept. Features: whitened h plus a constant."""
    def __init__(self, mean, proj, out, lam=30.0, scale=1.0):
        self.mean, self.proj, self.scale = mean, proj, scale
        d = proj.shape[1] + 1
        self.P = torch.eye(d, dtype=torch.float64) / lam; self.W = torch.zeros(d, out)

    def feat(self, h):
        x = (h - self.mean) @ self.proj
        return torch.cat([x, torch.ones_like(x[..., :1])], -1)

    def update(self, h, target):
        x = self.feat(h).double(); PX = self.P @ x.T
        K = PX @ torch.linalg.inv(torch.eye(len(x), dtype=torch.float64) + x @ PX)
        self.W += (K @ (target.double() - x @ self.W.double())).float(); self.P -= K @ PX.T

    def __call__(self, h):
        return self.scale * (self.feat(h) @ self.W)


def output_residual(logp, y):
    """What the model got wrong at each state: 1 for the true piece minus the model's probabilities."""
    r = -logp.exp(); r[torch.arange(len(y)), y] += 1
    return r


def encoder_gradient(model, enc, ys, ctc_weight=0.1):
    """How the encoder output of a clip should have differed for its true text to be more probable (minus the gradient
    of the training loss), one vector per frame. One forward and backward pass of the decoder, not of the encoder."""
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    with torch.enable_grad():
        e = enc.detach().clone().requires_grad_(True)
        y = torch.tensor([model.sos] + list(ys)); dec = model.decoder
        x, m = dec.embed(y.unsqueeze(0)), subsequent_mask(len(y)).unsqueeze(0)
        for layer in dec.decoders:
            x = layer(x, m, e.unsqueeze(0), None)[0]
        out = torch.tensor(list(ys) + [model.eos])
        att = F.cross_entropy(_base(dec.output_layer)(dec.after_norm(x)[0]), out, reduction='sum')
        lp = torch.log_softmax(_base(model.ctc.ctc_lo)(e), -1)
        ctc = F.ctc_loss(lp.unsqueeze(1), out[:-1].unsqueeze(0), torch.tensor([len(e)]), torch.tensor([len(ys)]), reduction='sum', zero_infinity=True)
        loss = (1 - ctc_weight) * att + ctc_weight * ctc
        loss.backward()
    return -e.grad, float(loss.detach())
