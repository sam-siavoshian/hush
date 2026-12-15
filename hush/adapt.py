"""Per-user adaptation: fine-tune the visual front-end (and optionally lower encoder blocks) on a few minutes
of the user's own silent mouthing, recorded with known prompt text in calibration mode.

Usage: python -m hush.adapt --data ~/.hush/calib --out ~/.hush/adapter.pt [--epochs 5]
Data: <id>.npy (T,96,96 uint8 mouth crops at 25 fps) + <id>.txt (the prompt text)."""
import os, glob, json, argparse, random, time
import numpy as np
import torch
import torch.nn.functional as F
import sentencepiece as spm
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.mask import target_mask
from hush.recognizer import Recognizer, ROOT

SPM = os.path.join(ROOT, 'models', 'spm', 'unigram5000.model')


class Tokenizer:
    def __init__(self, token_list):
        self.sp = spm.SentencePieceProcessor(model_file=SPM)
        self.idx = {t: i for i, t in enumerate(token_list)}

    def __call__(self, text):
        pieces = self.sp.encode(text.upper().strip(), out_type=str)
        return [self.idx.get(p, self.idx['<unk>']) for p in pieces]


def augment(crops, rng):
    """Light augmentation used in Auto-AVSR training: random 88 crop, horizontal flip, time masking."""
    T = len(crops)
    x = crops.astype(np.float32)
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
    # small random brightness/contrast jitter (webcam lighting varies)
    x = np.clip(x * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12), 0, 255)
    return np.ascontiguousarray(x)


def random_crop_norm(x, rng, train=True):
    t = torch.as_tensor(x).float() / 255.0
    if train:
        dy, dx = rng.integers(0, 9, 2)
    else:
        dy = dx = 4
    t = t[:, dy:dy + 88, dx:dx + 88]
    t = (t - 0.421) / 0.165
    return t.unsqueeze(0)  # (1,T,88,88)


def time_mask(feats, rng, max_frac=0.1):
    T = feats.shape[1]
    n = int(rng.integers(0, max(1, int(T * max_frac)) + 1))
    if n:
        s = int(rng.integers(0, T - n + 1)); feats = feats.clone(); feats[:, s:s + n] = 0
    return feats


def trainable_params(model, mode):
    for p in model.parameters():
        p.requires_grad = False
    names = []
    for n, p in model.named_parameters():
        take = n.startswith('encoder.frontend.')
        if mode in ('frontend+low', 'frontend+norms'):
            take |= n.startswith('encoder.embed.')
        if mode == 'frontend+low':
            take |= any(n.startswith(f'encoder.encoders.{i}.') for i in range(4))
        if mode == 'frontend+norms':
            take |= 'norm' in n and n.startswith('encoder.')
        if mode == 'all':
            take = True
        if take:
            p.requires_grad = True; names.append(n)
    return names


def loss_fn(model, x, ys, ctc_weight=0.1):
    dev = next(model.parameters()).device
    enc, _ = model.encoder(x.unsqueeze(0).to(dev), None)      # (1, T, D)
    y = torch.tensor(ys, dtype=torch.long, device=dev)
    # CTC
    logp = F.log_softmax(model.ctc.ctc_lo(enc), dim=-1).transpose(0, 1)  # (T,1,V)
    l_ctc = F.ctc_loss(logp.float().cpu() if dev.type == 'mps' else logp, y.unsqueeze(0).cpu() if dev.type == 'mps' else y.unsqueeze(0),
                       torch.tensor([enc.shape[1]]), torch.tensor([len(ys)]), blank=0, zero_infinity=True)
    # attention decoder (teacher forcing, label smoothing)
    ys_in, ys_out = add_sos_eos(y.unsqueeze(0), model.sos, model.eos, model.ignore_id)
    tmask = target_mask(ys_in, model.ignore_id)
    pred, _ = model.decoder(ys_in, tmask, enc, None)
    l_att = model.criterion(pred, ys_out)
    return ctc_weight * l_ctc + (1 - ctc_weight) * l_att, l_ctc.item(), l_att.item()


def load_pairs(data_dir):
    pairs = []
    for f in sorted(glob.glob(os.path.join(data_dir, '*.npy'))):
        t = f[:-4] + '.txt'
        if os.path.exists(t):
            pairs.append((np.load(f), open(t).read().strip()))
    return pairs


def adapt(rec, pairs, epochs=8, lr=1e-4, mode='frontend+norms', seed=0, log=print):
    rng = np.random.default_rng(seed); random.seed(seed); torch.manual_seed(seed)
    tok = Tokenizer(rec.token_list)
    model = rec.model
    names = trainable_params(model, mode)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    steps = epochs * len(pairs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 2), pct_start=0.15)
    data = [(c, tok(t)) for c, t in pairs]
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        # keep BatchNorm statistics frozen: with batch size 1 they would drift
        for m in model.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                m.eval()
        random.shuffle(data); tot = 0
        for crops, ys in data:
            x = time_mask(random_crop_norm(augment(crops, rng), rng), rng)
            loss, lc, la = loss_fn(model, x, ys)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); sched.step()
            tot += float(loss)
        log(f'epoch {ep + 1}/{epochs} loss {tot / len(data):.3f} ({time.time() - t0:.0f}s)')
    model.eval()
    keep = set(names)
    return {n: p.detach().clone() for n, p in model.named_parameters() if n in keep}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.expanduser('~/.hush/calib'))
    ap.add_argument('--out', default=os.path.expanduser('~/.hush/adapter.pt'))
    ap.add_argument('--epochs', type=int, default=5); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--mode', default='frontend+norms', choices=['frontend', 'frontend+norms', 'frontend+low', 'all'])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    a = ap.parse_args()
    pairs = load_pairs(a.data)
    print(f'{len(pairs)} calibration clips')
    rec = Recognizer(device='cpu')
    if a.device != 'cpu':
        rec.model.to(a.device)
    print('training on', a.device)
    sd = adapt(rec, pairs, a.epochs, a.lr, a.mode)
    sd = {k: v.cpu() for k, v in sd.items()}
    torch.save(sd, a.out); print('saved', a.out, f'({sum(v.numel() for v in sd.values()) / 1e6:.1f}M params)')
