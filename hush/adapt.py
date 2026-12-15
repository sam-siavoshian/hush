"""Per-user adaptation: fine-tune the visual front-end (and optionally lower encoder blocks) on the user's own
silent mouthing, recorded with known text in calibration mode or picked as a correction in the app.

Usage: python -m hush.adapt [--data ~/.hush/calib] [--out ~/.hush/adapter.pt]
Data: <id>.npy (T,96,96 uint8 mouth crops at 25 fps) + <id>.txt (the text that was mouthed).

Recipe (each part was measured, see README):
  * augmentation that mimics how the same person varies: speaking rate, head pose/scale, lighting, mirror;
  * a held-out check picks how long to train, then it retrains on everything for that long;
  * an L2 pull toward the original weights, so it specializes without forgetting.
"""
import os, re, glob, argparse, random, time, copy
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import sentencepiece as spm
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.mask import target_mask
from hush.recognizer import Recognizer, ROOT

SPM = os.path.join(ROOT, 'models', 'spm', 'unigram5000.model')
MIN_FRAMES = 10


def normalize_text(text):
    """Match the training transcripts: upper case, words and apostrophes only (typed corrections have punctuation)."""
    t = text.upper().replace('\u2019', "'")
    t = re.sub(r"[^A-Z0-9' ]+", ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


class Tokenizer:
    def __init__(self, token_list):
        self.sp = spm.SentencePieceProcessor(model_file=SPM)
        self.idx = {t: i for i, t in enumerate(token_list)}

    def __call__(self, text):
        pieces = self.sp.encode(normalize_text(text), out_type=str)
        return [self.idx.get(p, self.idx['<unk>']) for p in pieces]


# ---------------------------------------------------------------- augmentation
def augment(crops, rng, strong=True):
    """crops: (T,96,96) uint8 -> float32 (T,96,96). Same random transform for every frame of a clip."""
    x = crops.astype(np.float32)
    if strong:
        # speaking-rate change: resample the time axis by 0.85-1.15x
        r = rng.uniform(0.85, 1.15)
        n = max(MIN_FRAMES, int(round(len(x) / r)))
        idx = np.clip(np.round(np.linspace(0, len(x) - 1, n)).astype(int), 0, len(x) - 1)
        x = x[idx]
        # head pose / distance: small rotation, scale and shift
        ang, sc = rng.uniform(-6, 6), rng.uniform(0.93, 1.07)
        M = cv2.getRotationMatrix2D((48, 48), ang, sc)
        M[:, 2] += rng.uniform(-3, 3, 2)
        x = np.stack([cv2.warpAffine(f, M, (96, 96), borderMode=cv2.BORDER_REPLICATE) for f in x])
        # lighting: gain, offset, gamma
        g = rng.uniform(0.8, 1.25)
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** g
    x = x * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
    return np.ascontiguousarray(np.clip(x, 0, 255))


def to_input(x, rng=None):
    """(T,96,96) -> (1,T,88,88) normalized; random 88 crop when rng is given, centre crop otherwise."""
    t = torch.as_tensor(np.ascontiguousarray(x)).float() / 255.0
    dy, dx = (rng.integers(0, 9, 2) if rng is not None else (4, 4))
    t = t[:, dy:dy + 88, dx:dx + 88]
    return ((t - 0.421) / 0.165).unsqueeze(0)


def time_mask(feats, rng, n_masks=2, max_frac=0.08):
    T = feats.shape[1]; feats = feats.clone()
    for _ in range(n_masks):
        n = int(rng.integers(0, max(1, int(T * max_frac)) + 1))
        if n:
            s = int(rng.integers(0, T - n + 1)); feats[:, s:s + n] = 0
    return feats


# ---------------------------------------------------------------- model parts
def trainable_names(model, mode):
    names = []
    for n, _ in model.named_parameters():
        take = n.startswith('encoder.frontend.')
        if mode in ('frontend+norms', 'frontend+low'):
            take |= n.startswith('encoder.embed.') or (n.startswith('encoder.') and 'norm' in n)
        if mode == 'frontend+low':
            take |= any(n.startswith(f'encoder.encoders.{i}.') for i in range(3))
        if mode == 'all':
            take = True
        if take:
            names.append(n)
    return names


def loss_fn(model, x, ys, ctc_weight=0.1):
    dev = next(model.parameters()).device
    enc, _ = model.encoder(x.unsqueeze(0).to(dev), None)
    y = torch.tensor(ys, dtype=torch.long, device=dev)
    logp = F.log_softmax(model.ctc.ctc_lo(enc), dim=-1).transpose(0, 1)
    if dev.type == 'mps':  # CTC loss is not implemented on MPS
        logp, yc = logp.float().cpu(), y.cpu()
    else:
        yc = y
    l_ctc = F.ctc_loss(logp, yc.unsqueeze(0), torch.tensor([enc.shape[1]]), torch.tensor([len(ys)]), blank=0, zero_infinity=True)
    ys_in, ys_out = add_sos_eos(y.unsqueeze(0), model.sos, model.eos, model.ignore_id)
    pred, _ = model.decoder(ys_in, target_mask(ys_in, model.ignore_id), enc, None)
    l_att = model.criterion(pred, ys_out)
    return ctc_weight * l_ctc.to(l_att.device) + (1 - ctc_weight) * l_att


def _freeze_bn(model):
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            m.eval()


@torch.no_grad()
def eval_loss(model, data):
    model.eval()
    return float(np.mean([float(loss_fn(model, to_input(c), ys)) for c, ys in data])) if data else float('nan')


def train(model, data, epochs, lr, names, l2sp, strong, rng, log, val=None):
    """Returns per-epoch validation losses (if val is given)."""
    params = dict(model.named_parameters())
    for n, p in params.items():
        p.requires_grad = n in names
    train_p = [params[n] for n in names]
    anchor = [p.detach().clone() for p in train_p]
    opt = torch.optim.AdamW(train_p, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(2, epochs * len(data)), pct_start=0.15)
    hist, t0 = [], time.time()
    for ep in range(epochs):
        model.train(); _freeze_bn(model)
        order = list(range(len(data))); rng.shuffle(order); tot = 0.0
        for i in order:
            crops, ys = data[i]
            x = time_mask(to_input(augment(crops, rng, strong), rng), rng)
            loss = loss_fn(model, x, ys)
            if l2sp > 0:
                loss = loss + l2sp * sum(((p - a) ** 2).sum() for p, a in zip(train_p, anchor))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(train_p, 5.0); opt.step(); sched.step()
            tot += float(loss.detach())
        v = eval_loss(model, val) if val else float('nan')
        hist.append(v)
        log(f'  epoch {ep + 1}/{epochs}  train loss {tot / len(data):.3f}' + (f'  held-out loss {v:.3f}' if val else '') + f'  ({time.time() - t0:.0f}s)')
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return hist


def load_pairs(data_dir):
    pairs = []
    for f in sorted(glob.glob(os.path.join(data_dir, '*.npy'))):
        t = f[:-4] + '.txt'
        if not os.path.exists(t):
            continue
        text = open(t).read().strip()
        try:
            c = np.load(f)
        except Exception:
            continue
        if text and c.ndim == 3 and c.shape[1:] == (96, 96) and len(c) >= MIN_FRAMES:
            pairs.append((c, text))
    return pairs


def adapt(rec, pairs, epochs=5, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong=False, seed=0, max_epochs=10, log=print):
    """Fine-tune rec.model in place. epochs=None: pick the count on a held-out split, then retrain on all data.
    The defaults won a comparison on 3 speakers (eval/adapt_sweep.py): a higher learning rate, strong augmentation,
    an L2-SP anchor and held-out epoch picking were each worse on the speaker or on other faces.
    Returns the state dict of the trained parameters."""
    rng = np.random.default_rng(seed); random.seed(seed); torch.manual_seed(seed)
    tok = Tokenizer(rec.token_list)
    model = rec.model
    data = [(c, tok(t)) for c, t in pairs]
    data = [(c, ys) for c, ys in data if 0 < len(ys) < len(c)]  # CTC needs more frames than tokens
    names = trainable_names(model, mode)
    if not data:
        raise ValueError('no usable calibration clips')
    if epochs is None:
        if len(data) >= 12:
            base = copy.deepcopy({n: p.detach().clone() for n, p in model.named_parameters() if n in names})
            idx = list(range(len(data))); rng.shuffle(idx)
            n_val = max(3, len(data) // 6)
            val = [data[i] for i in idx[:n_val]]; tr = [data[i] for i in idx[n_val:]]
            log(f'choosing training length on {len(tr)} clips, checking on {n_val} held-out clips')
            hist = train(model, tr, max_epochs, lr, names, l2sp, strong, rng, log, val=val)
            epochs = int(np.nanargmin(hist)) + 1
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in base:
                        p.copy_(base[n])
            log(f'best held-out result after {epochs} epochs; retraining on all {len(data)} clips')
        else:
            epochs = 5
    train(model, data, epochs, lr, names, l2sp, strong, rng, log)
    return {n: p.detach().clone() for n, p in model.named_parameters() if n in set(names)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.expanduser('~/.hush/calib'))
    ap.add_argument('--out', default=os.path.expanduser('~/.hush/adapter.pt'))
    ap.add_argument('--epochs', type=int, default=5, help='training passes over your clips; 0 = choose on held-out clips')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--l2sp', type=float, default=0.0, help='pull weights back toward the original model')
    ap.add_argument('--strong-aug', action='store_true', help='heavier augmentation (rotation, scale, speed); measured worse')
    ap.add_argument('--mode', default='frontend+norms', choices=['frontend', 'frontend+norms', 'frontend+low', 'all'])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    pairs = load_pairs(a.data)
    print(f'{len(pairs)} usable calibration clips in {a.data}')
    if len(pairs) < 10:
        raise SystemExit('Need at least 10 clips. Run: python -m hush.app --calibrate')
    rec = Recognizer(device='cpu')
    if a.device != 'cpu':
        rec.model.to(a.device)
    print('training on', a.device)
    try:
        sd = adapt(rec, pairs, a.epochs or None, a.lr, a.mode, a.l2sp, a.strong_aug)
    except RuntimeError as e:
        if a.device == 'cpu':
            raise
        print(f'{a.device} training failed ({e}); retrying on CPU')
        rec = Recognizer(device='cpu'); sd = adapt(rec, pairs, a.epochs or None, a.lr, a.mode, a.l2sp, a.strong_aug)
    sd = {k: v.cpu() for k, v in sd.items()}
    tmp = a.out + '.tmp'
    torch.save(sd, tmp); os.replace(tmp, a.out)  # never leave a half-written adapter behind
    print('saved', a.out, f'({sum(v.numel() for v in sd.values()) / 1e6:.1f}M params)')
