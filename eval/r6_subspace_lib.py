"""Shared pieces of the "how do people differ" study (docs/research/r6_subspace.md)."""
import argparse, contextlib, glob, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from hush import adapt as A
from hush.recognizer import B, ROOT
from hush.ensemble import SECOND_MODEL, map_keys

D = os.environ.get('HUSH_DATA', '/home/user/data')
S = f'{D}/subspace'
MAIN = f'{B}/models/LRS3_V_WER19.1/model.pth'
UNITS = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')


def token_list():
    return ['<blank>'] + [w.split()[0] for w in open(UNITS).read().splitlines()] + ['<eos>']


def load_model(which='m1'):
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    args = json.load(open(MAIN[:-4] + '.json')); args = args if isinstance(args, dict) else args[2]
    m = E2E(len(token_list()), argparse.Namespace(**args))
    sd = torch.load(MAIN if which == 'm1' else SECOND_MODEL, map_location='cpu', weights_only=True, mmap=True)
    m.load_state_dict(sd if which == 'm1' else map_keys(sd))
    return m.eval()


class Personal:
    """A model whose trainable part (front end + norms) can be set to base + any difference."""
    def __init__(self, which='m1'):
        self.model = load_model(which); self.tok = A.Tokenizer(token_list())
        self.names = A.trainable_names(self.model, 'frontend+norms')
        p = dict(self.model.named_parameters()); self.params = [p[n] for n in self.names]
        self.base = [x.detach().clone() for x in self.params]
        self.sizes = [x.numel() for x in self.params]

    @torch.no_grad()
    def set(self, delta=None):
        """delta: None (original weights) or one flat vector."""
        parts = [None] * len(self.params) if delta is None else torch.as_tensor(delta).float().split(self.sizes)
        for p, b, d in zip(self.params, self.base, parts):
            p.copy_(b if d is None else b + d.view_as(b))

    @torch.no_grad()
    def delta(self):
        return torch.cat([(p - b).flatten() for p, b in zip(self.params, self.base)])

    def pairs(self, clips):
        out = [(c, self.tok(t)) for c, t in clips]
        return [(c, y) for c, y in out if 0 < len(y) < len(c)]

    def fit(self, clips, seed=0, epochs=5, lr=1e-4, l2sp=0.0, each=None):
        """Today's recipe (hush.adapt.adapt), from the weights set now. Returns the difference from the original.
        each: a list that receives the difference after every pass."""
        rng = np.random.default_rng(seed); random.seed(seed); torch.manual_seed(seed)
        A.train(self.model, self.pairs(clips), epochs, lr, self.names, l2sp, False, rng, lambda *_: None if each is None else each.append(self.delta()))
        return self.delta()


def speakers(dset):
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{S}/{dset}/*.npz') if '.tmp' not in f)


def load(dset, spk):
    """[(crops, text)] and clip names."""
    z = np.load(f'{S}/{dset}/{spk}.npz')
    return [(z[f'v{i}'], str(t)) for i, t in enumerate(z['text'])], [str(n) for n in z['name']]


def save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path + '.tmp'); os.replace(path + '.tmp', path)


@contextlib.contextmanager
def claim(path):
    """One worker per output file; yields False if it is done or another live worker has it."""
    os.makedirs(os.path.dirname(path), exist_ok=True); lock = path + '.lock'
    if os.path.exists(path):
        yield False; return
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pid = open(lock).read().strip()
        if not pid or os.path.exists(f'/proc/{pid}'):
            yield False; return
        fd = os.open(lock, os.O_WRONLY | os.O_TRUNC)   # its worker died: take over
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        yield True
    finally:
        if os.path.exists(lock):
            os.remove(lock)


def fast_loss(model, x, ys, ctc_weight=0.1):
    """hush.adapt.loss_fn with the encoder in bf16 (AMX makes it several times faster here); the decoder stays 32-bit."""
    with torch.autocast('cpu', torch.bfloat16):
        enc, _ = model.encoder(x.unsqueeze(0), None)
    enc = enc.float(); y = torch.tensor(ys)
    logp = A.F.log_softmax(model.ctc.ctc_lo(enc), dim=-1).transpose(0, 1)
    l_ctc = A.F.ctc_loss(logp, y.unsqueeze(0), torch.tensor([enc.shape[1]]), torch.tensor([len(ys)]), blank=0, zero_infinity=True)
    ys_in, ys_out = A.add_sos_eos(y.unsqueeze(0), model.sos, model.eos, model.ignore_id)
    pred, _ = model.decoder(ys_in, A.target_mask(ys_in, model.ignore_id), enc, None)
    return ctc_weight * l_ctc + (1 - ctc_weight) * model.criterion(pred, ys_out)


if os.environ.get('HUSH_FP32') != '1':
    A.loss_fn = fast_loss


def jump(lm):
    """Largest step of the mouth centre between neighbouring frames, in mouth widths (r6/objective's check). lm: (frames, 68, 2), NaN = no face."""
    lm = lm[~np.isnan(lm).any((1, 2))]
    if len(lm) < 2: return 0.0
    return float(np.linalg.norm(np.diff(lm[:, 48:68].mean(1), axis=0), axis=1).max() / max(np.median(np.linalg.norm(lm[:, 54] - lm[:, 48], axis=1)), 1.0))


def swap_bad(first, rest, bad):
    """(recorded clips, others) without the bad ones; each bad recorded clip is replaced by the next good one of the others, same recording first."""
    day = lambda k: k[:8]; good = [x for x in rest if x[0] not in bad]; out = []
    for x in first:
        if x[0] in bad:
            x = next((y for y in good if day(y[0]) == day(x[0])), good[0]); good = [y for y in good if y[0] != x[0]]
        out.append(x)
    return out, good


def cohort_clips(C, spk):
    """(the 20 recorded clips, the other training clips in random order). Clips whose crop leaves the mouth for a background object
    (a jump of more than two mouth widths; only S03 among the first four tuning people) are taken out."""
    first, rest = C.load(spk, 'rec20'), C.load(spk, 'train')
    bad = {x[0] for x in first + rest if jump(np.load(C.face_path(x[0]))['landmarks']) > 2}
    first, rest = swap_bad(first, rest, bad); random.Random(11).shuffle(rest); return first, rest
