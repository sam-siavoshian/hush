"""Train one model for one actor, as eval/voice_train.py does (the app's recipe: front end + norms, lr 1e-4, one clip
per step, hush.adapt's loop with a checkpoint after every pass), with what this study varies:

  --epochs N     passes over the clips (the app: 5)
  --init TAG     start from an earlier adapter (the second stage of hush.adapt.adapt_models(first=...))
  --labels X     {clip: text}, or {clip: {"text": ..., "unsure": [0/1 per word]}}: the words marked unsure are left out
                 of the attention loss (their targets are ignored; they are still fed to the decoder as context)

Adapters go to /home/user/data/voice2/adapters/{actor}_{out}.pt, one line of time and peak memory per run to
/home/user/data/voice2/train_log.jsonl. Run under the heavy lock.
"""
import argparse, random, resource
import torch
import torch.nn.functional as F
from voice2_lib import *

ap = argparse.ArgumentParser()
ap.add_argument('--actor', required=True); ap.add_argument('--model', default='m1', choices=['m1', 'm2']); ap.add_argument('--labels', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--epochs', type=int, default=5); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--init', default='', help='start from this adapter (second stage)'); ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args(); torch.set_num_threads(a.threads)
dst = f'{V2}/adapters/{a.actor}_{a.out}.pt'
if os.path.exists(dst):
    print('exists', dst); raise SystemExit
from selfadapt_lib import _mmap_load
_mmap_load()
A = adapt_module()
from hush.recognizer import B, ROOT
from hush.ensemble import SECOND_MODEL, map_keys
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.mask import target_mask

args = json.load(open(f'{B}/models/LRS3_V_WER19.1/model.json')); args = args if isinstance(args, dict) else args[2]
units = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
token_list = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
model = E2E(len(token_list), argparse.Namespace(**args))
if a.model == 'm1':
    model.load_state_dict(torch.load(f'{B}/models/LRS3_V_WER19.1/model.pth', map_location='cpu'))
else:
    model.load_state_dict(map_keys(torch.load(SECOND_MODEL, map_location='cpu', weights_only=True)))
model.eval(); key = 'main' if a.model == 'm1' else 'second'
if a.init:
    model.load_state_dict(torch.load(find('adapters', f'{a.actor}_{a.init}.pt'), map_location='cpu', mmap=False)[key], strict=False)

rng = np.random.default_rng(a.seed); random.seed(a.seed); torch.manual_seed(a.seed)   # as hush.adapt.adapt
tok = A.Tokenizer(token_list)
names = A.trainable_names(model, 'frontend+norms')
params = dict(model.named_parameters())
for n, p in params.items():
    p.requires_grad = n in names
train_p = [params[n] for n in names]
lab = json.load(open(a.labels if os.path.exists(a.labels) else find('labels', f'{a.actor}_{a.labels}.json')))


def tokens(v):
    """-> (token ids, per-token 'unsure' flags or None). SentencePiece never joins two words, so a sentence's tokens
    are its words' tokens one after the other."""
    if isinstance(v, str):
        return tok(v), None
    ys, skip = [], []
    for w, u in zip(v['text'].split(), v['unsure']):
        t = tok(w); ys += t; skip += [bool(u)] * len(t)
    assert ys == tok(v['text']), v['text']
    return ys, (skip if any(skip) else None)


def masked_loss(x, ys, skip, ctc_weight=0.1):
    """hush.adapt.loss_fn with the attention targets of unsure words ignored."""
    enc, _ = model.encoder(x.unsqueeze(0), None)
    y = torch.tensor(ys, dtype=torch.long)
    logp = F.log_softmax(model.ctc.ctc_lo(enc), dim=-1).transpose(0, 1)
    l_ctc = F.ctc_loss(logp, y.unsqueeze(0), torch.tensor([enc.shape[1]]), torch.tensor([len(ys)]), blank=0, zero_infinity=True)
    ys_in, ys_out = add_sos_eos(y.unsqueeze(0), model.sos, model.eos, model.ignore_id)
    ys_out = ys_out.clone(); ys_out[0, :len(ys)][torch.tensor(skip)] = model.ignore_id
    pred, _ = model.decoder(ys_in, target_mask(ys_in, model.ignore_id), enc, None)
    return ctc_weight * l_ctc + (1 - ctc_weight) * model.criterion(pred, ys_out)


data = [(crops(a.actor, n),) + tokens(v) for n, v in lab.items()]
n_given = len(data); data = [d for d in data if 0 < len(d[1]) < len(d[0])]
n_masked = sum(sum(d[2]) for d in data if d[2]); n_tok = sum(len(d[1]) for d in data)
opt = torch.optim.AdamW(train_p, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(2, a.epochs * len(data)), pct_start=0.15)
ck, ep0, spent, t0 = dst[:-3] + '.ckpt', 0, 0.0, time.time()
if os.path.exists(ck):
    c = torch.load(ck, map_location='cpu', mmap=False, weights_only=False)
    model.load_state_dict(c['sd'], strict=False); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
    rng.bit_generator.state = c['rng']; torch.set_rng_state(c['torch']); ep0, spent = c['epoch'], c['spent']
    print(f'resumed after epoch {ep0}', flush=True)
for ep in range(ep0, a.epochs):
    model.train(); A._freeze_bn(model)
    order = list(range(len(data))); rng.shuffle(order); tot = 0.0
    for i in order:
        c, ys, skip = data[i]
        x = A.time_mask(A.to_input(A.augment(c, rng, False), rng), rng)
        loss = A.loss_fn(model, x, ys) if skip is None else masked_loss(x, ys, skip)
        if not torch.isfinite(loss):
            raise RuntimeError('diverged')
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(train_p, 5.0); opt.step(); sched.step()
        tot += float(loss.detach())
    print(f'  epoch {ep + 1}/{a.epochs} loss {tot / len(data):.3f} ({spent + time.time() - t0:.0f}s)', flush=True)
    if ep + 1 < a.epochs:
        torch.save(dict(sd={n: params[n].detach() for n in names}, opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state,
                        torch=torch.get_rng_state(), epoch=ep + 1, spent=spent + time.time() - t0), ck + '.tmp')
        os.replace(ck + '.tmp', ck)
model.eval()
torch.save({key: {n: params[n].detach().clone() for n in names}}, dst + '.tmp'); os.replace(dst + '.tmp', dst)
if os.path.exists(ck): os.remove(ck)
rec = dict(actor=a.actor, out=a.out, model=a.model, labels=os.path.basename(a.labels), init=a.init, n=len(data), dropped=n_given - len(data),
           frames=int(sum(len(d[0]) for d in data)), tokens=n_tok, tokens_ignored=int(n_masked), epochs=a.epochs, lr=a.lr,
           minutes=round((spent + time.time() - t0) / 60, 2), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), threads=a.threads)
print(json.dumps(rec), flush=True)
with open(f'{V2}/train_log.jsonl', 'a') as f:
    f.write(json.dumps(rec) + '\n')
