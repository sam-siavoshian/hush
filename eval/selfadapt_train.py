"""Train one model for one actor on a label file (true labels, pseudo-labels, or a mix), with the app's default
recipe (hush.adapt: front-end + norms, lr 1e-4, 5 passes) or a label-free objective. Saves only the trained
parameters to /home/user/data/selfadapt/adapters/{actor}_{out}.pt. Run under the machine-wide heavy lock.

Label file (json): {clip name: text} or {clip name: {"text": ..., "trust": [0/1 per word], "w": weight}}.
  --loss ce      hush.adapt.adapt unchanged (CTC + attention on the given text)
  --loss masked  the same, but words with trust 0 are not trained on: no attention loss on their word pieces, and
                 in the CTC target they become a wildcard that matches any frames ("eos": 0 also leaves the
                 end-of-sentence token untrained, for labels whose first/last words may be missing)
  --loss tent    no text at all: entropy minimisation on the CTC and decoder outputs (TENT / SUTA style)
"""
import os, json, argparse, time, random
import numpy as np, torch, torch.nn.functional as F
from selfadapt_lib import *
from selfadapt_lib import _mmap_load

ap = argparse.ArgumentParser()
ap.add_argument('--actor', required=True); ap.add_argument('--model', default='m1'); ap.add_argument('--labels', default='')
ap.add_argument('--out', required=True); ap.add_argument('--epochs', type=int, default=5); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--mode', default='frontend+norms'); ap.add_argument('--strong', action='store_true')
ap.add_argument('--loss', default='ce'); ap.add_argument('--init', default='', help='start from this adapter')
ap.add_argument('--threads', type=int, default=2); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--max', type=int, default=0)
ap.add_argument('--labels2', default='', help='a second label file (e.g. the true-labelled clips) ...'); ap.add_argument('--rep2', type=int, default=1, help='... added this many times per pass')
a = ap.parse_args(); torch.set_num_threads(a.threads)
dst = f'{OUT}/adapters/{a.actor}_{a.out}.pt'
if os.path.exists(dst):
    print('exists', dst); raise SystemExit
_mmap_load()
import hush.adapt as A
from hush.recognizer import B, ROOT
from hush.ensemble import SECOND_MODEL, map_keys
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.mask import target_mask


class Rec:  # what hush.adapt.adapt needs of a Recognizer, without the language model and beam search
    def __init__(self):
        args = json.load(open(f'{B}/models/LRS3_V_WER19.1/model.json')); args = args if isinstance(args, dict) else args[2]
        units = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
        self.token_list = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
        self.model = E2E(len(self.token_list), argparse.Namespace(**args))
        if a.model == 'm1':
            self.model.load_state_dict(torch.load(f'{B}/models/LRS3_V_WER19.1/model.pth', map_location='cpu'))
        else:
            self.model.load_state_dict(map_keys(torch.load(SECOND_MODEL, map_location='cpu', weights_only=True)))
        self.model.eval()


rec = Rec(); key = 'main' if a.model == 'm1' else 'second'
if a.init:
    sd = torch.load(f'{OUT}/adapters/{a.actor}_{a.init}.pt', map_location='cpu', mmap=False)[key]
    rec.model.load_state_dict(sd, strict=False)
pool = {n: c for w in ('pool', 'pool2') if w in frozen_split(a.actor) for n, c, _ in actor_data(a.actor, w)}
t0 = time.time()

rng = np.random.default_rng(a.seed); random.seed(a.seed); torch.manual_seed(a.seed)   # as hush.adapt.adapt
model, tok = rec.model, A.Tokenizer(rec.token_list)
names = A.trainable_names(model, a.mode)
params = dict(model.named_parameters())
for n, p in params.items():
    p.requires_grad = n in names
train_p = [params[n] for n in names]
lab = json.load(open(a.labels)) if a.labels else {}
text_of = lambda v: v if isinstance(v, str) else v['text']

if a.loss == 'ce':  # the app's recipe (same steps as hush.adapt.adapt/train, plus a checkpoint after every pass)
    data = [(pool[n], tok(text_of(v)), None, 1.0) for n, v in lab.items() if n in pool]
    if a.labels2:
        data += [(pool[n], tok(text_of(v)), None, 1.0) for n, v in json.load(open(a.labels2)).items() if n in pool] * a.rep2
    data = [d for d in data if 0 < len(d[1]) < len(d[0])]
    if a.max: data = data[:a.max]

    def loss_of(x, item):
        return A.loss_fn(model, x, item[1])

elif a.loss == 'masked':
    data = []
    for n, v in lab.items():
        if n not in pool or not v['text'].strip():
            continue
        ys, tr = [], []
        for w, t in zip(A.normalize_text(v['text']).split(), v['trust']):
            p = tok(w); ys += p; tr += [int(t)] * len(p)
        if 0 < len(ys) < len(pool[n]) and sum(tr) > 0:
            data.append((pool[n], ys, tr + [int(v.get('eos', 1))], float(v.get('w', 1.0))))   # last flag: train the end-of-sentence token?

    def loss_of(x, item):
        _, ys, tr, w = item
        tr, eos_ok = tr[:-1], tr[-1]
        enc, _ = model.encoder(x.unsqueeze(0), None)
        logp = F.log_softmax(model.ctc.ctc_lo(enc), dim=-1)[0]                     # (T, V)
        star = logp.shape[1]
        logp = torch.cat([logp, torch.zeros(len(logp), 1)], 1)                      # wildcard column: log 1
        tgt = []
        for y, t in zip(ys, tr):
            if t: tgt.append(y)
            elif not tgt or tgt[-1] != star: tgt.append(star)
        l_ctc = F.ctc_loss(logp.unsqueeze(1), torch.tensor([tgt]), torch.tensor([len(logp)]), torch.tensor([len(tgt)]),
                           blank=0, zero_infinity=True)
        y = torch.tensor(ys).unsqueeze(0)
        ys_in, ys_out = add_sos_eos(y, model.sos, model.eos, model.ignore_id)
        ys_out = ys_out.clone(); ys_out[0, :len(ys)][torch.tensor(tr) == 0] = model.ignore_id
        if not eos_ok: ys_out[0, len(ys)] = model.ignore_id
        pred, _ = model.decoder(ys_in, target_mask(ys_in, model.ignore_id), enc, None)
        return w * (0.1 * l_ctc + 0.9 * model.criterion(pred, ys_out))

else:  # tent: the label file only supplies the decoder input (the model's own guess); no token is a target
    data = [(c, tok(text_of(lab[n])), None, 1.0) for n, c in pool.items() if n in lab]   # the clips named in the label file

    def ent(logits):
        p = F.log_softmax(logits, -1)
        return -(p.exp() * p).sum(-1)

    def loss_of(x, item):
        ys = item[1]
        enc, _ = model.encoder(x.unsqueeze(0), None)
        lc = model.ctc.ctc_lo(enc)[0]
        nb = lc.argmax(-1) != 0                                                    # as SUTA: entropy on non-blank frames
        l = ent(lc[nb]).mean() if nb.any() else ent(lc).mean() * 0
        if ys:
            y = torch.tensor(ys).unsqueeze(0)
            ys_in, _ = add_sos_eos(y, model.sos, model.eos, model.ignore_id)
            pred, _ = model.decoder(ys_in, target_mask(ys_in, model.ignore_id), enc, None)
            l = 0.5 * l + 0.5 * ent(pred[0]).mean()
        return l

opt = torch.optim.AdamW(train_p, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(2, a.epochs * len(data)), pct_start=0.15)
ck, ep0, spent = dst[:-3] + '.ckpt', 0, 0.0
if os.path.exists(ck):  # resume after an interruption (the machine is shared and processes get killed)
    c = torch.load(ck, map_location='cpu', mmap=False, weights_only=False)
    model.load_state_dict(c['sd'], strict=False); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
    rng.bit_generator.state = c['rng']; torch.set_rng_state(c['torch']); ep0, spent = c['epoch'], c['spent']
    print(f'resumed after epoch {ep0}', flush=True)
for ep in range(ep0, a.epochs):
    model.train(); A._freeze_bn(model)
    order = list(range(len(data))); rng.shuffle(order); tot = 0.0
    for i in order:
        x = A.time_mask(A.to_input(A.augment(data[i][0], rng, a.strong), rng), rng)
        loss = loss_of(x, data[i])
        if not torch.isfinite(loss):
            raise RuntimeError('diverged')
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(train_p, 5.0); opt.step(); sched.step()
        tot += float(loss.detach())
    print(f'  epoch {ep + 1}/{a.epochs} loss {tot / len(data):.3f} ({spent + time.time() - t0:.0f}s)', flush=True)
    if ep + 1 < a.epochs:
        torch.save(dict(sd={n: params[n].detach() for n in names}, opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state,
                        torch=torch.get_rng_state(), epoch=ep + 1, spent=spent + time.time() - t0), ck + '.tmp')
        os.replace(ck + '.tmp', ck)
model.eval(); n_used = len(data); t0 -= spent
sd = {n: p.detach().clone() for n, p in model.named_parameters() if n in set(names)}
if os.path.exists(ck): os.remove(ck)

torch.save({key: sd}, dst + '.tmp'); os.replace(dst + '.tmp', dst)
print(json.dumps(dict(actor=a.actor, out=a.out, model=a.model, loss=a.loss, n=n_used, minutes=round((time.time() - t0) / 60, 1),
                      peak_gb=round(peak_gb(), 2), threads=a.threads)), flush=True)
with open(f'{OUT}/train_log.jsonl', 'a') as f:
    f.write(json.dumps(dict(actor=a.actor, out=a.out, model=a.model, loss=a.loss, labels=a.labels, n=n_used, epochs=a.epochs,
                            minutes=round((time.time() - t0) / 60, 1), peak_gb=round(peak_gb(), 2), threads=a.threads)) + '\n')
