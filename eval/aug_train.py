"""Train one model for one actor on its first N recorded clips, with the app's recipe (hush.adapt: front end + norms,
lr 1e-4, 5 passes, default augmentation) plus one augmentation arm. Run under the machine-wide heavy lock.

  --splice K     K spliced clips per real clip, new ones every pass (K=1: twice the steps)
  --replace P    instead: each step uses a spliced clip with probability P (same number of steps as the baseline)
  --phrase L     spliced runs of 1..L words from one clip (1 = single words)
  --fade F       cross-fade frames at a join (0 = hard cut)
  --cut-pos, --still   where a word boundary is put between two CTC emissions (aug_splice.cuts_from_spans)
  --speed R      speaking-rate change: resample time by a factor in [1-R, 1+R]
  --generic G    G CREMA-D clips of other speakers added per pass
  --epochs E     passes (the control for arms that add steps is more passes over the real clips)
"""
import os, json, argparse, time, random
import numpy as np, torch
from aug_lib import *
from aug_splice import word_cuts, cuts_from_spans, splice

ap = argparse.ArgumentParser()
ap.add_argument('--actor', required=True); ap.add_argument('--model', default='m1'); ap.add_argument('--n', type=int, default=20)
ap.add_argument('--out', required=True); ap.add_argument('--epochs', type=int, default=5); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--splice', type=int, default=0); ap.add_argument('--replace', type=float, default=0.0)
ap.add_argument('--phrase', type=int, default=1); ap.add_argument('--fade', type=int, default=2)
ap.add_argument('--cut-pos', type=float, default=0.75); ap.add_argument('--still', type=int, default=0)
ap.add_argument('--speed', type=float, default=0.0); ap.add_argument('--generic', type=int, default=0)
ap.add_argument('--threads', type=int, default=3); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args(); torch.set_num_threads(a.threads)
dst = adapter_path(a.actor, a.out)
if os.path.exists(dst):
    print('exists', dst); raise SystemExit
import hush.adapt as A

rec = Bare(a.model); key = 'main' if a.model == 'm1' else 'second'
t0 = time.time()
rng = np.random.default_rng(a.seed); random.seed(a.seed); torch.manual_seed(a.seed)   # as hush.adapt.adapt
rng2 = np.random.default_rng(a.seed + 1)                                              # what the arm adds draws from here
model, tok = rec.model, A.Tokenizer(rec.token_list)
clips = recorded(a.actor, a.n)
data = [(c, tok(t)) for _, c, t in clips]
data = [(c, ys) for c, ys in data if 0 < len(ys) < len(c)]
bank, t_align = [], 0.0
if a.splice or a.replace:
    cache = spans_path(a.actor, a.model)
    spans = json.load(open(cache)) if os.path.exists(cache) else {}
    for name, c, t in clips:
        words = [tok(w) for w in A.normalize_text(t).split()]
        if name not in spans:
            spans[name] = word_cuts(model, c, words, spans_only=True)
        if spans[name]:
            bank.append((c, words, cuts_from_spans(spans[name], c, pos=a.cut_pos, still=a.still)))
    json.dump(spans, open(cache + '.tmp', 'w')); os.replace(cache + '.tmp', cache)
    t_align = time.time() - t0
    print(f'aligned {len(bank)}/{len(clips)} clips in {t_align:.0f}s', flush=True)
generic = []
if a.generic:
    import glob
    SENT = {'IEO': "IT'S ELEVEN O'CLOCK", 'TIE': 'THAT IS EXACTLY WHAT HAPPENED', 'IOM': "I'M ON MY WAY TO THE MEETING",
            'IWW': 'I WONDER WHAT THIS IS ABOUT', 'TAI': 'THE AIRPLANE IS ALMOST FULL', 'MTI': 'MAYBE TOMORROW IT WILL BE COLD',
            'IWL': 'I WOULD LIKE A NEW ALARM CLOCK', 'ITH': "I THINK I HAVE A DOCTOR'S APPOINTMENT", 'DFA': "DON'T FORGET A JACKET",
            'ITS': "I THINK I'VE SEEN THIS BEFORE", 'TSI': 'THE SURFACE IS SLICK', 'WSI': "WE'LL STOP IN A COUPLE OF MINUTES"}   # CREMA-D (ODbL)
    files = sorted(glob.glob('/home/user/data/cremad_crops/*.npy'))
    generic = [(f, tok(SENT[os.path.basename(f).split('_')[1]])) for f in files]

names = A.trainable_names(model, 'frontend+norms')
params = dict(model.named_parameters())
for n, p in params.items():
    p.requires_grad = n in names
train_p = [params[n] for n in names]
per_epoch = len(data) * (1 + a.splice) + a.generic
opt = torch.optim.AdamW(train_p, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(2, a.epochs * per_epoch), pct_start=0.15)
frames = 0
for ep in range(a.epochs):
    model.train(); A._freeze_bn(model)
    order = list(range(len(data))); rng.shuffle(order); tot = 0.0
    items = [data[i] for i in order]
    if a.replace:
        items = [(lambda s: (s[0], s[1]))(splice(bank, rng2, a.phrase, a.fade)) if rng2.random() < a.replace else it for it in items]
    extra = [(lambda s: (s[0], s[1]))(splice(bank, rng2, a.phrase, a.fade)) for _ in range(len(data) * a.splice)]
    for j in rng2.choice(len(generic), a.generic, replace=False) if a.generic else []:
        extra.append((np.load(generic[j][0]), generic[j][1]))
    if extra:
        items = items + extra
        items = [items[i] for i in rng2.permutation(len(items))]
    for crops, ys in items:
        if len(ys) >= len(crops):
            continue
        if a.speed:
            n = max(A.MIN_FRAMES, int(round(len(crops) / rng2.uniform(1 - a.speed, 1 + a.speed))))
            if n > len(ys) + 2:
                crops = crops[np.clip(np.round(np.linspace(0, len(crops) - 1, n)).astype(int), 0, len(crops) - 1)]
        x = A.time_mask(A.to_input(A.augment(crops, rng, False), rng), rng)
        loss = A.loss_fn(model, x, ys)
        if not torch.isfinite(loss):
            raise RuntimeError('diverged')
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(train_p, 5.0); opt.step(); sched.step()
        tot += float(loss.detach()); frames += len(crops)
    print(f'  epoch {ep + 1}/{a.epochs} loss {tot / len(items):.3f} ({time.time() - t0:.0f}s)', flush=True)
model.eval()
sd = {n: p.detach().clone() for n, p in model.named_parameters() if n in set(names)}
torch.save({key: sd}, dst + '.tmp'); os.replace(dst + '.tmp', dst)
r = dict(step='train', actor=a.actor, out=a.out, model=a.model, n=len(data), epochs=a.epochs, splice=a.splice, replace=a.replace,
         phrase=a.phrase, fade=a.fade, cut_pos=a.cut_pos, still=a.still, speed=a.speed, generic=a.generic, steps=a.epochs * per_epoch, frames=frames,
         minutes=round((time.time() - t0) / 60, 2), align_s=round(t_align, 1), peak_gb=round(peak_gb(), 2), threads=a.threads)
with open(f'{AUG}/train_log.jsonl', 'a') as f:
    f.write(json.dumps(r) + '\n')
print(json.dumps(r), flush=True)
