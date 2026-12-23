"""Shared code for the whisper experiments: pinyin -> what the lips can show, folds, a small CTC reader on cached
features of Hush's lip model, scoring, paired bootstrap over speakers and items."""
import os, re, glob, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
CROPS, FEATS = '/home/user/data/avw_crops', '/home/user/data/avw_feats'
INI = {'b': 'B', 'p': 'B', 'm': 'B', 'f': 'F', 'd': 'D', 't': 'D', 'n': 'D', 'l': 'D', 'z': 'S', 'c': 'S', 's': 'S',
       'zh': 'R', 'ch': 'R', 'sh': 'R', 'r': 'R', 'j': 'J', 'q': 'J', 'x': 'J', 'g': 'G', 'k': 'G', 'h': 'G', 'w': 'W', 'y': 'Y'}


def units(syl):
    """'xiao3' -> ['J', 'iao']: the initial's lip class (b/p/m look alike, d/t/n/l look alike, ...) and the final."""
    s = re.sub(r'[^a-zv]', '', syl.lower().replace('ü', 'v'))
    m = re.match(r'(zh|ch|sh|[bpmfdtnlzcsrjqxgkhwy])?(.*)', s); i, f = m.group(1), m.group(2)
    if i in ('j', 'q', 'x', 'y') and f.startswith('u'): f = 'v' + f[1:]
    if i in ('zh', 'ch', 'sh', 'r', 'z', 'c', 's') and f == 'i': f = 'ii'
    return ([INI[i]] if i else []) + ([f] if f else [])


def fold(item, k=4):
    """Item folds: contiguous blocks, because neighbouring phrases share words. Syllables (1-103) and phrases apart."""
    item = int(item)
    return (item - 1) * k // 103 if item <= 103 else min(k - 1, (item - 104) * k // 100)


def load(layer, speakers=None, modes=('normal', 'whisper')):
    out = []
    for f in sorted(glob.glob(f'{FEATS}/*.pt')):
        s, m, i = os.path.basename(f)[:-3].split('_')
        if m not in modes or (speakers and s not in speakers): continue
        z = np.load(f'{CROPS}/{s}_{m}_{i}.npz'); u = [x for y in z['syl'] for x in units(str(y))]
        x = torch.load(f)[layer].float()
        if u and len(x) > len(u) + 1: out.append(dict(spk=s, mode=m, item=int(i), x=x, u=u, n_syl=len(z['syl'])))
    return out


class Head(nn.Module):
    def __init__(s, d, n, h=192, drop=0.4, markers=0):
        super().__init__(); s.inp = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop))
        s.rnn = nn.GRU(h, h, batch_first=True, bidirectional=True); s.out = nn.Linear(2 * h, n); s.dp = nn.Dropout(drop)
        s.mark = nn.Embedding(markers, h) if markers else None
        if markers: nn.init.zeros_(s.mark.weight)

    def forward(s, x, lens, mode=None):
        h = s.inp(x)
        if s.mark is not None and mode is not None: h = h + s.mark(mode)[:, None]
        p = nn.utils.rnn.pack_padded_sequence(h, lens, batch_first=True, enforce_sorted=False)
        y, _ = nn.utils.rnn.pad_packed_sequence(s.rnn(p)[0], batch_first=True)
        return F.log_softmax(s.out(s.dp(y)), -1)


def batchify(data, vocab, bs, rng):
    o = sorted(range(len(data)), key=lambda i: len(data[i]['x']) + rng.uniform(-8, 8)); bat = [o[i:i + bs] for i in range(0, len(o), bs)]; rng.shuffle(bat)
    for b in bat:
        d = [data[i] for i in b]; L = torch.tensor([len(x['x']) for x in d])
        yield (nn.utils.rnn.pad_sequence([x['x'] for x in d], batch_first=True), L, torch.tensor([vocab[u] for x in d for u in x['u']]),
               torch.tensor([len(x['u']) for x in d]), torch.tensor([int(x['mode'] == 'whisper') for x in d]))


def fit(head, data, vocab, epochs, lr, seed=0, bs=16, use_mode=False, wd=1e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); head.train()
    steps = epochs * math.ceil(len(data) / bs); opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps + 1, pct_start=0.15)
    for _ in range(epochs):
        for x, L, y, ly, m in batchify(data, vocab, bs, rng):
            loss = F.ctc_loss(head(x, L, m if use_mode else None).transpose(0, 1), y, L, ly, zero_infinity=True)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(head.parameters(), 5.0); opt.step(); sch.step()
    return head.eval()


@torch.no_grad()
def read(head, data, inv, use_mode=False):
    out = []
    for d in data:
        p = head(d['x'][None], torch.tensor([len(d['x'])]), torch.tensor([int(d['mode'] == 'whisper')]) if use_mode else None)[0].argmax(-1).tolist()
        out.append([inv[k] for j, k in enumerate(p) if k and (j == 0 or k != p[j - 1])])
    return out


def dist(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[-1]


def boot(rows, a, b, n=4000, seed=0):
    """rows: [(speaker, item, {arm: errors}, units)]. Difference a-b in points; resamples speakers, then items within them."""
    rng = np.random.default_rng(seed); by = {}
    for s, i, e, w in rows: by.setdefault(s, []).append((e[a], e[b], w))
    A = {s: np.array(v, float) for s, v in by.items()}; S = list(A)
    f = lambda M: 100 * (M[:, 0].sum() - M[:, 1].sum()) / M[:, 2].sum()
    point = f(np.concatenate([A[s] for s in S])); bs = []
    for _ in range(n):
        bs.append(f(np.concatenate([A[s][rng.integers(0, len(A[s]), len(A[s]))] for s in rng.choice(S, len(S))])))
    per = {s: f(A[s]) for s in S}
    return point, *np.percentile(bs, [2.5, 97.5]), per
