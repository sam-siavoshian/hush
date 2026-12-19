"""Which training recipe is best when a speaker has MANY clips (100-200, like a user who kept recording)?

Proxy: MEAD (eval/mead_fetch.py), front camera, actors reading varied TIMIT sentences in 8 emotions at 3
intensities, cropped with the app's own pipeline at the app's 1280x720. Per actor: 50 test clips of 50 sentences,
and N training clips of *other* sentences (each sentence once before any repeats), so no test sentence is ever
trained on. Main model alone (beam 10). Forgetting: WER on 30 LRS3 test clips of other people.

  python eval/adapt_many.py --actors M007 --configs default,ep10,low,lora,n50
Results: eval/adapt_many.jsonl, README "Personalization works". ('all' was not run: about 10 GB of memory.)
"""
import sys, os, glob, json, time, argparse, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer
from eval.bench import load_clips
from hush.recognizer import Recognizer
from hush.adapt import adapt, normalize_text

DATA = '/home/user/data/mead'
CROPS = '/home/user/data/mead_crops'
N_TEST = 50

CONFIGS = {
    'default': dict(epochs=5, lr=1e-4, mode='frontend+norms'),
    'ep10':    dict(epochs=10, lr=1e-4, mode='frontend+norms'),
    'low':     dict(epochs=5, lr=1e-4, mode='frontend+low'),          # + first 3 conformer blocks
    'all':     dict(epochs=5, lr=3e-5, mode='all'),                   # whole model, gentle lr
    'lora':    dict(epochs=5, lr=1e-4, mode='frontend+norms+lora'),   # + rank-8 adapters on every encoder block
    'n50':     dict(epochs=5, lr=1e-4, mode='frontend+norms', n=50),  # default recipe, fewer clips
    'lr2e-4':  dict(epochs=5, lr=2e-4, mode='frontend+norms'),
    'low_ep10': dict(epochs=10, lr=1e-4, mode='frontend+low'),
    'all_ep10': dict(epochs=10, lr=3e-5, mode='all'),
    'lora_ep10': dict(epochs=10, lr=1e-4, mode='frontend+norms+lora'),
}


def _dist(a, b):
    a, b = a.split(), b.split(); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


NUM = dict(zip('0 1 2 3 4 5 6 7 8 9 10 11 12'.split(), 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE'.split()))


def _words(t):
    return ' '.join(NUM.get(w, w) for w in t.split())


def references():
    """{clip: reference text}. MEAD has no per-clip text, so every clip used was transcribed by Whisper from its audio
    (eval/mead_fetch.py). All actors read the same script: transcripts of the same sentence are grouped (at most 35%
    of words differ) and the one closest to all others is the reference, so one mis-heard word does not count."""
    tr = {}
    for f in sorted(glob.glob(f'{DATA}/*.json')):
        tr.update({k[:-4]: _words(normalize_text(v)) for k, v in json.load(open(f)).items() if re.match(r'[MW]\d+_', k)})
    groups = []  # [representative text, [clips]]
    for k in sorted(tr):
        t = tr[k]
        if len(t.split()) < 3:
            continue
        g = next((g for g in groups if _dist(t, g[0]) <= 0.35 * max(len(t.split()), len(g[0].split()))), None)
        if g is None:
            groups.append([t, [k]])
        else:
            g[1].append(k)
    out = {}
    for _, ks in groups:
        texts = [tr[k] for k in ks]
        ref = min(texts, key=lambda t: sum(_dist(t, u) for u in texts))
        out.update({k: ref for k in ks})
    return out


def split(actor, n_train=150, seed=0):
    """-> (train, test, text) clip names and their text. Test: one clip each of N_TEST sentences. Train: clips of the
    other sentences, one per sentence first, then repeats, up to n_train."""
    text = {k: v for k, v in references().items() if k.startswith(actor + '_')}
    by = {}
    for k in sorted(text):
        by.setdefault(text[k], []).append(k)
    rng = np.random.default_rng(seed)
    sents = sorted(by); rng.shuffle(sents)
    for s in sents:
        rng.shuffle(by[s])
    test = [by[s][0] for s in sents[:N_TEST]]
    pool = sents[N_TEST:]
    train, r = [], 0
    while len(train) < n_train and any(len(by[s]) > r for s in pool):
        train += [by[s][r] for s in pool if len(by[s]) > r][:n_train - len(train)]
        r += 1
    return train, test, text


def load(actor, names, text):
    out = []
    for k in names:
        p = f'{CROPS}/{actor}/{k}.npy'
        if os.path.exists(p):
            out.append((np.load(p), text[k]))
    return out


# ------------------------------------------------------------------ LoRA (low-rank adapters, merged after training)
class LoRALinear(torch.nn.Module):
    def __init__(self, base, r=8, alpha=32):
        super().__init__()
        self.base, self.s = base, alpha / r
        self.lora_A = torch.nn.Parameter(torch.randn(r, base.in_features) / base.in_features ** 0.5)
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + self.s * (x @ self.lora_A.t()) @ self.lora_B.t()


LORA_TARGETS = ('self_attn.linear_q', 'self_attn.linear_k', 'self_attn.linear_v', 'self_attn.linear_out',
                'feed_forward.w_1', 'feed_forward.w_2', 'feed_forward_macaron.w_1', 'feed_forward_macaron.w_2')


def add_lora(model, r=8):
    for blk in model.encoder.encoders:
        for t in LORA_TARGETS:
            parent, name = blk.get_submodule(t.rsplit('.', 1)[0]), t.rsplit('.', 1)[1]
            setattr(parent, name, LoRALinear(getattr(parent, name), r))


@torch.no_grad()
def merge_lora(model):
    for blk in model.encoder.encoders:
        for t in LORA_TARGETS:
            parent, name = blk.get_submodule(t.rsplit('.', 1)[0]), t.rsplit('.', 1)[1]
            m = getattr(parent, name)
            if isinstance(m, LoRALinear):
                m.base.weight += m.s * m.lora_B @ m.lora_A
                setattr(parent, name, m.base)


def run_adapt(rec, data, cfg):
    cfg = dict(cfg)
    if cfg['mode'] == 'frontend+norms+lora':
        import hush.adapt as A
        orig = A.trainable_names
        A.trainable_names = lambda m, mode: orig(m, 'frontend+norms') + [n for n, _ in m.named_parameters() if 'lora_' in n]
        add_lora(rec.model)
        try:
            adapt(rec, data, log=lambda *_: None, **cfg)
        finally:
            A.trainable_names = orig
            merge_lora(rec.model)
    else:
        adapt(rec, data, log=lambda *_: None, **cfg)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--actors', default='M007,W040,M005')
    ap.add_argument('--configs', default='default,ep10,low,all,lora'); ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--beam', type=int, default=10)
    ap.add_argument('--no-base', action='store_true', help='skip the before-training row')
    ap.add_argument('--out', default='eval/adapt_many.jsonl')
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    lrs3 = load_clips(30, 150)
    rec = Recognizer(beam=a.beam)
    from hush.recognizer import B
    reset = lambda: rec.model.load_state_dict(torch.load(f'{B}/models/LRS3_V_WER19.1/model.pth', map_location='cpu', mmap=True))  # no 1 GB copy in memory

    def evaluate(test):
        h = [rec(c, nbest=1)[0]['text'] for c, _ in test]
        hl = [rec(v, nbest=1)[0]['text'] for v, _ in lrs3]
        return (jiwer.wer([r for _, r in test], [x or '<e>' for x in h]), float(np.mean([x == r for x, (_, r) in zip(h, test)])),
                jiwer.wer([r for _, r in lrs3], [x or '<e>' for x in hl]))

    def log(**kw):
        print(json.dumps(kw), flush=True)
        with open(a.out, 'a') as f: f.write(json.dumps(kw) + '\n')

    done = set()
    if os.path.exists(a.out):  # resumable: skip what is already measured
        done = {(r['actor'], r['config'], r.get('n_train')) for r in map(json.loads, open(a.out))}
    have = lambda actor, cfg: any(d[0] == actor and d[1] == cfg for d in done)
    for actor in a.actors.split(','):
        trn, tst, text = split(actor, a.n)
        train, test = load(actor, trn, text), load(actor, tst, text)
        if not a.no_base and not have(actor, 'none'):
            reset()
            w, e, l = evaluate(test)
            log(actor=actor, config='none', n_train=len(train), n_train_sentences=len({t for _, t in train}), n_test=len(test),
                test_words=sum(len(t.split()) for _, t in test), wer=round(w, 4), exact=round(e, 3), lrs3=round(l, 4))
        for name in a.configs.split(','):
            if have(actor, name):
                continue
            reset()
            cfg = dict(CONFIGS[name]); n = cfg.pop('n', None)
            sub = train[:n] if n else train
            t0 = time.time()
            run_adapt(rec, sub, cfg)
            mins = (time.time() - t0) / 60
            w, e, l = evaluate(test)
            log(actor=actor, config=name, n_train=len(sub), wer=round(w, 4), exact=round(e, 3), lrs3=round(l, 4),
                train_minutes=round(mins, 1), threads=a.threads)


if __name__ == '__main__':
    main()
