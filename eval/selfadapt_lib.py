"""Shared pieces for the label-free personalization study (eval/selfadapt_*.py).

Proxy and split are those of eval/adapt_many.py: per MEAD actor, 50 test clips of 50 sentences and a pool of 150
clips of OTHER sentences. Here the pool is treated as UNLABELLED (what the app sees in everyday use); its Whisper
references are used only to report how wrong the pseudo-labels were, and for the few-labels and all-labels rows.
Everything derived from MEAD (decodes, label files, adapters) lives in /home/user/data/selfadapt, not in the repo.
"""
import sys, os, json, time, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch

OUT = '/home/user/data/selfadapt'
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'selfadapt_results.log')
ACTORS = ['M007', 'W040', 'M005', 'M009', 'W036', 'W038']


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def frozen_split(actor):
    """Pool / test clip names and their references, frozen in {OUT}/splits/{actor}.json. adapt_many.split() depends on
    every transcript file in the shared MEAD folder (sentences are grouped across actors), so it shifts when an actor
    is added; the study reads the frozen copy (for M007, W040, M005 identical to the split of eval/adapt_many.jsonl)."""
    if actor not in _SPLITS:
        _SPLITS[actor] = json.load(open(f'{OUT}/splits/{actor}.json'))
    return _SPLITS[actor]


_SPLITS = {}


def actor_data(actor, which):
    """-> [(clip name, crops, reference)] for 'pool' (150 clips, other sentences), 'test' (50 clips) or 'pool2'
    (more clips that are not test sentences, see selfadapt_fetch.py more_pool)."""
    s = frozen_split(actor)
    out = []
    for k in s[which]:
        p = f'/home/user/data/mead_crops/{actor}/{k}.npy'
        if os.path.exists(p):
            out.append((k, np.load(p), s['text'][k]))
    return out


def lrs3_data(n=30, offset=150):
    """The 30 LRS3 test clips of other people that eval/adapt_many.py uses for its forgetting check (rows 150-179),
    read in small batches (the whole table needs several GB) and cached."""
    cache = f'{OUT}/lrs3_{offset}_{n}.npz'
    if not os.path.exists(cache):
        import pyarrow.parquet as pq
        rows, i = [], 0
        for b in pq.ParquetFile('/home/user/data/lrs3test/p0.parquet').iter_batches(batch_size=5, columns=['video', 'label']):
            if i + b.num_rows > offset:
                for r in b.to_pylist():
                    if offset <= i < offset + n:
                        rows.append((np.array(r['video'], dtype=np.uint8), r['label'].upper()))
                    i += 1
            else:
                i += b.num_rows
            if i >= offset + n:
                break
        np.savez(cache, refs=np.array([r for _, r in rows]), **{f'v{j}': v for j, (v, _) in enumerate(rows)})
    z = np.load(cache)
    return [(f'lrs3_{j}', z[f'v{j}'], str(r)) for j, r in enumerate(z['refs'])]


def _mmap_load():
    """torch.load with mmap, so loading a 1 GB checkpoint does not hold two copies in memory."""
    if getattr(torch.load, '_mm', False):
        return
    orig = torch.load

    def load(*a, **k):
        k.setdefault('mmap', True)
        try:
            return orig(*a, **k)
        except Exception:
            k.pop('mmap'); return orig(*a, **k)
    load._mm = True; torch.load = load
    orig_lsd = torch.nn.Module.load_state_dict

    def lsd(self, sd, strict=True, assign=False):
        # keep the frozen weights file-backed (shared page cache, reclaimable) instead of a private 1 GB copy;
        # a parameter that is trained or swapped later is copied on write
        try:
            return orig_lsd(self, sd, strict=strict, assign=all(getattr(v, 'dtype', None) == torch.float32 or True for v in sd.values()))
        except Exception:
            return orig_lsd(self, sd, strict=strict)
    torch.nn.Module.load_state_dict = lsd


def make_rec(mode, beam=10, adapter=None, adapter2=None):
    """mode: 'm1' main model alone, 'm2' second model alone, 'ens' both voting (the app's setup).
    adapter: path to {'main': state, 'second': state}; parts that are missing stay at the original weights.
    adapter2: optional other file to take the 'second' part from."""
    from hush.recognizer import Recognizer, _swap_in
    from hush.ensemble import SECOND_MODEL, map_keys
    _mmap_load()
    rec = Recognizer(beam=beam, second_model=SECOND_MODEL if mode == 'ens' else None)
    if mode == 'm2':  # same architecture: put the second model's weights into the single-model recognizer
        rec.model.load_state_dict(map_keys(torch.load(SECOND_MODEL, map_location='cpu', weights_only=True)))
    sd = torch.load(adapter, map_location='cpu', mmap=False) if adapter else {}
    sd2 = torch.load(adapter2, map_location='cpu', mmap=False) if adapter2 else sd
    if mode == 'm2':
        _swap_in(rec.model, sd2.get('second') or {}, rec._orig)
    else:
        _swap_in(rec.model, sd.get('main') or {}, rec._orig)
        if rec.model2 is not None:
            _swap_in(rec.model2, sd2.get('second') or {}, rec._orig2)
    return rec


def dec_path(actor, which, tag):
    return f'{OUT}/dec/{actor}_{which}_{tag}.jsonl'


def read_dec(actor, which, tag):
    """{clip: record} of a cached decode; only clips of the frozen split, with the frozen reference."""
    p = dec_path(actor, which, tag)
    if not os.path.exists(p):
        return {}
    out = {r['name']: r for r in map(json.loads, open(p))}
    if which in ('pool', 'pool2', 'test'):
        s = frozen_split(actor)
        out = {n: dict(out[n], ref=s['text'][n]) for n in s[which] if n in out}
    return out


def sc_path(actor, which, tag, src):
    """Teacher-forced scores of model `tag` on the guesses of `src` (decode tags, or a candidate list)."""
    return f'{OUT}/dec/{actor}_{which}_score-{tag}-on-{src.replace(",", "+")}.jsonl'


def read_sc(p):
    return {r['name']: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def edit_ops(ref, hyp):
    """Word alignment of hyp against ref -> list over hyp words: True where the hyp word matches the ref word it is
    aligned to. Also returns the number of errors."""
    r, h = ref.split(), hyp.split()
    D = np.zeros((len(r) + 1, len(h) + 1), int); D[:, 0] = np.arange(len(r) + 1); D[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    ok = [False] * len(h); i, j = len(r), len(h)
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            ok[j - 1] = r[i - 1] == h[j - 1]; i -= 1; j -= 1
        elif D[i, j] == D[i, j - 1] + 1:
            j -= 1
        else:
            i -= 1
    return ok, int(D[-1, -1])


def wer(refs, hyps):
    e = sum(edit_ops(r, h)[1] for r, h in zip(refs, hyps))
    return e / max(1, sum(len(r.split()) for r in refs))


def conf(h):
    from hush.quality import confidence
    return confidence(h)


def log_result(**kw):
    kw['time'] = time.strftime('%m-%d %H:%M')
    with open(LOG, 'a') as f:
        f.write(json.dumps(kw) + '\n')
    print(json.dumps(kw), flush=True)
