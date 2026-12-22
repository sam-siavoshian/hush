"""Shared pieces of the personal language model experiment (eval/plm_*.py): the text each arm may learn from,
scoring and paired bootstrap."""
import os, re, json, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.context_lib import clean_ctx, corrupt
P = '/home/user/data/plm'
SPLITS = {'A': (0, 200), 'B': (300, 200)}     # LRS3 parquet offset, n: tune on A only, report B
C_IDS = list(range(200, 300)) + list(range(500, 661))      # split C: the remaining 261 clips, a second test

def split_ids(split):
    return C_IDS if split == 'C' else list(range(SPLITS[split][0], sum(SPLITS[split])))

def enc_cache(split):
    """Cached outputs of both encoders, in split_ids order (A, B: eval/ensemble_eval.py; C: eval/plm_enc.py)."""
    return f'{P}/enc2_C.pt' if split == 'C' else '/home/user/data/enc2_cache_%d_%d.pt' % SPLITS[split]

_ctx = None
def ctx():
    global _ctx
    if _ctx is None: _ctx = {int(k): v for k, v in json.load(open(f'{P}/ctx.json')).items()}
    return _ctx

def last_words(text, n):
    return ' '.join(text.split()[-n:])

_talk_text = None
def _other_talks(talk, n_words=50000):
    global _talk_text
    c = ctx()
    if _talk_text is None:
        _talk_text = {}
        for j in sorted(c): _talk_text.setdefault(c[j]['talk'], clean_ctx(c[j]['before'] + ' ' + c[j]['target'] + ' ' + c[j]['after']))
    names = [t for t in sorted(_talk_text) if t != talk]; random.Random(talk).shuffle(names)
    out, n = [], 0
    for t in names:
        if n >= n_words: break
        out.append(_talk_text[t]); n += len(_talk_text[t].split())
    return '\n'.join(out)

_vocab = None
def arm_text(i, arm):
    """The text the personal model is built from for clip i under an arm ('' = none, i.e. the baseline decode).
      w100 w300 w500 : the last N words of the talk before the clip          before : everything before the clip
      rest           : the whole talk except the clip itself (optimistic: 'imported writing on the same topic')
      <arm>n25       : the same with 25% of the words wrong (eval.context_lib.corrupt, as for --context)
      <arm>x         : control - the same amount of text taken from an unrelated talk
      <arm>D         : the arm's text diluted with ~50,000 words of other talks"""
    global _vocab
    c = ctx()
    if i not in c: return ''
    if arm.endswith('D'):       # diluted: the arm's text plus ~50,000 words of 40 other talks (a big, mostly off-topic folder)
        return arm_text(i, arm[:-1]) + '\n' + _other_talks(c[i]['talk'])
    if arm.endswith('x'):
        ids = sorted(c); talks = sorted({c[j]['talk'] for j in ids if c[j]['talk'] != c[i]['talk']})
        other = random.Random(i).choice(talks); j = random.Random(i + 1).choice([j for j in ids if c[j]['talk'] == other])
        return arm_text(j, arm[:-1])
    if arm.endswith('n25'):
        if _vocab is None:
            from wordfreq import top_n_list
            _vocab = top_n_list('en', 3000)
        return corrupt(arm_text(i, arm[:-3]), 0.25, i, _vocab)
    b, a = clean_ctx(c[i]['before']), clean_ctx(c[i]['after'])
    if arm.startswith('w'): return last_words(b, int(arm[1:]))
    if arm == 'before': return b
    if arm == 'rest': return b + '\n' + a
    raise ValueError(arm)

def ed(r, h):
    r, h = r.split(), h.split(); d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return d[-1]

def wer(errs, nw):
    return 100 * sum(errs) / sum(nw)

def boot(e_new, e_base, nw, groups=None, n=10000, seed=0):
    """Paired bootstrap of WER(new) - WER(base) in points: 95% interval. Resamples sentences, or groups (talks)."""
    e_new, e_base, nw = map(lambda x: np.asarray(x, float), (e_new, e_base, nw))
    if groups is not None:
        g = {k: j for j, k in enumerate(dict.fromkeys(groups))}; gi = np.array([g[k] for k in groups])
        d = np.bincount(gi, e_new - e_base); w = np.bincount(gi, nw)
    else:
        d, w = e_new - e_base, nw
    rng = np.random.default_rng(seed); k = rng.integers(0, len(d), (n, len(d)))
    v = 100 * d[k].sum(1) / w[k].sum(1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def load_lm():
    """The beam search's built-in language model alone (no lip models)."""
    import torch
    from hush.recognizer import B, ROOT
    from espnet.asr.asr_utils import get_model_conf, torch_load
    from espnet.nets.lm_interface import dynamic_import_lm
    units = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
    tokens = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
    f, c = f'{B}/language_models/lm_en_subword/model.pth', f'{B}/language_models/lm_en_subword/model.json'
    args = get_model_conf(f, c); lm = dynamic_import_lm(getattr(args, 'model_module', 'default'), args.backend)(len(tokens), args)
    torch_load(f, lm)
    return lm.eval(), tokens
