"""Shared pieces for the augmentation study (eval/aug_*.py): does augmentation get more out of 10-20 recorded clips?

Proxy, speakers and frozen splits are those of the label-free study (eval/selfadapt_lib.py): per MEAD actor the first
N clips of the 150-clip pool are the "recorded" clips (true text), the 50 test clips share no sentence with them.
Tune speakers: M007, W040, M005. Test speakers: M009, W036, W038 (nothing is chosen on them).
Everything derived from MEAD (alignments, adapters, decodes) lives in /home/user/data/aug, not in the repo.
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from selfadapt_lib import frozen_split, actor_data, make_rec, edit_ops, wer, peak_gb, _mmap_load, OUT as SELF_OUT

AUG = '/home/user/data/aug'
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'aug_results.log')
TUNE = ['M007', 'W040', 'M005']
TEST = ['M009', 'W036', 'W038']
for d in ('adapters', 'dec', 'align', 'logs'):
    os.makedirs(f'{AUG}/{d}', exist_ok=True)


def log_result(**kw):
    kw['time'] = time.strftime('%m-%d %H:%M')
    with open(LOG, 'a') as f:
        f.write(json.dumps(kw) + '\n')
    print(json.dumps(kw), flush=True)


def recorded(actor, n):
    """The first n pool clips with their true text: [(name, crops, text)] (the 'sup20' clips of the earlier study for n=20)."""
    s = frozen_split(actor)
    out = []
    for k in s['pool']:
        p = f'/home/user/data/mead_crops/{actor}/{k}.npy'
        if os.path.exists(p):
            out.append((k, np.load(p), s['text'][k]))
        if len(out) == n:
            break
    return out


class Bare:
    """What hush.adapt needs of a Recognizer (model + token list), without the language model and beam search."""

    def __init__(self, which='m1'):
        from hush.recognizer import B, ROOT
        from hush.ensemble import SECOND_MODEL, map_keys
        from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
        _mmap_load()
        args = json.load(open(f'{B}/models/LRS3_V_WER19.1/model.json')); args = args if isinstance(args, dict) else args[2]
        units = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
        self.token_list = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
        self.model = E2E(len(self.token_list), argparse.Namespace(**args))
        if which == 'm1':
            self.model.load_state_dict(torch.load(f'{B}/models/LRS3_V_WER19.1/model.pth', map_location='cpu'))
        else:
            self.model.load_state_dict(map_keys(torch.load(SECOND_MODEL, map_location='cpu', weights_only=True)))
        self.model.eval()


def adapter_path(actor, name):
    return f'{AUG}/adapters/{actor}_{name}.pt'


def dec_path(actor, tag):
    return f'{AUG}/dec/{actor}_test_{tag}.jsonl'


def read_dec(actor, tag):
    """{clip: (errors, words)} for a cached test decode. Tags starting with 'self:' read the earlier study's decodes
    (self:sup20 = main model after 20 recorded clips, self:ens_sup20 = both models, the app's decoding)."""
    p = f'{SELF_OUT}/dec/{actor}_test_{tag[5:]}.jsonl' if tag.startswith('self:') else dec_path(actor, tag)
    if not os.path.exists(p):
        return {}
    s = frozen_split(actor)
    d = {r['name']: r for r in map(json.loads, open(p))}
    return {n: (edit_ops(s['text'][n], d[n]['nbest'][0]['text'] if d[n]['nbest'] else '')[1], len(s['text'][n].split()))
            for n in s['test'] if n in d}


def spans_path(actor, which):
    """Cached CTC word positions of an actor's recorded clips for model m1 / m2 (eval/aug_align.py spans)."""
    return f'{AUG}/align/{actor}_{which}_spans.json'
