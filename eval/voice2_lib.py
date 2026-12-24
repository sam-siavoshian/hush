"""Shared pieces for the second voice-label study (eval/voice2_*.py; docs/research/voice_labels.md, "Faster training
and better labels"): can voice training be made much faster, or its labels cheaper to trust, without losing the gain?
Same speakers, frozen splits and true-text scoring as eval/voice_lib.py. Everything derived from MEAD (research-only,
CC BY-NC) lives in /home/user/data/voice2 and /home/user/data/voice, never in this repository.
"""
from voice_lib import *

V2 = '/home/user/data/voice2'
LOG2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voice2_results.log')


def find(kind, name):
    """A file of this study, or of the first one: adapters/{actor}_{tag}.pt, dec/{actor}_{tag}.jsonl, labels/..."""
    for root in (V2, V):
        if os.path.exists(f'{root}/{kind}/{name}'):
            return f'{root}/{kind}/{name}'
    return f'{V2}/{kind}/{name}'


def log2(**kw):
    kw['time'] = time.strftime('%m-%d %H:%M')
    with open(LOG2, 'a') as f:
        f.write(json.dumps(kw) + '\n')
    print(json.dumps(kw), flush=True)
