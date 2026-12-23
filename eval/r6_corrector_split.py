"""Document-level train/dev/test split of the dictation text (eval/r6_corrector_text.py), shared by every
r6_corrector script. A document (a dialogue, a prompt thread) is wholly in one part: 2% dev, 2% test.

    from eval.r6_corrector_split import load
    load('soda', 'test')  -> list of sentences
"""
import hashlib

DATA = '/home/user/data/corr'
SOURCES = ('soda', 'oasst', 'wildchat', 'dolly')


def part(doc):
    h = int(hashlib.md5(doc.encode()).hexdigest()[:8], 16) % 100
    return 'dev' if h < 2 else 'test' if h < 4 else 'train'


def load(source, which, limit=None, with_doc=False):
    out = []
    for line in open(f'{DATA}/text_{source}.txt'):
        doc, s = line.rstrip('\n').split('\t')
        if part(doc) == which:
            out.append((doc, s) if with_doc else s)
            if limit and len(out) >= limit: break
    return out
