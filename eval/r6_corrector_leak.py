"""Are benchmark sentences in the corrector's training text? Exact sentences and shared 6-word runs between the open
benchmark's sentences (and the text before them) and the training part of the dictation text.

    python eval/r6_corrector_leak.py --split dev
"""
import argparse, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_corrector_split import load, SOURCES

ap = argparse.ArgumentParser(); ap.add_argument('--split', default='dev'); ap.add_argument('--n', type=int, default=6)
a = ap.parse_args()
from eval.openbench import meta, normalize
clips = meta(a.split)
grams = {}
for c in clips:
    w = normalize(c['text']).split()
    for i in range(len(w) - a.n + 1): grams.setdefault(' '.join(w[i:i + a.n]), set()).add(c['id'])
sents = {normalize(c['text']) for c in clips}
hit_g, hit_s = {}, set()
for src in SOURCES:
    for s in load(src, 'train'):
        if s in sents: hit_s.add(s)
        w = s.split()
        for i in range(len(w) - a.n + 1):
            g = ' '.join(w[i:i + a.n])
            if g in grams: hit_g.setdefault(g, set()).add(src)
ids = {i for g in hit_g for i in grams[g]}
print(f'{a.split}: {len(clips)} clips; identical sentences in training text: {len(hit_s)}; '
      f'clips sharing a {a.n}-word run: {len(ids)}')
for g, s in sorted(hit_g.items()): print('  ', g, sorted(s))
