"""Error make-up of cached test decodes: substitutions / deletions / insertions per 100 reference words, and
how many hypothesis words there are per reference word (pseudo-label training can teach the model its own habit
of dropping words). python eval/selfadapt_errors.py --tags m1,pl_vens,sup20"""
import argparse, jiwer
from selfadapt_lib import *
ap = argparse.ArgumentParser(); ap.add_argument('--tags', required=True); ap.add_argument('--actors', default=','.join(ACTORS)); ap.add_argument('--set', default='test')
a = ap.parse_args()
for tag in a.tags.split(','):
    S = D = I = N = H = 0
    for actor in a.actors.split(','):
        d = read_dec(actor, a.set, tag)
        if not d: continue
        refs = [r['ref'] for r in d.values()]; hyps = [(r['nbest'][0]['text'] if r['nbest'] else '') or '<e>' for r in d.values()]
        m = jiwer.process_words(refs, hyps)
        S += m.substitutions; D += m.deletions; I += m.insertions; N += sum(len(r.split()) for r in refs); H += sum(len(h.split()) for h in hyps)
    if N: print(f'{tag:>14}: sub {100 * S / N:.1f} del {100 * D / N:.1f} ins {100 * I / N:.1f} per 100 words | hyp/ref words {H / N:.2f}')
