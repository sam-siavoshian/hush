"""Does the same clip give the same text twice? 60 dev webcam clips, both models, weight 0.15: 8-bit and 32-bit, with 2 and 4 threads, and repeated.

  python eval/r6_openbench_repeat.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.openbench import load, normalize, edits
import torch
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL

C = [c for c in load('dev') if c['kind'] == 'webcam'][::3][:60]; W = sum(len(normalize(c['text']).split()) for c in C); T = {}
for bits in (8, 32):
    r = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=bits == 8, lm_weight=0.15)
    for name, n in (('2 threads', 2), ('4 threads', 4), ('4 threads again', 4)):
        torch.set_num_threads(n); T[(bits, name)] = [normalize(r(c['crops'], nbest=1)[0]['text']) for c in C]
        print(f'{bits:2d}-bit {name:16s} WER {100 * sum(edits(normalize(c["text"]), t) for c, t in zip(C, T[(bits, name)])) / W:.1f}', flush=True)
def diff(a, b): return f'{sum(x != y for x, y in zip(T[a], T[b]))} of {len(C)} texts differ'
for bits in (8, 32): print(f'{bits}-bit: 2 against 4 threads: {diff((bits, "2 threads"), (bits, "4 threads"))}; 4 threads twice: {diff((bits, "4 threads"), (bits, "4 threads again"))}')
print('8-bit against 32-bit, 4 threads:', diff((8, '4 threads'), (32, '4 threads')))
