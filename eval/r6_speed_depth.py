"""Does the depth limit (hush/beam.py) keep every candidate near the best sentence, and what the user sees? 32-bit.

    python eval/r6_speed_depth.py [--lm 0.15] [--stride 9] [--depth 8]     # needs eval/r6_speed_curve.py encode
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_speed_curve import ENC, OB
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer
from hush.wordnet import WordEdit

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--lm', type=float, default=0.15); ap.add_argument('--stride', type=int, default=9); ap.add_argument('--depth', type=float, default=8)
    a = ap.parse_args(); torch.set_num_threads(4)
    rec = Recognizer(beam=20, second_model=SECOND_MODEL); rec.beam_search.weights['lm'] = a.lm; rec.warm_up()
    ids = [i for i in (json.loads(l)['id'] for l in open(f'{OB}/eval/openbench/dev.jsonl')) if os.path.exists(f'{ENC}/{i}.pt')][3::a.stride]
    slots = lambda h: WordEdit([x['text'] for x in h], [x['score'] for x in h]).slots
    n = dict(near=0, best=0, doubted=0, offered=0); T = {np.inf: 0.0, a.depth: 0.0}
    for j, i in enumerate(ids):
        e = torch.load(f'{ENC}/{i}.pt'); r = {}
        for d in (list(T) if j % 2 else list(T)[::-1]):
            rec.depth = d; t = time.perf_counter(); r[d] = rec.decode(e, 40); T[d] += time.perf_counter() - t
        full, lim = r[np.inf], r[a.depth]; cut = full[0]['score'] - a.depth + 1e-3
        near = [[(x['text'], x['score']) for x in h if x['score'] > cut] for h in (full, lim)]
        n['near'] += [x[0] for x in near[0]] == [x[0] for x in near[1]] and all(abs(x[1] - y[1]) < 1e-3 for x, y in zip(*near))
        n['best'] += full[0]['text'] == lim[0]['text']; s, q = slots(full), slots(lim)
        n['doubted'] += [(x['top'], x['flag']) for x in s] == [(x['top'], x['flag']) for x in q]; n['offered'] += s == q
    print(f'language-model weight {a.lm}, depth {a.depth:g}, {len(ids)} clips. The same: candidates within the depth {n["near"]}, best text {n["best"]}, doubted words {n["doubted"]}, '
          f'all other words offered {n["offered"]}. Search {T[np.inf] / len(ids):.2f} -> {T[a.depth] / len(ids):.2f} s')
