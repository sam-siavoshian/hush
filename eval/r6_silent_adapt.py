"""How many silent clips does personal training need? SSR7000, Hush's own recipe (hush.adapt: front-end + norms, 5
passes), first model only, beam 10. Cross-validated: 2 fixed folds of the 128 labelled clips; train on N clips of the
other folds, test on the fold.   python eval/r6_silent_adapt.py --n 20 --fold 0 [--speed 2.0] [--epochs 5] [--mode frontend+norms]"""
import sys, os, json, argparse, time; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from r6_silent_eval import items, OUT
import r6_silent_ssr as S
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=20); ap.add_argument('--fold', type=int, default=0); ap.add_argument('--speed', type=float, default=2.0)
ap.add_argument('--epochs', type=int, default=5); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--mode', default='frontend+norms'); ap.add_argument('--nt', type=int, default=4); a = ap.parse_args()
torch.set_num_threads(a.nt)
from hush.recognizer import Recognizer
from hush.adapt import adapt
from hush.prompts import key
from hush.trainer import word_errors
P = items('all'); o = np.random.default_rng(1).permutation(len(P)); te = [P[i] for i in o[a.fold::2]]; tr = [P[i] for i in o[1 - a.fold::2]]
tr = [tr[i] for i in np.random.default_rng(10 + a.fold).permutation(len(tr))][:a.n]
clip = lambda n: S.crops(f'{S.ROOT}/timit/timit-{n}.mp4', 0.31, a.speed, trim=1)
rec = Recognizer(device='cpu', beam=10); t0 = time.time()
if a.n: adapt(rec, [(clip(n), t) for n, t in tr], epochs=a.epochs, lr=a.lr, mode=a.mode, log=lambda s: print(s, flush=True))
mins = (time.time() - t0) / 60; R = []
for n, t in te:
    h = rec(clip(n), nbest=10); y = key(h[0]['text']) if h else ''; r = key(t); R.append(dict(n=n, ref=r, hyp=y, err=word_errors(r, y), words=len(r.split()), oracle=min([word_errors(r, key(q['text'])) for q in h] or [99])))
tag = f'adapt_n{a.n}_s{a.speed}_e{a.epochs}_lr{a.lr}_{a.mode}_f{a.fold}'; os.makedirs(OUT, exist_ok=True); json.dump(R, open(f'{OUT}/{tag}.json', 'w'))
print('RESULT', tag, f"WER {100 * sum(r['err'] for r in R) / sum(r['words'] for r in R):.1f}% of {sum(r['words'] for r in R)} words, train {mins:.1f} min", flush=True)
for r in R[:4]: print('  ', r['ref'], '|', r['hyp'])
