"""Does per-user adaptation help on an unseen articulation style without leaking test sentences?
Adapt on 6 CREMA-D sentences (all emotions) of one actor, test on the OTHER 6 sentences of that actor."""
import sys, os, glob, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer
from eval.e2e_cremad import HushPipeline, read_video, SENT
from eval.bench import load_clips
from hush.recognizer import Recognizer
from hush.adapt import adapt

ap = argparse.ArgumentParser(); ap.add_argument('--actor', default='1015'); ap.add_argument('--epochs', type=int, default=5)
ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--mode', default='frontend+norms'); ap.add_argument('--beam', type=int, default=20)
a = ap.parse_args(); torch.set_num_threads(4)
TRAIN = {'IEO', 'TIE', 'IOM', 'IWW', 'TAI', 'MTI'}
hp = HushPipeline(); cache = '/home/user/data/cremad_adapt_crops'; os.makedirs(cache, exist_ok=True)
train, test = [], []
for f in sorted(glob.glob(f'/home/user/data/cremad_adapt/{a.actor}_*.flv')):
    k = os.path.basename(f)[:-4]; c_path = f'{cache}/{k}.npy'
    if not os.path.exists(c_path):
        fr, fps = read_video(f); c = hp.crops(fr, fps); np.save(c_path, c)
    c = np.load(c_path); s = k.split('_')[1]
    (train if s in TRAIN else test).append((c, SENT[s], k))
print(f'actor {a.actor}: {len(train)} adapt clips, {len(test)} test clips', flush=True)
lrs3 = load_clips(25, 150)

def evaluate(rec, tag):
    hy = [rec(c, nbest=1)[0]['text'] for c, _, _ in test]
    w = jiwer.wer([r for _, r, _ in test], hy); sx = np.mean([h == r for h, (_, r, _) in zip(hy, test)])
    hl = [rec(v, nbest=1)[0]['text'] for v, _ in lrs3]; wl = jiwer.wer([r for _, r in lrs3], hl)
    print(f'{tag}: held-out sentences WER {w:.3f} exact {sx:.2f} | general LRS3 WER {wl:.3f}', flush=True)
    return w, sx, wl, hy

rec = Recognizer(beam=a.beam)
b = evaluate(rec, 'before')
t0 = time.time(); adapt(rec, [(c, t) for c, t, _ in train], epochs=a.epochs, lr=a.lr, mode=a.mode); dt = time.time() - t0
af = evaluate(rec, f'after ({dt / 60:.1f} min adaptation)')
for (c, r, k), h0, h1 in zip(test, b[3], af[3]):
    if h0 != h1: print(f'  {k}: {h0}  ->  {h1}   (ref: {r})')
out = dict(tag=f'adapt_{a.actor}', mode=a.mode, epochs=a.epochs, lr=a.lr, n_adapt=len(train), n_test=len(test),
           wer_before=round(b[0], 4), wer_after=round(af[0], 4), exact_before=round(float(b[1]), 3), exact_after=round(float(af[1]), 3),
           lrs3_before=round(b[2], 4), lrs3_after=round(af[2], 4), adapt_minutes=round(dt / 60, 1))
print(json.dumps(out))
with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(out) + '\n')
