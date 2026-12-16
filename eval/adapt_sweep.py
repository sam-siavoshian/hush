"""Compare adaptation recipes on several CREMA-D actors.
For each actor: adapt on 6 sentences (all emotions), test on the OTHER 6 sentences (all emotions), so no test
sentence is ever seen in training. Also checks forgetting on 15 LRS3 clips from other speakers."""
import sys, os, glob, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer
from eval.e2e_cremad import HushPipeline, read_video, SENT
from eval.bench import load_clips
from hush.recognizer import Recognizer
from hush.adapt import adapt

CONFIGS = {
    'old':        dict(epochs=5, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong=False),
    'strongaug':  dict(epochs=5, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong=True),
    'lr3e-4':     dict(epochs=5, lr=3e-4, mode='frontend+norms', l2sp=1e-3, strong=True),
    'auto':       dict(epochs=None, lr=3e-4, mode='frontend+norms', l2sp=1e-3, strong=True),
    'low_auto':   dict(epochs=None, lr=3e-4, mode='frontend+low', l2sp=1e-3, strong=True),
    'auto_lo':    dict(epochs=None, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong=False),
    'auto_lo_s':  dict(epochs=None, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong=True),
    'old_l2':     dict(epochs=5, lr=1e-4, mode='frontend+norms', l2sp=1e-2, strong=False),
    # how much calibration is enough: the default recipe on a random subset of the adaptation clips
    'n12':        dict(epochs=5, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong=False, n=12),
    'n20':        dict(epochs=5, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong=False, n=20),
    'ep8':        dict(epochs=8, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong=False),
    # adapt more of the network (front-end + first 3 conformer blocks), gentle lr
    'low':        dict(epochs=5, lr=1e-4, mode='frontend+low', l2sp=0.0, strong=False),
    # default recipe, then blend weights: base + alpha * (adapted - base) ("WiSE-FT"), alpha 0.5 / 0.75
    'wise':       dict(epochs=5, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong=False, alphas=(0.5, 0.75)),
}
TRAIN = {'IEO', 'TIE', 'IOM', 'IWW', 'TAI', 'MTI'}

ap = argparse.ArgumentParser(); ap.add_argument('--actors', default='1015,1085,1048'); ap.add_argument('--configs', default=','.join(CONFIGS))
ap.add_argument('--beam', type=int, default=10); a = ap.parse_args(); torch.set_num_threads(4)
hp = HushPipeline(); cache = '/home/user/data/cremad_adapt_crops'; os.makedirs(cache, exist_ok=True)
lrs3 = load_clips(15, 150)
rec = Recognizer(beam=a.beam)
base = {k: v.clone() for k, v in rec.model.state_dict().items()}


def data_for(actor):
    tr, te = [], []
    for f in sorted(glob.glob(f'/home/user/data/cremad_adapt/{actor}_*_XX.flv')):
        k = os.path.basename(f)[:-4]; p = f'{cache}/{k}.npy'
        if not os.path.exists(p):
            fr, fps = read_video(f); c = hp.crops(fr, fps)
            if c is None: continue
            np.save(p, c)
        s = k.split('_')[1]
        (tr if s in TRAIN else te).append((np.load(p), SENT[s]))
    return tr, te


def evaluate(test):
    h = [rec(c, nbest=1)[0]['text'] for c, _ in test]
    w = jiwer.wer([r for _, r in test], h)
    hl = [rec(v, nbest=1)[0]['text'] for v, _ in lrs3]
    return w, float(np.mean([x == r for x, (_, r) in zip(h, test)])), jiwer.wer([r for _, r in lrs3], hl)


for actor in a.actors.split(','):
    tr, te = data_for(actor)
    rec.model.load_state_dict(base)
    w0, e0, l0 = evaluate(te)
    print(json.dumps(dict(actor=actor, config='none', n_adapt=len(tr), n_test=len(te), wer=round(w0, 4), exact=round(e0, 3), lrs3=round(l0, 4))), flush=True)
    for name in a.configs.split(','):
        rec.model.load_state_dict(base); t0 = time.time()
        cfg = dict(CONFIGS[name]); n = cfg.pop('n', None); alphas = cfg.pop('alphas', ())
        sub = [tr[i] for i in sorted(np.random.default_rng(0).choice(len(tr), n, replace=False))] if n else tr
        adapt(rec, sub, log=lambda *_: None, **cfg)
        tuned = {k: v.clone() for k, v in rec.model.state_dict().items()}
        for al in alphas:
            rec.model.load_state_dict({k: (base[k] + al * (tuned[k] - base[k])) if tuned[k].is_floating_point() else tuned[k] for k in tuned})
            w, e, l = evaluate(te)
            out = dict(actor=actor, config=f'{name}{al}', wer=round(w, 4), exact=round(e, 3), lrs3=round(l, 4))
            print(json.dumps(out), flush=True)
            with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(dict(tag='adapt_sweep', **out)) + '\n')
        rec.model.load_state_dict(tuned)
        w, e, l = evaluate(te)
        out = dict(actor=actor, config=name, wer=round(w, 4), exact=round(e, 3), lrs3=round(l, 4), minutes=round((time.time() - t0) / 60, 1))
        print(json.dumps(out), flush=True)
        with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(dict(tag='adapt_sweep', **out)) + '\n')
