"""Pilot: does training on degraded pictures help on real webcams? The recipe of hush/adapt.py (front end and norms), both models.

    python eval/r6_webcam_train.py clean|degraded|none [--rounds 3]      # then: python eval/r6_webcam_train.py table

Training: the 86 NASA studio clips of dev, each three times. "clean": as they are (the control: what more training on such speech does by
itself). "degraded": each time with another kind of damage, drawn from MIX. Test: the desk webcams of dev, 30 other speakers; and the CREMA-D clips of
eval/r6_speed_data.py, to see what is lost on clean pictures. A pilot on dev, not a result to quote: the picture damage was chosen while looking at dev.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hush.recognizer
import numpy as np, torch
from eval.r6_webcam_degrade import OB, clips, folder
from eval.r6_speed_data import load
D = '/home/user/data/openbench'; OUT = '/home/user/data/webcam/train'
MIX = ['clean', 'size:240+vp8:100@240', 'size:240+vp8:60@180+x264:600', 'size:240+vp8:60@180+x264:600', 'size:240+dim:0.1+smear:4+drop:0.1+vp8:300@360+x264:1000', 'size:240+dim:0.03+smear:4+vp8:150@240+x264:600']


def webcams():
    F = json.load(open(f'{D}/why.json')); return [c for c in map(json.loads, open(f'{OB}/eval/openbench/dev.jsonl')) if c['kind'] == 'webcam' and F[c['id']]['face'] >= 200 and c['live_fps'] >= 20]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('arm'); ap.add_argument('--rounds', type=int, default=3); a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    if a.arm == 'table':
        import importlib.util as u
        q = u.spec_from_file_location('ob', f'{OB}/eval/openbench.py'); N = u.module_from_spec(q); q.loader.exec_module(N)
        R = {k: json.load(open(f'{OUT}/{k}.json')) for k in ('none', 'clean', 'degraded') if os.path.exists(f'{OUT}/{k}.json')}
        for name, C in (('desk webcams', [(c['id'], c['speaker'], c['text']) for c in webcams()]), ('CREMA-D', [(n, n.split('_')[0], r) for n, k, _, r in load('crema')[::4]])):
            E = {k: [dict(speaker=s, words=len(N.normalize(t).split()), err=N.edits(N.normalize(t), N.normalize(R[k][i]))) for i, s, t in C] for k in R}
            for k in R:
                line = f'{name:13s} trained on {k:9s} WER {N.wer(E[k]):5.1f}'
                for b in ('none', 'clean'):
                    if b in R and b != k: J = [dict(x, base=y['err']) for x, y in zip(E[k], E[b])]; f = lambda x: N.wer(x) - N.wer(x, 'base'); lo, hi = N.boot(J, f); line += f'   against {b}: {f(J):+5.1f} ({lo:+.1f} to {hi:+.1f})'
                print(line)
        sys.exit()
    torch.set_num_threads(4)
    from hush.adapt import adapt_models
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    rec = Recognizer(beam=20, second_model=SECOND_MODEL); rng = np.random.default_rng(0); t = time.time()
    if a.arm != 'none':
        pairs = [(np.load(f'{folder("clean" if a.arm == "clean" else MIX[rng.integers(len(MIX))])}/{c["id"]}.npy'), c['text']) for _ in range(a.rounds) for c in clips()]
        sd = adapt_models(rec, pairs, 'cpu', epochs=1); torch.save(sd, f'{OUT}/{a.arm}.pt'); print(f'trained in {(time.time() - t) / 60:.0f} min', flush=True)
    test = [(c['id'], np.load(f'{D}/clips/{c["id"]}.npy')) for c in webcams()] + [(n, c) for n, k, c, r in load('crema')[::4]]
    out = {}
    for i, x in test: h = rec(x, nbest=1); out[i] = h[0]['text'] if h else ''
    json.dump(out, open(f'{OUT}/{a.arm}.json', 'w')); print('read', len(out), 'clips', flush=True)
