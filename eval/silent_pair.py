"""Paired mode calibration: learn, from a handful of sentences a person has recorded BOTH ways (aloud and silently),
a map from their silent front-end features to their voiced ones - no transcripts are used. hush/study.py's
diagnostic session records exactly such pairs (30 sentences x 2 modes).

Maps, from least to most capacity (hush/silent.py holds the same code for the app):
  mean    one 512-d offset: voiced mean minus silent mean (needs no alignment, not even the same sentences)
  affine  per-dimension scale and offset matching mean and std (no alignment either)
  linear  ridge regression on frames aligned by dynamic time warping: V ~ S + (S - mu) W + d

Here the 'silent' side is a simulation on voiced clips (so the numbers say whether the machinery can undo a known
change from few pairs, not what it does for real silent speech):
  python eval/silent_pair.py lrs3_A "fb:0.5+ratenn:0.8" --fit 30 --n 100
  python eval/silent_pair.py mead --silent-set mead_att0.5 --fit 50
Fits on the first --fit pairs, reports CTC WER on the remaining clips. Results appended to eval/silent_results.log.
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import silent_lib as L
from silent_run import load_set
from hush.silent import fit_mode_map, apply_mode_map


def feats(rd, name, chain, n):
    tag = (chain or 'none').replace(':', '').replace('+', '_').replace('|', '_')
    p = f'{L.DATA}/feat_{name}_{tag}_{n}.pt'
    if os.path.exists(p):
        return torch.load(p)
    out = []
    for v, _ in load_set(name, n):
        x, _ = L.apply_pixel(v, chain)
        out.append(rd.frontend(x)[0].half())
    torch.save(out, p)
    return out


@torch.no_grad()
def decode_feats(rd, f):
    enc = rd.rec.model.encoder
    x = enc.embed(f[None].float()); x, _ = enc.encoders(x, None)
    if isinstance(x, tuple): x = x[0]
    if enc.normalize_before: x = enc.after_norm(x)
    return rd.beam(x[0])[0] if BEAM else rd.ctc(x[0])[0]


BEAM = False

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('set'); ap.add_argument('chain', nargs='?', default='none')
    ap.add_argument('--silent-set', default=None); ap.add_argument('--fit', type=int, default=30); ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--kinds', default='mean,affine,linear'); ap.add_argument('--ridge', default='3'); ap.add_argument('--context', type=int, default=0)
    ap.add_argument('--fit-every', type=int, default=0, help='fit on every k-th clip instead of the first --fit (same speakers in fit and test)')
    ap.add_argument('--beam', action='store_true', help='score with beam 10 + language model instead of greedy CTC')
    a = ap.parse_args()
    BEAM = a.beam
    rd = L.Reader(light=not a.beam)
    labels = [l for _, l in load_set(a.set, a.n)]
    V = feats(rd, a.set, 'none', len(labels))
    S = feats(rd, a.silent_set, 'none', len(labels)) if a.silent_set else feats(rd, a.set, a.chain, len(labels))
    tr = list(range(a.fit)); te = list(range(a.fit, len(labels)))
    if a.fit_every:
        tr = list(range(0, len(labels), a.fit_every)); te = [i for i in range(len(labels)) if i % a.fit_every]
    words = [L.word_errs(labels[i], '')[1] for i in te]

    def score(fs):
        return [L.word_errs(labels[i], decode_feats(rd, f))[0] for i, f in zip(te, fs)]

    res = {'voiced': score([V[i].float() for i in te]), 'silent': score([S[i].float() for i in te])}
    tag = f'pair{"-beam" if a.beam else ""} {a.set} {a.silent_set or a.chain} fit{len(tr)} test{len(te)}'
    lines = [f'{tag} voiced {L.corpus_wer(res["voiced"], words):.1%}  simulated-silent {L.corpus_wer(res["silent"], words):.1%}']
    for kind in a.kinds.split(','):
        for lam in ([float(x) for x in a.ridge.split(',')] if kind == 'linear' else [None]):
            m = fit_mode_map([S[i].float().numpy() for i in tr], [V[i].float().numpy() for i in tr], kind, ridge=lam or 1.0, context=a.context)
            e = score([torch.from_numpy(apply_mode_map(m, S[i].float().numpy())) for i in te])
            p = L.paired(res['silent'], e, words)
            lines.append(f'{tag} {kind}{"" if lam is None else f" ridge {lam} ctx {a.context}"}: {L.corpus_wer(e, words):.1%}  vs silent {p["diff"]:+.1f} '
                         f'[{p["lo"]:+.1f},{p["hi"]:+.1f}] better {p["better"]} worse {p["worse"]}')
    with open(os.path.join(L.EVAL, 'silent_results.log'), 'a') as f:
        for l in lines:
            print(l, flush=True); f.write(l + '\n')
