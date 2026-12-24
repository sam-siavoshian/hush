"""Shared parts of the memory study: data and splits, teacher-forced scores (fast, for tuning), closed-form fits, and
beam search from cached encoder outputs (the app's decoder: two models, beam 20, 8-bit)."""
import os, sys, glob, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from r6_memory_core import Store, Output, wrap, states, mix
DATA = '/home/user/data/memory'


def speakers(kind):
    s = sorted((os.path.basename(f)[:-3] for f in glob.glob(f'{DATA}/{kind}/*.pt')), key=lambda s: (len(s), s))
    return s


def load(kind, spk):
    d = torch.load(f'{DATA}/{kind}/{spk}.pt', weights_only=True)
    for r in d.values():
        for k, v in r.items():
            if torch.is_tensor(v) and v.dtype == torch.half: r[k] = v.float()
    return d


def split(d, seed=0, n_test_texts=15):
    """Test clips say sentences that no pool clip says. Pool order: every sentence once before any repeats.
    Cohort: its own fixed split; the pool is the 20 recorded clips, then the rest in random order."""
    if 'part' in next(iter(d.values())):
        P = {p: sorted(k for k in d if d[k]['part'] == p) for p in ('test', 'rec20', 'train')}
        np.random.default_rng(seed).shuffle(P['train']); return P['rec20'] + P['train'], P['test']
    by = {}
    for k in sorted(d): by.setdefault(d[k]['text'], []).append(k)
    rng = np.random.default_rng(seed); T = sorted(by); rng.shuffle(T)
    for t in T: rng.shuffle(by[t])
    test = [k for t in T[:n_test_texts] for k in by[t]]; pool, r = [], 0
    while any(len(by[t]) > r for t in T[n_test_texts:]):
        pool += [by[t][r] for t in T[n_test_texts:] if len(by[t]) > r]; r += 1
    return pool, test


class Heads:
    """Output layers of both models, in full precision: teacher-forced probabilities from cached states. Kept in a small
    file, so that tuning jobs need not load the models."""
    def __init__(self):
        f = f'{DATA}/heads.pt'
        if not os.path.exists(f):
            R = recognizer(quantize=False, beam=1).models()
            torch.save(dict(h=[m.decoder.output_layer.state_dict() for m in R], e=[m.ctc.ctc_lo.state_dict() for m in R]), f)
        self.w = torch.load(f)

    @torch.no_grad()
    def logp(self, part, j, h):
        return torch.log_softmax(torch.nn.functional.linear(h, self.w[part][j - 1]['weight'], self.w[part][j - 1]['bias']), -1)


def cat(d, keys, name):
    return torch.cat([d[k][name] for k in keys])


def targets(d, keys, part, j):
    return cat(d, keys, 'y' if part == 'h' else f'a{j}')


def whitening(kind, spk, part, j, dim, shrink=0.1):
    """Mean and a whitening projection to dim numbers, from the states of background speakers."""
    X = torch.cat([cat(load(kind, s), sorted(load(kind, s)), f'{part}{j}')[::(1 if part == 'h' else 5)] for s in spk]).double()
    mu = X.mean(0); C = (X - mu).T @ (X - mu) / len(X)
    w, V = torch.linalg.eigh(C); w, V = w.flip(0)[:dim], V.flip(1)[:, :dim]
    return mu.float(), (V / (w + shrink * w.mean()).sqrt()).float()


def recognizer(quantize=True, beam=20):
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    return Recognizer(beam=beam, second_model=SECOND_MODEL, quantize=quantize)


def errors(ref, hyp):
    from hush.trainer import word_errors
    return word_errors(ref, hyp)


def boot(groups, a, b, n=10000, seed=0):
    """Paired bootstrap of the WER change (b - a) in points. groups: speaker of each sentence; a, b: (errors, words)
    per sentence. -> (change, 95% interval over sentences, 95% interval over speakers)"""
    a, b, g = np.asarray(a, float), np.asarray(b, float), np.asarray(groups); rng = np.random.default_rng(seed)
    d, w = b[:, 0] - a[:, 0], a[:, 1]
    i = rng.integers(0, len(d), (n, len(d))); s = 100 * d[i].sum(1) / w[i].sum(1)
    G = np.unique(g); D = np.array([d[g == x].sum() for x in G]); W = np.array([w[g == x].sum() for x in G])
    j = rng.integers(0, len(G), (n, len(G))); t = 100 * D[j].sum(1) / W[j].sum(1)
    q = lambda v: tuple(np.round(np.percentile(v, [2.5, 97.5]), 1))
    return round(100 * d.sum() / w.sum(), 1), q(s), q(t)
