"""Guided decoding: at every step sharpen the decoder against its own habits. The same decoder is also run on ANOTHER clip of the
person (no text needed); what it says there is prior, not lips:  log p = log softmax((1 + g) log p(word | this clip) - g log p(word | other clip)).
SSR7000 (silent). dev = 25 clips for choosing, report = the other 103.
  python eval/r6_silent_guided.py --part dev --grid "0,0.1,0.3;0.5,0.1,0.3;..."   (g, CTC weight, LM weight; one model, beam 10)
  python eval/r6_silent_guided.py --part report --two --beam 20 --grid ...        (as the app: two models, beam 20)"""
import sys, os, json, copy, argparse; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, multiprocessing as mp
from espnet.nets.scorer_interface import BatchScorerInterface


class Guided(BatchScorerInterface):
    """Attention decoder with guidance. x: its own encoder output (None: the beam's); other: encoder output of another clip."""
    def __init__(self, dec, g, other, dec0=None): self.dec, self.g, self.other, self.x, self.dec0 = dec, g, other, None, dec0 or dec
    def _x(self, x): return x if self.x is None else self.x
    def init_state(self, x): return None
    def batch_init_state(self, x): return None
    def select_state(self, s, i, new_id=None): return None if s is None else s[i]
    def batch_score(self, ys, states, xs):
        n = len(ys); a, b = ([None] * n, [None] * n) if states[0] is None else zip(*states)
        x = xs if self.x is None else self.x[None].expand(n, -1, -1); p, sa = self.dec.batch_score(ys, list(a), x)
        if not self.g: return p, [(q, None) for q in sa]
        q, sb = self.dec0.batch_score(ys, list(b), self.other[None].expand(n, -1, -1))
        return torch.log_softmax((1 + self.g) * p - self.g * q, -1), list(zip(sa, sb))


def init(a_, nt):
    global rec, a, others, copies; a = a_; torch.set_num_threads(nt)
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from r6_silent_eval import clip
    rec = Recognizer(device='cpu', beam=a.beam, second_model=SECOND_MODEL if a.two else None, quantize=True)
    e = rec.encode(clip(a.other)); others = e if isinstance(e, tuple) else (e,)
    copies = [copy.deepcopy(m.decoder) for m in rec.models()]   # hush/fast.py caches one video per decoder: the other clip gets its own


def job(x):
    from r6_silent_eval import clip
    from hush.trainer import word_errors
    from hush.prompts import key
    n, t = x; f = f'{a.save}/{n}.json'
    if os.path.exists(f): return json.load(open(f))
    enc = rec.encode(clip(n)); enc = enc if isinstance(enc, tuple) else (enc,); r = key(t); out = []
    for g, c, l in a.G:
        bs = rec.beam_search; d = [Guided(m.decoder, g, o, z) for m, o, z in zip(rec.models(), others, copies)]
        names = ['decoder', 'decoder2'][:len(d)]; k = len(d)
        for i, (nm, s) in enumerate(zip(names, d)):
            if i: s.x = enc[1]
            bs.scorers[nm] = s; bs.full_scorers[nm] = s; bs.weights[nm] = (1 - c) / k; bs.weights['ctc' + '2' * i] = c / k
        bs.weights['lm'] = l; h = rec.decode(enc if k > 1 else enc[0], 10); y = key(h[0]['text']) if h else ''
        out.append(dict(n=n, ref=r, hyp=y, err=word_errors(r, y), words=len(r.split()), oracle=min([word_errors(r, key(q['text'])) for q in h] or [len(r.split())])))
    json.dump(out, open(f + '.p', 'w')); os.replace(f + '.p', f)   # a run that dies goes on where it was
    return out


if __name__ == '__main__':
    from r6_silent_eval import items, OUT
    ap = argparse.ArgumentParser(); ap.add_argument('--part', default='dev'); ap.add_argument('--grid', default='0,0.1,0.3;0.5,0.1,0.3;1,0.1,0.3;0.5,0.1,0;0,0.1,0;0.5,0.3,0.3'); ap.add_argument('--beam', type=int, default=10)
    ap.add_argument('--two', action='store_true'); ap.add_argument('--other', type=int, default=2000); ap.add_argument('--procs', type=int, default=4); a = ap.parse_args(); a.G = [tuple(map(float, g.split(','))) for g in a.grid.split(';')]
    a.save = f'{OUT}/guided_{a.part}_{"two" if a.two else "one"}_b{a.beam}_o{a.other}_{a.grid.replace(";", "_")}'; os.makedirs(a.save, exist_ok=True)
    with mp.Pool(a.procs, init, (a, max(1, 4 // a.procs))) as p: R = p.map(job, items(a.part), chunksize=1)
    json.dump(R, open(f'{OUT}/guided_{a.part}_{"two" if a.two else "one"}.json', 'w')); w = np.array([r[0]['words'] for r in R]); rng = np.random.default_rng(0); I = rng.integers(0, len(R), (4000, len(R)))
    e0 = np.array([r[0]['err'] for r in R])
    for k, g in enumerate(a.G):
        e = np.array([r[k]['err'] for r in R]); d = e - e0; lo, hi = np.percentile(100 * d[I].sum(1) / w[I].sum(1), [2.5, 97.5])
        print(f'{a.part} guide {g[0]} ctc {g[1]} lm {g[2]}: WER {100 * e.sum() / w.sum():.1f}%  vs first {100 * d.sum() / w.sum():+.1f} [{lo:+.1f}, {hi:+.1f}]  best of 10 {100 * sum(r[k]["oracle"] for r in R) / w.sum():.1f}%  words written/said {sum(len(r[k]["hyp"].split()) for r in R)}/{w.sum()}', flush=True)
    for r in R[::max(1, len(R) // 6)]: print(r[0]['ref'], '|', ' | '.join(q['hyp'] for q in r[:3]))
