"""Tune the retrieval memory with teacher forcing (seconds, no beam search): how much more probable does the memory make
the true next piece of sentences it has never seen? Settings are chosen here on tuning speakers, then checked with beam
search (r6_memory_run.py).
  python eval/r6_memory_tune.py grid s2,s3,.. --bg s20,s21,.. [--n 50] [--part h|e]
"""
import sys, os, argparse, itertools, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from r6_memory_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('kind'); ap.add_argument('spk'); ap.add_argument('--bg', default='')
ap.add_argument('--n', type=int, default=50); ap.add_argument('--part', default='h'); ap.add_argument('--other', action='store_true', help='control: the memory of the next speaker')
a = ap.parse_args(); torch.set_num_threads(4)
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL
heads = Heads(Recognizer(beam=1, second_model=SECOND_MODEL)); P = a.part
spk = a.spk.split(','); D = {s: load(a.kind, s) for s in spk}
norms = {'raw': [(None, None)] * 2}
if a.bg:
    for dim in (64, 128, 256, 768): norms[f'white{dim}'] = [whitening(a.kind, a.bg.split(','), 'h' if P == 'h' else 'e', j, dim) for j in (1, 2)]
    mu = [torch.cat([cat(load(a.kind, s), sorted(load(a.kind, s)), f'{"h" if P == "h" else "e"}{j}') for s in a.bg.split(',')]).mean(0) for j in (1, 2)]
    norms['mean'] = [(m, None) for m in mu]
rows = []
base = [[], []]; look = {n: [[], []] for n in norms}
for i, s in enumerate(spk):
    pool, test = split(D[s]); src, sp = (D[spk[(i + 1) % len(spk)]], None) if a.other else (D[s], None)
    said = {D[s][k]['text'] for k in test}; mem = [k for k in (split(src)[0] if a.other else pool) if src[k]['text'] not in said][:a.n]
    for j in (1, 2):
        y = targets(D[s], test, P, j); lp = heads.logp(P, j, cat(D[s], test, f'{P}{j}'))
        base[j - 1].append((lp.gather(1, y[:, None])[:, 0], y, lp.argmax(1) == y, torch.full_like(y, i)))
        for n, w in norms.items():
            st = Store(768, *w[j - 1]); st.add(cat(src, mem, f'{P}{j}'), targets(src, mem, P, j))
            look[n][j - 1].append(st.look_up(cat(D[s], test, f'{P}{j}'), 32) + (y,))
B = [torch.cat([b[0] for b in base[j]]) for j in (0, 1)]; Y = [torch.cat([b[1] for b in base[j]]) for j in (0, 1)]
keep = [torch.ones_like(y, dtype=torch.bool) if P == 'h' else y > 0 for y in Y]   # CTC: judge the frames that carry a piece, and blanks apart
nll = lambda lps, m=keep: -sum(float(l[k].mean()) for l, k in zip(lps, m)) / 2
print(f'part {P}, {len(spk)} speakers, memory of {a.n} sentences{" of ANOTHER speaker" if a.other else ""}: model alone nll {nll(B):.3f}, top-1 {sum(float(torch.cat([b[2] for b in base[j]])[keep[j]].float().mean()) for j in (0, 1)) / 2:.3f}')
tried = 0
for n in norms:
    L = [[torch.cat([x[c] for x in look[n][j]]) for c in (0, 1)] for j in (0, 1)]
    hit = sum(float((L[j][1][:, 0] == Y[j])[keep[j]].float().mean()) for j in (0, 1)) / 2
    q = torch.quantile(L[0][0][:, 0][:100000], torch.tensor([.1, .25, .5, .75, .9]))
    best = []
    for k, temp, lam, gq, width in itertools.product((1, 4, 8, 16, 32), (.02, .05, .1, .2), (.1, .2, .3, .5, .7), (None, 0, 1, 2, 3), (.02, .05)):
        gate = -9 if gq is None else float(q[gq])
        if gq is None and width != .05: continue
        out = []
        for j in (0, 1):
            sim, v = L[j][0][:, :k], L[j][1][:, :k]
            g = lam * torch.sigmoid((sim[:, 0] - gate) / width)
            out.append(torch.log(((1 - g) * B[j].exp() + g * (torch.softmax(sim / temp, -1) * (v == Y[j][:, None])).sum(1)).clamp_min(1e-30)))
        tried += 1; best.append((nll(out), nll(out, [~x for x in keep]) if P == 'e' else 0, dict(k=k, temp=temp, lam=lam, gate=round(gate, 2), width=width)))
    best.sort(key=lambda r: r[0] + (3 * r[1] if P == 'e' else 0))
    print(f'{n:9} nearest neighbour right {hit:.3f}; similarity quantiles {[round(float(x), 2) for x in q]}; best 3:', *[f'\n     nll {b[0]:.3f} blank {b[1]:.3f} {b[2]}' for b in best[:3]])
print('settings tried:', tried)
