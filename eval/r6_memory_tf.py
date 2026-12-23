"""Quick tuning of every kind of instant learning with teacher forcing: how probable is the true next piece of each test
sentence after learning? No beam search, so a setting costs seconds. Reports all pieces, and apart: pieces that occur in the
learned sentences and pieces that do not (does it learn lips or words?).
  python eval/r6_memory_tf.py cohort S02,S03,S04,S06 configs.json --n 70 --out FILE.jsonl [--shard 0/2] [--threads 2] [--bg S02,...]
  python eval/r6_memory_tf.py report FILE.jsonl
Configs as in r6_memory_run.py. Gradients for the affine correction do not depend on the settings: kept in <data>/<kind>_grad/.
"""
import sys, os, json, time, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from r6_memory_lib import *


def grads(kind, spk, full, keys, d):
    from r6_memory_core import encoder_gradient
    f = f'{DATA}/{kind}_grad/{spk}.pt'; os.makedirs(os.path.dirname(f), exist_ok=True)
    g = torch.load(f) if os.path.exists(f) else {}; todo = [k for k in keys if k not in g]
    for k in todo: g[k] = [encoder_gradient(m, d[k][f'e{j}'], d[k]['y'][:-1].tolist())[0].half() for j, m in enumerate(full, 1)]
    if todo: torch.save(g, f'{f}.{os.getpid()}'); os.replace(f'{f}.{os.getpid()}', f)
    return g


def report(f):
    R = collections.defaultdict(dict)
    for r in map(json.loads, open(f)): R[r['config'], r['n']][r['spk'], r['clip']] = r
    base = next(v for k, v in R.items() if k[0] == 'base')
    print(f'{"":26}{"n":>4}  {"nll":>6} {"change":>7}  per speaker{"":20}  {"in memory":>9} {"not":>6}  {"top-1":>6} {"change":>6}')
    for (c, n), v in R.items():
        ks = sorted(v); s = lambda V, a, b, K=ks: sum(V[k][a] for k in K) / max(1, sum(V[k][b] for k in K))
        sp = sorted({k[0] for k in ks}); P = [[k for k in ks if k[0] == x] for x in sp]
        ch = lambda a, b: s(v, a, b) - s(base, a, b)
        # base has no memory: take the split into known and new pieces from this configuration's own memory
        known = sum(v[k]['nll_in'] - v[k]['b_in'] for k in ks) / max(1, sum(v[k]['n_in'] for k in ks)); new = sum((v[k]['nll'] - v[k]['nll_in']) - (v[k]['b'] - v[k]['b_in']) for k in ks) / max(1, sum(v[k]['len'] - v[k]['n_in'] for k in ks))
        print(f'{c:26}{n:>4}  {s(v, "nll", "len"):6.3f} {ch("nll", "len"):+7.3f}  ' + ' '.join(f'{s(v, "nll", "len", K) - s(base, "nll", "len", K):+.3f}' for K in P) + f'  {known:+9.3f} {new:+6.3f}  {100 * s(v, "ok", "len"):6.1f} {100 * ch("ok", "len"):+6.1f}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('kind'); ap.add_argument('spk'); ap.add_argument('configs'); ap.add_argument('--bg'); ap.add_argument('--n', default='70')
    ap.add_argument('--out', required=True); ap.add_argument('--shard', default='0/1'); ap.add_argument('--threads', type=int, default=2); a = ap.parse_args(); torch.set_num_threads(a.threads)
    from r6_memory_run import Lab
    from r6_memory_core import states
    C = json.load(open(a.configs)); spk = a.spk.split(','); i, n = map(int, a.shard.split('/')); lab = Lab(a.kind, (a.bg or a.spk).split(','), beam=1)
    done = {(r['spk'], r['config'], r['n']) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
    for s in spk[i::n]:
        lab.spk = s; d = load(a.kind, s); pool, test = split(d); base = {}

        @torch.no_grad()
        def score(k, words):
            r, t = d[k], collections.Counter(); y = r['y']; known = torch.tensor([int(v) in words for v in y])
            for j, (m, (dec, _)) in enumerate(zip(lab.full, lab.outs), 1):
                R = lab.aff[j - 1]; h = r[f'h{j}'] if R is None else states(m, r[f'e{j}'] + R(r[f'e{j}']), y[:-1].tolist())[0]
                lp = torch.log_softmax(dec(h), -1); q = -lp[torch.arange(len(y)), y] / 2
                t['nll'] += float(q.sum()); t['nll_in'] += float(q[known].sum()); t['ok'] += float((lp.argmax(1) == y).sum()) / 2
            t['len'], t['n_in'] = len(y), int(known.sum()); return t
        jobs = [('base', 0, {})] + [(c, int(m), q) for c, q in C.items() for m in a.n.split(',')]
        for name, m, c in jobs:
            if (s, name, m) in done and name != 'base': continue
            own = c.get('src', 'own') == 'own'; o = s if own else spk[(spk.index(s) + 1) % len(spk)]; D = d if own else load(a.kind, o)
            said = {d[k]['text'] for k in test}; mem = [k for k in (pool if own else split(D)[0]) if D[k]['text'] not in said][:m]
            G = grads(a.kind, o, lab.full, mem, D) if 'aff' in c else {}
            t0 = time.time(); lab.learn([dict(D[k], g=G.get(k)) for k in mem], c); words = {int(v) for k in mem for v in D[k]['y']}; rows = []
            for k in test:
                t = score(k, words)
                if name == 'base': base[k] = t; t0_, t = t, dict(t)
                else:
                    b = lab_base(lab, d[k], words, base[k]); t['b'], t['b_in'] = base[k]['nll'], b
                rows.append(dict(spk=s, config=name, n=m, clip=k, b=t.pop('b', t['nll']), b_in=t.pop('b_in', 0), **t))
            if (s, name, m) not in done:
                with open(a.out, 'a') as f: f.write(''.join(json.dumps(r) + '\n' for r in rows))
            print(s, name, m, f'nll {sum(r["nll"] for r in rows) / sum(r["len"] for r in rows):.3f}', f'{time.time() - t0:.0f} s', flush=True)


@torch.no_grad()
def lab_base(lab, r, words, _):
    """Untrained model's summed nll on the pieces that are in memory."""
    y = r['y']; known = torch.tensor([int(v) in words for v in y]); q = 0
    for j, m in enumerate(lab.full, 1):
        lp = torch.log_softmax(m.decoder.output_layer(r[f'h{j}']), -1); q += float(-lp[torch.arange(len(y)), y][known].sum()) / 2
    return q


if __name__ == '__main__':
    if sys.argv[1] == 'report': report(sys.argv[2])
    else: main()
