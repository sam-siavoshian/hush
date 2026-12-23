"""Word error rate with the memory: beam search as in the app (two models, beam 20, 8-bit) from cached encoder outputs.
  python eval/r6_memory_run.py grid s10,s11 configs.json --n 5,20,50 --out FILE.jsonl [--shard 0/4] [--tests 30]
configs.json: {name: {"h": {k,temp,lam,gate,width,dim}, "e": {...}, "out": {lam,scale,dim}, "ctc": {...}, "aff": {lam,scale,dim}, "src": "own|other",
"bias": true (the app's word list, filled with the words of the memory sentences), "hold": ["RED"] (no memory sentence contains these words)}}
"base" (no memory) is always run once. Resumable: what is in FILE is skipped.
"""
import sys, os, argparse, json, time, copy, types, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from r6_memory_lib import *
from r6_memory_core import Ridge, output_residual, encoder_gradient


class Lab:
    def __init__(self, kind, bg, beam=20, lm=0.3):
        from hush.recognizer import _quantize
        self.kind, self.bg, self.w, self.spk = kind, bg, {}, None
        self.rec = recognizer(quantize=False, beam=beam); self.full = []
        self.rec.cfg['lm_weight'] = lm   # used when set_vocabulary below builds the beam search
        for m in self.rec.models():
            m.encoder = torch.nn.Identity(); gc.collect()
            self.full.append(types.SimpleNamespace(decoder=copy.deepcopy(m.decoder), ctc=copy.deepcopy(m.ctc), sos=m.sos, eos=m.eos))
            _quantize(m.decoder)
        self.outs = [wrap(m) for m in self.rec.models()]
        self.rec.quantize = True; self.rec.set_vocabulary([]); self.words = []

    def white(self, part, j, dim):
        bg = [s for s in self.bg if s != self.spk]
        if not dim: return None, None   # the states as they are
        k = (part, j, dim, *bg)
        if k not in self.w:
            f = f'{DATA}/{self.kind}_white_{part}{j}_{dim}_{"-".join(bg)}.pt'
            if not os.path.exists(f): torch.save(whitening(self.kind, bg, part, j, dim), f + str(os.getpid())); os.replace(f + str(os.getpid()), f)
            self.w[k] = torch.load(f)
        return self.w[k]

    def clear(self):
        self.aff = [None, None]
        for o in self.outs:
            for x in o: x.store = x.add = None

    def learn(self, clips, c, passes=1):
        """Build the memory c from clips [{text, y, e1, e2, h1, ...}]. -> seconds per sentence"""
        self.clear(); t0 = time.time(); words = sorted({w for r in clips for w in r['text'].split()}) if c.get('bias') else []
        if words != self.words: self.rec.set_vocabulary(words); self.words = words
        for j, (m, (dec, ctc)) in enumerate(zip(self.full, self.outs), 1):
            H, E = [r[f'h{j}'] for r in clips], [r[f'e{j}'] for r in clips]; A = [r[f'a{j}'] for r in clips]; Y = [r['y'] for r in clips]
            if 'sgd' in c: self.aff[j - 1] = descend(m, E, Y, *self.white('e', j, c['sgd']['dim']), **{k: v for k, v in c['sgd'].items() if k != 'dim'})
            if 'aff' in c:
                q = c['aff']; R = Ridge(*self.white('e', j, q['dim']), 768, q['lam'])
                for r, e, y in zip(clips, E, Y): R.update(e, r['g'][j - 1].float() if r.get('g') else encoder_gradient(m, e, y[:-1].tolist())[0])
                # step size: the correction is `scale` times the size of the encoder output, on average over what was stored
                X = torch.cat(E); R.scale = q['scale'] * float(X.norm(dim=1).mean() / R(X).norm(dim=1).mean().clamp_min(1e-9))
                R.scale *= len(clips) / (len(clips) + q.get('n0', 0))   # n0: smaller steps while few sentences are known
                self.aff[j - 1] = R
                if 'h' in c or 'e' in c or 'out' in c or 'ctc' in c:
                    E = [e + R(e) for e in E]; S = [states(m, e, y[:-1].tolist()) for e, y in zip(E, Y)]; H, A = [s[0] for s in S], [s[2] for s in S]
            for key, out, X, V, lin in (('out', dec, H, Y, m.decoder.output_layer), ('ctc', ctc, E, A, m.ctc.ctc_lo)):
                if key in c:
                    q = c[key]; R = Ridge(*self.white('h' if key == 'out' else 'e', j, q['dim']), out_dim(lin), q['lam'], q['scale'] * len(clips) / (len(clips) + q.get('n0', 0)))
                    with torch.no_grad():
                        for x, v in zip(X, V): R.update(x, output_residual(torch.log_softmax(lin(x), -1), v))
                    out.add = R
            for key, out, X, V in (('h', dec, H, Y), ('e', ctc, E, A)):
                if key in c:
                    q = c[key]; out.store = Store(768, *self.white(key, j, q['dim'])); out.store.add(torch.cat(X), torch.cat(V))
                    out.k, out.temp, out.lam, out.gate, out.width = q['k'], q['temp'], q['lam'], q['gate'], q['width']
        return (time.time() - t0) / max(1, len(clips))

    @torch.no_grad()
    def read(self, r, nbest=1):
        e = tuple(x + R(x) if R is not None else x for x, R in zip((r['e1'], r['e2']), self.aff))
        return self.rec.decode(e, nbest=nbest)


def descend(m, E, Y, mean, proj, lr=1e-3, epochs=3):
    """Not closed form: the same affine correction trained by a few passes of gradient descent on the kept encoder outputs.
    Shows how much any correction after the encoder can learn."""
    from r6_memory_core import encoder_gradient
    W = torch.zeros(proj.shape[1] + 1, 768, requires_grad=True); opt = torch.optim.Adam([W], lr=lr); rng = np.random.default_rng(0)
    f = lambda e: torch.cat([(e - mean) @ proj, torch.ones(len(e), 1)], -1)
    steps = epochs * len(E); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 1 - t / steps)
    for _ in range(epochs):
        for i in rng.permutation(len(E)):
            x = f(E[i]); g = -encoder_gradient(m, E[i] + (x @ W).detach(), Y[i][:-1].tolist())[0]
            W.grad = x.T @ g / len(Y[i]); opt.step(); sched.step()
    W = W.detach(); return lambda e: f(e) @ W


def out_dim(lin): return lin.weight.shape[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('kind'); ap.add_argument('spk'); ap.add_argument('configs'); ap.add_argument('--bg', required=True, help='background speakers for the whitening; the speaker being tested is always left out')
    ap.add_argument('--n', default='50'); ap.add_argument('--out', required=True); ap.add_argument('--shard', default='0/1'); ap.add_argument('--tests', type=int, default=999)
    ap.add_argument('--lm', type=float, default=0.3, help='language-model weight. 0.3 was the app\'s when this study ran; with another, "base" is stored as lm<weight> and the others as <name>_lm<weight>')
    a = ap.parse_args(); torch.set_num_threads(1)
    C = json.load(open(a.configs)); spk = a.spk.split(','); i, n = map(int, a.shard.split('/'))
    done = {(r['spk'], r['config'], r['n'], r['clip']) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
    lab = Lab(a.kind, a.bg.split(','), lm=a.lm)
    for s in spk[i::n]:
        lab.spk = s; d = load(a.kind, s); pool, test = split(d); test = test[:a.tests]
        jobs = [('base', 0, {})] + [(name, int(m), c) for name, c in C.items() for m in a.n.split(',')]
        if a.lm != 0.3: jobs = [(f'lm{a.lm:g}' if name == 'base' else f'{name}_lm{a.lm:g}', m, c) for name, m, c in jobs]
        for name, m, c in jobs:
            todo = [k for k in test if (s, name, m, k) not in done]
            if not todo: continue
            src = d if c.get('src', 'own') == 'own' else load(a.kind, spk[(spk.index(s) + 1) % len(spk)])
            said = {d[k]['text'] for k in test}; mem = [k for k in (pool if src is d else split(src)[0]) if src[k]['text'] not in said and not set(src[k]['text'].split()) & set(c.get('hold', []))]
            sec = lab.learn([src[k] for k in mem[:m]], c); t = time.time(); rows = []
            for k in todo:
                h = (lab.read(d[k]) or [dict(text='')])[0]['text']
                rows.append(dict(spk=s, config=name, n=m, clip=k, ref=d[k]['text'], hyp=h, err=errors(d[k]['text'], h), words=len(d[k]['text'].split())))
            with open(a.out, 'a') as f: f.write(''.join(json.dumps(r) + '\n' for r in rows))
            print(s, name, m, f'WER {100 * sum(r["err"] for r in rows) / sum(r["words"] for r in rows):.1f}', f'learn {sec * 1000:.0f} ms/sentence, read {(time.time() - t) / len(rows):.2f} s', flush=True)


if __name__ == '__main__': main()
