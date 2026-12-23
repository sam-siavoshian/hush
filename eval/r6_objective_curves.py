"""What a run looks like from inside, by teacher-forced loss on unseen test clips (far less noisy than word errors).
  curves: after every pass, the loss on training clips and on test clips; then averages made from the same run:
          running average (EMA), mean of the last passes, blends w0 + a (w - w0), and the mean of several seeds.
  grads:  for each pool clip, does a small training step on it lower the loss on the test clips? (cosine and dot product
          of its gradient with the mean test gradient at the original weights), next to its length and starting loss.
  python eval/r6_objective_curves.py curves --corpus cohort --spk S01,S02 --passes 5 --seeds 0,1 --part 0/4
  python eval/r6_objective_curves.py grads  --corpus cohort --spk S01 --n 100
Test clips are only measured on here; settings are chosen on tune speakers."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import r6_objective_lib as L


def losses(rec, data, tok):
    h = np.array([L.held_loss(m, data, tok) for m in rec.models()])   # model x clip x (attention, CTC)
    return np.round(h.mean(1), 4).tolist()


def mean_state(states):
    return {k: sum(s[k] for s in states) / len(states) for k in states[0]}


def blend(o, s, a):
    return {k: o[k] + a * (s[k] - o[k]) for k in s}


def curves(a, spk, seeds):
    out = f'{L.OUT}/{a.corpus}/curves_{spk}_n{a.n}_p{a.passes}.json'
    if os.path.exists(out): return
    rec = L.recognizer(); tok = L.A.Tokenizer(rec.token_list); models = rec.models()
    test, tr = L.clips(a.corpus, spk, 'test'), L.clips(a.corpus, spk, 'pool', a.n)
    orig = [L.state(m, L.pick_names(m, 'frontend+norms')) for m in models]
    r = dict(spk=spk, n=a.n, passes=a.passes, start=losses(rec, test, tok), start_train=losses(rec, tr, tok), seeds={}); final = []
    data = [(c, t) for _, c, t in tr]
    for sd in seeds:
        snaps = [[], []]
        f = L.fit(rec, data, epochs=a.passes, seed=sd, ema=0.98, on_pass=lambda g, ep: snaps[g[0]].append(L.state(models[g[0]], L.pick_names(models[g[0]], 'frontend+norms'))))
        def measure(sts, d=test):
            for m, s in zip(models, sts): L.put(m, s)
            return losses(rec, d, tok)
        q = dict(train_loss=f['loss'], by_pass=[measure(p) for p in zip(*snaps)], end_train=measure([s[-1] for s in snaps], tr), ema=measure(f['ema']))
        q['last2'] = measure([mean_state(s[-2:]) for s in snaps]); q['last3'] = measure([mean_state(s[-3:]) for s in snaps])
        for al in (0.5, 0.75, 1.25): q[f'blend{al}'] = measure([blend(o, s[-1], al) for o, s in zip(orig, snaps)])
        r['seeds'][sd] = q; final.append([s[-1] for s in snaps])
        for m, o in zip(models, orig): L.put(m, o)
    if len(final) > 1:
        r['mean_of_seeds'] = measure([mean_state(s) for s in zip(*final)])
        r['mean_of_seeds_blend1.25'] = measure([blend(o, mean_state(s), 1.25) for o, s in zip(orig, zip(*final))])
        for m, o in zip(models, orig): L.put(m, o)
    json.dump(r, open(out, 'w')); print(spk, 'done', flush=True)


def grads(a, spk):
    out = f'{L.OUT}/{a.corpus}/grads_{spk}_n{a.n}.json'
    if os.path.exists(out): return
    rec = L.recognizer(); tok = L.A.Tokenizer(rec.token_list); test, pool = L.clips(a.corpus, spk, 'test'), L.clips(a.corpus, spk, 'pool', a.n)
    r = dict(spk=spk, clips=[dict(name=k, frames=len(c), pieces=len(tok(t)), words=len(L.A.normalize_text(t).split()), text=t) for k, c, t in pool])
    for i, m in enumerate(rec.models()):
        p = dict(m.named_parameters()); names = L.pick_names(m, 'frontend+norms'); ps = [p[n] for n in names]
        fe = [n.startswith('encoder.frontend.') for n in names]
        for q in ps: q.requires_grad = True
        def g(c, t):
            x = L.A.to_input(c); ys = tok(t); e = L.encode(m, x); l = L.piece_loss(m, e, L.ctc_logp(m, e), ys, 0.1)
            return float(l), torch.autograd.grad(l, ps)
        half = [None, None]
        for j, (_, c, t) in enumerate(test):   # two halves: how well the test clips agree with each other is the ceiling
            _, gg = g(c, t); half[j % 2] = [x.clone() for x in gg] if half[j % 2] is None else [x + y for x, y in zip(half[j % 2], gg)]
        dot = lambda u, v: np.array([float((x * y).sum()) for x, y in zip(u, v)]); cos = lambda u, v: float(dot(u, v).sum() / np.sqrt(dot(u, u).sum() * dot(v, v).sum()))
        r[f'halves{i}'] = cos(*half); T = [x + y for x, y in zip(*half)]; nt = np.sqrt(dot(T, T).sum())
        for q, (_, c, t) in zip(r['clips'], pool):
            l, gg = g(c, t); d = dot(gg, T)
            q[f'loss{i}'] = round(l, 3); q[f'gnorm{i}'] = float(np.sqrt(dot(gg, gg).sum())); q[f'dot{i}'] = float(d.sum() / nt); q[f'dot_front{i}'] = float(d[fe].sum() / nt)
        for q in ps: q.requires_grad = False
    json.dump(r, open(out, 'w')); print(spk, 'done', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['curves', 'grads']); ap.add_argument('--corpus', default='cohort'); ap.add_argument('--spk', required=True)
    ap.add_argument('--n', type=int, default=20); ap.add_argument('--passes', type=int, default=5); ap.add_argument('--seeds', default='0,1'); ap.add_argument('--part', default='0/1')
    a = ap.parse_args(); torch.set_num_threads(1); i, k = map(int, a.part.split('/'))
    for s in a.spk.split(',')[i::k]:
        curves(a, s, [int(x) for x in a.seeds.split(',')]) if a.what == 'curves' else grads(a, s)
