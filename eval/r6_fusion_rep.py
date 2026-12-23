"""Re-ranking and tables from saved scores (no model): helper functions and, on split A, the choice of weights.
  python eval/r6_fusion_rep.py tune        weights and gate of the re-ranking arms on split A
  python eval/r6_fusion_rep.py runs A b    every fusion run of a split, alone and re-ranked, against re-ranking of the plain list"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.wc_lib import edits, boot_diff
R = '/home/user/data/r6/fusion'
_ed = {}

def err(text, ref):
    k = (text, ref); v = _ed.get(k)
    if v is None: v = _ed[k] = edits(text.split(), ref.split())
    return v

def load(split):
    if len(split) > 1: return [c for s in split for c in load(s)]
    sc = {}
    p = f'{R}/score_{split}.jsonl'
    if os.path.exists(p): sc = {x['i']: x['lp'] for x in map(json.loads, open(p))}
    out = []
    for x in map(json.loads, open(f'{R}/base_{split}.jsonl')):
        if sc and x['i'] not in sc: continue
        n = x['nbest'][:50]
        out.append(dict(i=x['i'], ref=x['ref'], s=np.array([h['am'] for h in n]), v=np.array([h['v'] for h in n]), nw=np.array([len(h['text'].split()) for h in n]),
                        e=np.array([err(h['text'], x['ref']) for h in n]), text=[h['text'] for h in n], lp={k: np.array(v) for k, v in sc.get(x['i'], {}).items()}))
    return out

def evidence(scores, gains):
    """log of the average, over hypotheses weighted by what the lips say, of P(words | context) / P(words | neutral text):
    how much better the context predicts this sentence than a text that has nothing to do with it."""
    s, g = np.asarray(scores, float), np.asarray(gains, float)
    return float(np.logaddexp.reduce(s + g) - np.logaddexp.reduce(s))

def wsum(c, wc=0.7, wp=-0.5, we=1.0, ww=0.0, arm='b', plain='n', top=10, gate=None, interp=False):
    """score of the first `top` sentences with the context's term; the plain order where there is no context"""
    s = c['s'][:top]
    if arm not in c['lp'] or len(s) < 2: return s
    a, b = (c['lp'][k][:top] @ np.array([1.0, we]) for k in (arm, plain))
    g = 1.0
    if gate:
        g = 1 / (1 + np.exp(-gate[1] * (evidence(s, a - b) - gate[0])))
    return s + wc * (g * a + (1 - g) * b if interp else a) + wp * b + ww * c["nw"][:top] if interp else s + g * (wc * a + wp * b + ww * c["nw"][:top])

def errors(cl, **kw):
    return np.array([c['e'][int(np.argmax(wsum(c, **kw)))] for c in cl], float)

def words(cl): return np.array([len(c['ref'].split()) for c in cl], float)

def load_run(split, name):
    if len(split) > 1: return {i: x for s in split for i, x in load_run(s, name).items()}
    return {x['i']: x for x in map(json.loads, open(f'{R}/run_{split}_{name}.jsonl'))}

def run_errors(cl, run, wc=None, wp=None, we=1.0, ww=0.0, lmd=0.0):
    """errors of a fusion run; with wc, wp: its finished sentences re-ranked with these weights (lmd: change of the built-in model's weight)"""
    out = []
    for c in cl:
        h = run[c['i']]['nbest']
        if run[c['i']]['g'] is None: out.append(c['e'][0]); continue      # no context: the plain search
        if not h: out.append(len(c['ref'].split())); continue
        if wc is None or 'a' not in h[0]: k = 0
        else: k = int(np.argmax([x['am'] + lmd * x['v'][2] + wc * (x['a'] + we * x['ea']) + wp * (x['b'] + we * x['eb']) + ww * len(x['text'].split()) for x in h]))
        out.append(err(h[k]['text'], c['ref']))
    return np.array(out, float)

def oracle(cl, run=None, top=10):
    return 100 * sum(min([err(h['text'], c['ref']) for h in run[c['i']]['nbest'][:top]] or [99]) if run else c['e'][:top].min() for c in cl) / words(cl).sum()

def row(name, e, base, w):
    lo, hi = boot_diff(e, base, w); d = e - base
    return f'{name:58s} {100 * e.sum() / w.sum():6.2f} {100 * d.sum() / w.sum():+6.2f} [{lo:+.2f}, {hi:+.2f}] {int((d < 0).sum())}/{int((d > 0).sum())}'

if __name__ == '__main__':
    if sys.argv[1] == 'tune':
        cl = load(sys.argv[2] if len(sys.argv) > 2 else 'A'); w = words(cl); base = np.array([c['e'][0] for c in cl], float); W = lambda e: 100 * e.sum() / w.sum()
        print(len(cl), 'clips; plain', round(W(base), 2), 'oracle 10/50', [round(oracle(cl, top=t), 2) for t in (10, 50)])
        for plain in ('e', 'n'):
            for top in (10, 50):
                g = {(wc, wp, we, ww): [W(errors(cl, wc=wc, wp=wp, we=we, ww=ww, plain=plain, top=top, arm=a)) for a in ('b', 'c0', 'x')]
                     for wc in (.3, .5, .7, 1.0) for wp in (0, -.15, -.3, -.4, -.5, -.7, -1) for we in (0, 1) for ww in (0, .5) if -wp <= wc}
                best = sorted(g, key=lambda k: g[k][0])[:4]; mix = sorted(g, key=lambda k: g[k][0] + g[k][1])[:3]
                print(plain, top, 'app weights', np.round(g[(.7, -.5, 1, 0)], 2), '| best b', [(k, np.round(g[k], 2).tolist()) for k in best], '| best b+c0', [(k, np.round(g[k], 2).tolist()) for k in mix])
            for arm in ('b', 'c0', 'x'):
                ev = [evidence(c['s'][:10], (c['lp'][arm][:10] - c['lp'][plain][:10]) @ np.ones(2)) for c in cl if arm in c['lp']]
                pw = [evidence(c['s'][:10], (c['lp'][arm][:10] - c['lp'][plain][:10]) @ np.ones(2)) / c['nw'][0] for c in cl if arm in c['lp'] and c['nw'][0]]
                print('  evidence', plain, arm, np.percentile(ev, [5, 10, 25, 50, 75, 90]).round(1), 'per word', np.percentile(pw, [5, 10, 25, 50, 75, 90]).round(2))
        for gate in [(t, s) for t in (0, 1, 2, 3, 4) for s in (.5, 1, 2)]:
            print('gate', gate, [round(W(errors(cl, plain='n', gate=gate, arm=a)), 2) for a in ('b', 'c0', 'x')])
    else:
        split, arm = sys.argv[2], sys.argv[3]; cl = load(split)
        runs = {os.path.basename(f)[len(f'run_{split}_'):-6]: None for f in sorted(glob.glob(f'{R}/run_{split}_*.jsonl'))}
        for n in list(runs): runs[n] = load_run(split, n)
        ids = {c['i'] for c in cl}
        for r in runs.values():
            if len(r) >= 20: ids &= set(r)
        cl = [c for c in cl if c['i'] in ids]; w = words(cl); base = np.array([c['e'][0] for c in cl], float)
        print(len(cl), 'clips', int(w.sum()), 'words; plain', round(100 * base.sum() / w.sum(), 2), 'oracle10', round(oracle(cl), 2))
        rr = {}
        for a in ('b', 'c0', 'x'):
            rr[a] = errors(cl, arm=a, plain='e'); print(row(f'rerank 10 (app) {a}', rr[a], base, w)); print(row(f'rerank 50 (app weights) {a}', errors(cl, arm=a, plain='e', top=50), base, w))
        for n, r in runs.items():
            if len(r) < 20: continue
            e = run_errors(cl, r); s = np.mean([r[c['i']]['sec'] for c in cl]); tk = np.mean([r[c['i']]['tk'] for c in cl])
            print(row(n, e, base, w), f'oracle10 {oracle(cl, r):.2f}  LLM {s:.2f} s {tk:.0f} tokens')
