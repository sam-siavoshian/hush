"""Does any new evidence pick a better sentence from today's list? No model is run here (needs eval/r6_lattice_verify.py and
eval/r6_lattice_phone.py). Weights are always chosen on other talks than the ones they are tested on (5 folds by talk).

    .venv/bin/python eval/r6_lattice_judge.py [--k 10]
1. each new number alone: today's score + w x number;  2. all together, few weights, minimising expected word errors."""
import sys, os, json, glob, argparse, pickle, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_lattice_lib import OUT, errs, Data
from eval.r6_lattice_phone import load_prons, phones
from eval.wc_lib import boot_diff

ap = argparse.ArgumentParser(); ap.add_argument('--k', type=int, default=10); ap.add_argument('--splits', default='AC'); ap.add_argument('--folds', type=int, default=5)
a = ap.parse_args() if __name__ == '__main__' else ap.parse_args([])
W0 = dict(d1=.45, d2=.45, c1=.05, c2=.05, lm=.3)
P = load_prons(); talk = {m['i']: m['talk'] for m in json.load(open('/home/user/data/ctx/meta.json'))}


def durations(clips):
    """Expected log frames of a word from its number of phonemes: least squares on the words of the first guesses."""
    x, y = [], []
    for c in clips:
        for w, (s, e) in zip(c['texts'][0].split(), c['spans'][0]): x.append(np.log(1 + len(phones(P, w)))); y.append(np.log(e - s + 1))
    A = np.c_[np.ones(len(x)), x]; b = np.linalg.lstsq(A, np.array(y), rcond=None)[0]; return b, np.std(np.array(y) - A @ b)


def features(c, dur):
    W, F = c['W'], c['F']; n = len(c['texts']); s = lambda k: np.array([v.sum() for v in W[k]]); f = {}
    two = lambda k: s(k + '1') + s(k + '2')
    f['words'] = np.array([len(t.split()) for t in c['texts']], float); f['pieces'] = c['npieces']
    f['lm'] = s('lm'); f['ctc'] = F['c1'] + F['c2']; f['dec1-dec2'] = s('d1') - s('d2'); f['both decoders (control)'] = s('d1') + s('d2')
    f['lower decoder per word'] = np.array([np.minimum(x, y).sum() for x, y in zip(W['d1'], W['d2'])])
    f['disagreement per word'] = -np.array([np.abs(x - y).sum() for x, y in zip(W['d1'], W['d2'])])
    f['worst word (decoders)'] = np.array([(x + y).min() for x, y in zip(W['d1'], W['d2'])])
    f['CTC fit, summed'] = two('fit'); f['CTC fit, worst word'] = np.array([(x + y).min() for x, y in zip(W['fit1'], W['fit2'])])
    f['own frames only'] = two('own'); f['own frames only, worst word'] = np.array([(x + y).min() for x, y in zip(W['own1'], W['own2'])])
    f['own frames hidden'] = two('blind'); f['what own frames add'] = two('d') - two('blind')
    f['no video (language prior)'] = two('null'); f['what the video adds'] = two('d') - two('null')
    f['two halves apart'] = F['half1'] + F['half2']
    b, sd = dur; f['word lengths'] = -np.array([sum(((np.log(e - st + 1) - b[0] - b[1] * np.log(1 + len(phones(P, w)))) / sd) ** 2 for w, (st, e) in zip(t.split(), sp)) for t, sp in zip(c['texts'], c['spans'])])
    f['frames without a word'] = -np.array([np.log1p([sp[0][0]] + [q[0] - p[1] - 1 for p, q in zip(sp, sp[1:])] + [c['T'] - 1 - sp[-1][1]]).sum() for sp in c['spans']])
    for k, v in c['phone'].items(): f['phoneme reader ' + k] = v
    f['_base'] = W0['d1'] * s('d1') + W0['d2'] * s('d2') + W0['lm'] * f['lm'] + W0['c1'] * F['c1'] + W0['c2'] * F['c2']
    return {k: np.asarray(v, float) for k, v in f.items()}


def load(splits, k):
    from eval.r6_lattice_lib import spm
    ph = {os.path.basename(p)[6:-4]: pickle.load(open(p, 'rb')) for p in glob.glob(f'{OUT}/phone_*.pkl')}; C = []
    for s in splits:
        V = pickle.load(open(f'{OUT}/ver_{s}.pkl', 'rb'))
        for c in Data(s, enc=False).clips:
            if c['i'] not in V: continue
            v = V[c['i']]; ix = {h['text']: n for n, h in enumerate(c['hyps'][:20])}; pos = [ix[t] for t in v['texts']]; m = sum(p < k for p in pos)
            q = dict(i=c['i'], split=s, ref=c['ref'], texts=v['texts'][:m], spans=v['spans'][:m], T=v['T'], F={x: y[:m] for x, y in v['F'].items()}, W={x: y[:m] for x, y in v['W'].items()},
                     phone={t: d[c['i']][pos[:m]] for t, d in ph.items() if c['i'] in d}, npieces=np.array([len(c['hyps'][p]['toks']) for p in pos[:m]], float))
            q['err'] = np.array([errs(t, c['ref']) for t in q['texts']], float); q['n'] = len(c['ref'].split()); q['fold'] = int(hashlib.md5(talk[c['i']].encode()).hexdigest(), 16) % a.folds; C.append(q)
    return C


def main():
    C = load(a.splits, a.k); n = np.array([c['n'] for c in C], float); base = np.array([c['err'][0] for c in C]); best = np.array([c['err'].min() for c in C])
    print(f'{len(C)} clips of {a.splits}, first {a.k} sentences: today {100 * base.sum() / n.sum():.2f}% of words wrong, best possible pick {100 * best.sum() / n.sum():.2f}%')
    for c in C: c['f'] = None
    durs = {f: durations([c for c in C if c['fold'] != f]) for f in range(a.folds)}
    for c in C: c['f'] = features(c, durs[c['fold']])
    names = [k for k in C[0]['f'] if k != '_base']; sel = {s: np.array([c['split'] == s for c in C]) for s in a.splits}
    def rep(name, e, extra=''):
        d = boot_diff(e, base, n); parts = '  '.join(f'{s} {100 * e[m].sum() / n[m].sum():.2f} ({100 * (e - base)[m].sum() / n[m].sum():+.2f})' for s, m in sel.items())
        print(f'  {name:34s} {parts}  all {100 * (e - base).sum() / n.sum():+.2f} [{d[0]:+.2f}, {d[1]:+.2f}]  better/worse {int((e < base).sum())}/{int((e > base).sum())}  {extra}')
    rep('today, exact scores in one batch', np.array([c['err'][int(np.argmax(c['f']['_base']))] for c in C]))
    print('-- 1. one new number at a time: today + w x number (w from the other talks) --')
    scale = {k: np.mean([np.std(c['f']['_base']) for c in C]) / max(np.mean([np.std(c['f'][k]) for c in C]), 1e-9) for k in names}
    G = [-2, -1.4, -1, -.7, -.5, -.35, -.25, -.15, -.07, 0, .07, .15, .25, .35, .5, .7, 1, 1.4, 2]
    for k in names:
        E = np.array([[c['err'][int(np.argmax(c['f']['_base'] + w * scale[k] * c['f'][k]))] for c in C] for w in G]); e = np.zeros(len(C)); ws = []
        for f in range(a.folds):
            tr = np.array([c['fold'] != f for c in C]); j = min(range(len(G)), key=lambda j: (E[j][tr].sum(), abs(G[j]))); e[~tr] = E[j][~tr]; ws.append(G[j])
        rep(k, e, f'w={ws}; best weight for all clips in hindsight {100 * (E.sum(1).min() - base.sum()) / n.sum():+.2f}')
        # does it know which of two sentences is right? truth-in-list clips, best against first
    print('-- 2. together: weights for today\'s five scores and the new numbers, minimising expected word errors --')
    sets = {"today's five scores and word count": ['_d1', '_d2', '_c1', '_c2', 'lm', 'words'],
            'the same + new numbers from the present models': ['_d1', '_d2', '_c1', '_c2', 'lm', 'words', 'CTC fit, worst word', 'own frames only', 'own frames hidden', 'no video (language prior)', 'two halves apart', 'word lengths', 'frames without a word', 'disagreement per word'],
            'today + phoneme readers': ['words'] + [k for k in names if k.startswith('phoneme')],
            'everything': None}
    for c in C:
        for k in ('d1', 'd2'): c['f']['_' + k] = np.array([v.sum() for v in c['W'][k]], float)
        for k in ('c1', 'c2'): c['f']['_' + k] = c['F'][k].astype(float)
    sets['everything'] = sets['the same + new numbers from the present models'] + [k for k in names if k.startswith('phoneme')]
    from scipy.optimize import minimize
    for name, ks in sets.items():
        sc = {k: np.sqrt(np.mean(np.concatenate([(c['f'][k] - c['f'][k].mean()) ** 2 for c in C]))) + 1e-9 for k in ks}
        for c in C: c['M'] = np.stack([(c['f'][k] - c['f'][k].mean()) / sc[k] for k in ks], 1)
        def fit(tr, lam):
            def obj(w):
                L = 0; g = np.zeros_like(w)
                for c in tr:
                    z = c['f']['_base'] + c['M'] @ w; p = np.exp(z - z.max()); p /= p.sum(); m = p @ c['err']; L += m; g += (p * (c['err'] - m)) @ c['M']
                return L / len(tr) + lam * w @ w, g / len(tr) + 2 * lam * w
            return minimize(obj, np.zeros(len(ks)), jac=True, method='L-BFGS-B', options=dict(maxiter=100)).x
        pick = lambda c, w: c['err'][int(np.argmax(c['f']['_base'] + c['M'] @ w))]
        LAM = (0.003, 0.01, 0.03, 0.1, 0.3); e = np.zeros(len(C)); used = []
        for f in range(a.folds):
            tr = [c for c in C if c['fold'] != f]; inner = {l: 0 for l in LAM}      # strength chosen by a second split inside the training talks
            for g in range(a.folds):
                if g == f: continue
                for l in LAM:
                    w = fit([c for c in tr if c['fold'] != g], l); inner[l] += sum(pick(c, w) for c in tr if c['fold'] == g)
            l = min(LAM, key=lambda l: (inner[l], -l)); w = fit(tr, l); used.append(l)
            for x, c in enumerate(C):
                if c['fold'] == f: e[x] = pick(c, w)
        rep(name, e, f'strength {used}')


if __name__ == '__main__': main()
