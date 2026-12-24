"""Test S of docs/research/r7_idea_together.md: can a reader's gain from a speaker's extra effort be predicted from takes in which nobody made any?
  python eval/r7_together_slope.py read [--per 16 --procs 4]      # Lombard Grid (Zenodo 3736465, CC BY 4.0): movement and evidence per clip, resumable
  python eval/r7_together_slope.py test
  python eval/r7_together_slope.py read --skip 16 ; python eval/r7_together_slope.py again     # 16 other sentences of each person, everything else frozen"""
import argparse, glob, json, os, random, subprocess, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
D = '/home/user/data/lombard'; OUT = '/home/user/data/together'
SLOTS = [dict(b='bin', l='lay', p='place', s='set'), dict(b='blue', g='green', r='red', w='white'), dict(a='at', b='by', i='in', w='with'), {c: c for c in 'abcdefghijklmnopqrstuvxyz'},
         dict(zip('z123456789', 'zero one two three four five six seven eight nine'.split())), dict(a='again', n='now', p='please', s='soon')]
F = ['opening, mean', 'opening, spread', 'width, spread', 'speed', 'duration']; READERS = ['Hush 1', 'Hush 2', 'FLARE']


def plan(per, skip=0):
    z = zipfile.ZipFile(f'{D}/lombardgrid_json.zip'); out = []
    for n in sorted(z.namelist()):
        if not n.endswith('.json'): continue
        ok = {}
        for x in json.loads(z.read(n)):
            if x['STATUS'] == 'CORRECT': ok.setdefault(x['UTTERANCE'], set()).add(x['COND'])
        s = os.path.basename(n)[:-5]; u = sorted(k for k, c in ok.items() if c >= {'p', 'l'} and 'w' != k[3]); random.Random(s).shuffle(u); out += [[f'{s}_{c}_{k}' for c in 'pl'] for k in u[skip:skip + per]]
    random.Random(1).shuffle(out); return [c for p in out for c in p]


def read(per, procs, part, skip=0):
    if part < 0: sys.exit(max(p.wait() for p in [subprocess.Popen([sys.executable, *sys.argv, '--part', str(i)]) for i in range(procs)]))
    import torch; torch.set_num_threads(1)
    from eval.r6_flare_lib import DATA, track
    from eval.selfadapt_lib import _mmap_load
    from hush.ensemble import SECOND_MODEL
    from hush.flare_vote import FlareVoter, HushScores
    from hush.recognizer import Recognizer
    from hush.roi import mouth_crops
    _mmap_load(); r = Recognizer(beam=5, lm_weight=0.0, second_model=SECOND_MODEL); v = FlareVoter(f'{DATA}/large/flare16.pt'); judge = HushScores(r); os.makedirs(OUT, exist_ok=True)
    z, al = zipfile.ZipFile(f'{D}/lombardgrid_front.zip'), zipfile.ZipFile(f'{D}/lombardgrid_alignment.zip'); names = {os.path.basename(n)[:-4]: n for n in z.namelist() if n.endswith('.mov')}
    for c in plan(per, skip)[part::procs]:
        out = f'{OUT}/{c}.json'
        if os.path.exists(out) or c not in names: continue
        tmp = f'{OUT}/{c}.mov'; open(tmp, 'wb').write(z.read(names[c]))
        try: g, l = track(tmp)
        except IndexError: g = l = [None]          # one video OpenCV cannot open: left out, and its partner with it
        os.remove(tmp)
        ph = json.loads(al.read(f'lombardgrid/alignment/{c}.json'))[c]; ph = [p for p in ph if not p['phone'].startswith('SIL')]; a, b = ph[0]['offset'], ph[-1]['offset'] + ph[-1]['duration']
        if sum(x is None for x in l) > .1 * len(l): json.dump(None, open(out, 'w')); continue
        from hush.roi import interpolate
        L = np.stack(interpolate(list(l))).astype(float); size = np.linalg.norm(L[:, 36:42].mean(1) - L[:, 42:48].mean(1), axis=1).mean()
        op, wi = np.linalg.norm(L[:, 62] - L[:, 66], axis=1) / size, np.linalg.norm(L[:, 48] - L[:, 54], axis=1) / size; k = slice(int(a * 25), int(np.ceil(b * 25)) + 1); op, wi = op[k], wi[k]
        f = [op.mean(), op.std(), wi.std(), np.abs(np.diff(op)).mean() + np.abs(np.diff(wi)).mean(), b - a]
        x = mouth_crops(g, l); w = c.split('_')[2]; true = [s[q] for s, q in zip(SLOTS, w)]; opts = [(j, q) for j, s in enumerate(SLOTS) for q in s if q != w[j]]
        texts = [' '.join(true)] + [' '.join(true[:j] + [SLOTS[j][q]] + true[j + 1:]) for j, q in opts]; ev = []
        with torch.no_grad():
            e = r.encode(x); s = judge(e, [t.upper() for t in texts]); fl = v.model.encode(v.model.normalize(x), None); sf = v.model.score(fl, texts)[0]
        for lp in ([.9 * h['scores']['decoder'] + .1 * h['scores']['ctc'] for h in s], [.9 * h['scores']['decoder2'] + .1 * h['scores']['ctc2'] for h in s], list(map(float, sf))):
            ev.append([float(lp[0] - np.logaddexp.reduce([lp[0]] + [y for y, (i, _) in zip(lp[1:], opts) if i == j])) for j in range(6)])
        json.dump(dict(f=[float(q) for q in f], ev=ev), open(out + '.t', 'w')); os.replace(out + '.t', out)


def load(skip=0):
    R = []; want = set(plan(16, skip))
    for f in sorted(glob.glob(OUT + '/s*_*_*.json')):
        if os.path.basename(f)[:-5] not in want: continue
        d = json.load(open(f)); s, c, w = os.path.basename(f)[:-5].split('_')
        if d: R.append((s, c, w, d['f'], np.mean(d['ev'], 1), np.array(d['ev'])))
    k = {}; [k.setdefault((s, w), {}).__setitem__(c, i) for i, (s, c, w, *_) in enumerate(R)]; pairs = [(v['p'], v['l']) for v in k.values() if len(v) == 2]
    use = sorted(i for p in pairs for i in p); at = {i: j for j, i in enumerate(use)}; R = [R[i] for i in use]
    return np.array([r[0] for r in R]), np.array([r[1] for r in R]), [r[2] for r in R], np.array([r[3] for r in R], float), np.stack([r[4] for r in R]), [(at[a], at[b]) for a, b in pairs]


def slope(X, Y, W, who):
    """Regression of evidence Y on movement X within person, the words' own effects taken out of both. Movement in units of its spread within person."""
    keys = sorted({(j, c) for w in W for j, c in enumerate(w)}); Z = np.array([[w[j] == c for j, c in keys] for w in W], float)
    P = np.array([[s == t for t in sorted(set(who))] for s in who], float); N = np.hstack([P, Z]); res = lambda A: A - N @ np.linalg.lstsq(N, A, rcond=1e-8)[0]
    x, y = res(X), res(Y); return np.linalg.solve(x.T @ x + 1e-2 * len(x) * np.diag(x.var(0)), x.T @ y), x.std(0), y.std(0)


def test():
    who, c, W, X, Y, pairs = load(); Y = np.hstack([Y, Y.mean(1, keepdims=True)]); S = sorted(set(who)); q = c == 'p'; print(len(S), 'people,', len(pairs), 'pairs')
    dX = np.array([np.mean([X[b] - X[a] for a, b in pairs if who[a] == s], 0) for s in S]); dY = np.array([np.mean([Y[b] - Y[a] for a, b in pairs if who[a] == s], 0) for s in S])
    base = np.array([Y[q & (who == s)].mean(0) for s in S]); pred, room = np.zeros_like(dY), np.zeros_like(dY); T = dY.copy()
    for i, s in enumerate(S):
        o = q & (who != s); B, sx, sy = slope(X[o], Y[o], [w for w, k in zip(W, o) if k], who[o]); pred[i] = dX[i] @ B; k = np.arange(len(S)) != i
        for r in range(Y.shape[1]): A = np.c_[np.ones(k.sum()), base[k, r]]; room[i, r] = np.array([1, base[i, r]]) @ np.linalg.lstsq(A, dY[k, r], rcond=None)[0]
    rng = np.random.default_rng(0); I = rng.integers(0, len(S), (4000, len(S))); cor = lambda a, b: np.corrcoef(a, b)[0, 1]; ci = lambda f: '%+.2f (%+.2f to %+.2f)' % (f(np.arange(len(S))), *np.percentile([f(i) for i in I], [2.5, 97.5]))
    B, sx, sy = slope(X[q], Y[q], [w for w, k in zip(W, q) if k], who[q])
    print('change of movement under noise, in units of its spread within a person when quiet:', ', '.join(f'{n} {v:+.2f}' for n, v in zip(F, dX.mean(0) / sx)))
    print('slope: evidence per such unit, mean of the readers:', ', '.join(f'{n} {v:+.3f}' for n, v in zip(F, B[:, -1] * sx)))
    for r, n in enumerate(READERS + ['MEAN OF THE THREE (counts)']):
        print(f'{n:28s} quiet {base[:, r].mean():+.3f}; change under noise {ci(lambda i: dY[i, r].mean())}, predicted {ci(lambda i: pred[i, r].mean())}; over people, correlation of predicted and true '
              f'{ci(lambda i: cor(pred[i, r], dY[i, r]))}; of "room to improve" and true {ci(lambda i: cor(room[i, r], dY[i, r]))}; squared error: slope {np.mean((pred[:, r] - dY[:, r]) ** 2):.4f}, no change {np.mean(dY[:, r] ** 2):.4f}, mean of others {np.mean((dY[:, r] - (dY[:, r].sum() - dY[:, r]) / (len(S) - 1)) ** 2):.4f}')
    # how repeatable is a person's true change at all? (split half over sentences): a ceiling for any prediction
    h = [[], []]
    for s in S:
        p = [(a, b) for a, b in pairs if who[a] == s]; [h[j].append(np.mean([Y[b, -1] - Y[a, -1] for a, b in p[j::2]])) for j in (0, 1)]
    r = cor(*map(np.array, h)); print(f'repeatability of the true change between two halves of the sentences {r:+.2f}, for all sentences {2 * r / (1 + r):+.2f}')
    g = [(np.sign(pred[i, a] - pred[i, b]) == np.sign(dY[i, a] - dY[i, b])) for i in range(len(S)) for a, b in ((0, 1), (0, 2), (1, 2))]; print(f'sign of the change of the gap between two readers predicted: {np.mean(g):.0%} of {len(g)}')



def again():
    """The slope from the first sentences (quiet clips of the other people), used unchanged on sentences nobody has looked at."""
    who, c, W, X, Y, _ = load(); who2, _, _, X2, Y2, pairs = load(16); S = sorted(set(who2)); y, q = Y.mean(1), c == 'p'; y2 = Y2.mean(1)
    dX = np.array([np.mean([X2[b] - X2[a] for a, b in pairs if who2[a] == s], 0) for s in S]); dy = np.array([np.mean([y2[b] - y2[a] for a, b in pairs if who2[a] == s]) for s in S]); pred, sd = [], X[q].std(0)
    for i, s in enumerate(S): o = q & (who != s); B, _, _ = slope(X[o], y[o][:, None], [w for w, k in zip(W, o) if k], who[o]); pred.append(float(dX[i] @ B[:, 0]))
    pred = np.array(pred); amount = (dX / sd).sum(1); rng = np.random.default_rng(0); I = rng.integers(0, len(S), (5000, len(S))); cor = lambda a, b: np.corrcoef(a, b)[0, 1]
    show = lambda n, f: print(n, '%+.3f (%+.3f to %+.3f)' % (f(np.arange(len(S))), *np.percentile([f(i) for i in I], [2.5, 97.5]))); print(len(S), 'people,', len(pairs), 'new pairs')
    show('true change of evidence', lambda i: dy[i].mean()); show('predicted', lambda i: pred[i].mean()); show('correlation over people, predicted and true (counts)', lambda i: cor(pred[i], dy[i]))
    show('the same with nothing but the amount of extra movement', lambda i: cor(amount[i], dy[i])); w1, _, _, _, Y1, p1 = load(); y1 = Y1.mean(1); d1 = np.array([np.mean([y1[b] - y1[a] for a, b in p1 if w1[a] == s]) for s in S])
    show('true change on the first and on the new sentences (what can be predicted at all)', lambda i: cor(d1[i], dy[i])); print('squared error: slope %.4f, no change %.4f, mean of others %.4f' % (np.mean((pred - dy) ** 2), np.mean(dy ** 2), np.mean((dy - (dy.sum() - dy) / (len(S) - 1)) ** 2)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what'); ap.add_argument('--per', type=int, default=16); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--part', type=int, default=-1); ap.add_argument('--skip', type=int, default=0); a = ap.parse_args()
    read(a.per, a.procs, a.part, a.skip) if a.what == 'read' else dict(test=test, again=again)[a.what]()
