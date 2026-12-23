"""Could the lips settle the error at all? Truth and first guess as strings of lip classes; errors by word type, sentence
length, clip quality and speaker.   (caches and crops only; about a minute)

    python eval/r6_diagnose_look.py
"""
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from hush.wordnet import align
from eval.r6_diagnose_lib import *

T = rows(f'{D}/truth.jsonl'); ids = sorted(T); N = sum(len(T[i]['ref'].split()) for i in ids)
reg = []; per = {}
for i in ids:
    ref, hyp = T[i]['ref'].split(), T[i]['hyp'].split(); per[i] = [0, len(ref)]
    for a, b, p, q in regions(ref, hyp):
        e = region_errors((a, b)); per[i][0] += e
        # one word of context on each side: a sound that only moves across a word boundary is no difference
        l, r = ref[max(0, p - 1):p], ref[p + len(a):p + len(a) + 1]
        d = {}
        for name, fine in (('fine', 'fine'), ('mid', 'mid'), ('coarse', 'coarse')):
            d[name] = look_distance(a, b, fine)
            ph = [x for w in (a or b) for x in (phones(w) or ((),))[0]]
        reg.append(dict(i=i, a=a, b=b, e=e, fine=d['fine'], mid=d['mid'], coarse=d['coarse'], np=len(ph)))
E = sum(r['e'] for r in reg); print(f'{len(ids)} clips, {N} words, {E} wrong in {len(reg)} separate places')


def bucket(d):
    if d[0] is None: return 'unknown'
    k, n = d
    return 'identical' if k == 0 else 'one class differs' if k == 1 else 'close (at most a third differs)' if k / n <= 1 / 3 else 'partly (a third to two thirds)' if k / n <= 2 / 3 else 'visibly different'


print('\nHOW DIFFERENT DO TRUTH AND GUESS LOOK (words wrong; points of WER)')
order = ['identical', 'one class differs', 'close (at most a third differs)', 'partly (a third to two thirds)', 'visibly different']
for name in ('coarse', 'mid', 'fine'):
    c = collections.Counter(); m = collections.Counter()
    for r in reg: c[bucket(r[name])] += r['e']; m[bucket(r[name])] += 1
    print(f'  {name} classes ({len(set(MAPS[name].values()))})')
    for k in order: print(f'    {k:34s} places {m[k]:4d}  words {c[k]:4d} = {100 * c[k] / E:4.1f}% of errors = {100 * c[k] / N:5.2f} points')
    # against chance: the same truths paired with the guesses of other places of the same size
    rng = np.random.default_rng(0); by = collections.defaultdict(list)
    for r in reg: by[len(r['b'])].append(r['b'])
    ch = collections.Counter()
    for r in reg:
        q = by[len(r['b'])]; ch[bucket(look_distance(r['a'], q[rng.integers(len(q))], name == 'fine'))] += r['e']
    print('    if guesses were shuffled between places:', {k: f'{100 * ch[k] / E:.1f}%' for k in order})
print('\nSOUND BY SOUND inside the wrong places (phonemes of truth and guess lined up)')
c = collections.Counter(); ph = collections.Counter(); pool = []
for r in reg:
    x = [q for w in r['a'] for q in phones(w)[0]]; y = [q for w in r['b'] for q in (phones(w) or ((),))[0]]; pool += x
    for a, b in align(x, y, cost=lambda p, q: 0 if p == q else 1 if MID[p] == MID[q] else 1.4):       # look-alikes are lined up first where there is a choice
        k = 'same sound' if a is not None and b is not None and x[a] == y[b] else 'left out' if b is None else 'added' if a is None else 'other sound, same mid class' if MID[x[a]] == MID[y[b]] else 'other sound, other class'
        c[k] += 1; ph[k == 'other sound, same mid class' and MID[x[a]]] += 1
s = sum(c.values()); print('  ' + ', '.join(f'{k} {v} ({100 * v / s:.0f}%)' for k, v in c.most_common())); q = np.array(pool); rng = np.random.default_rng(0); z = rng.permutation(q); d = q != z
print(f"  of the replaced sounds {100 * c['other sound, same mid class'] / (c['other sound, same mid class'] + c['other sound, other class']):.0f}% stay in their class; two sounds drawn at random from these places: {100 * (np.array([MID[a] == MID[b] for a, b in zip(q, z)]) & d).sum() / d.sum():.0f}%"); print('  same-class swaps by class:', {k: v for k, v in ph.items() if k})
sub1 = [r for r in reg if len(r['a']) == len(r['b']) == 1]; gone = [r for r in reg if not r['b']]; extra = [r for r in reg if not r['a']]
print(f"\none word for one word: {len(sub1)} places; words left out: {sum(r['e'] for r in gone)} in {len(gone)}; words added: {sum(r['e'] for r in extra)} in {len(extra)}; longer mixed runs: {sum(r['e'] for r in reg) - len(sub1) - sum(r['e'] for r in gone + extra)} words in {len(reg) - len(sub1) - len(gone) - len(extra)}")
print('  one-for-one, identical (coarse):', ', '.join(f"{r['a'][0]}>{r['b'][0]}" for r in sub1 if r['coarse'][0] == 0))
print('  one-for-one, visibly different (coarse):', ', '.join(f"{r['a'][0]}>{r['b'][0]}" for r in sub1 if bucket(r['coarse']) == 'visibly different')[:900])
print('  left out:', collections.Counter(' '.join(r['a']) for r in gone).most_common(25)); print('  added:', collections.Counter(' '.join(r['b']) for r in extra).most_common(25))
ln = collections.Counter()
for r in reg: ln[min(6, max(len(r['a']), len(r['b'])))] += r['e']
print('  words wrong by length of the wrong run (6 = six or more):', dict(sorted(ln.items())))

print('\nBY TYPE OF THE TRUE WORD (wrong = replaced or left out)')
tot, bad = collections.Counter(), collections.Counter(); from hush.wordnet import align
for i in ids:
    ref, hyp = T[i]['ref'].split(), T[i]['hyp'].split()
    for a, b in align(ref, hyp):
        if a is None: bad['(added words)'] += 1; continue
        k = kind(ref[a]); tot[k] += 1; bad[k] += b is None or ref[a] != hyp[b]
for k in ('function', 'content', 'name', 'number'): print(f'  {k:10s} {tot[k]:5d} words, {100 * bad[k] / tot[k]:5.1f}% wrong, {100 * bad[k] / N:5.2f} points, {100 * bad[k] / E:4.1f}% of errors')
print('  added words', bad['(added words)'], f"{100 * bad['(added words)'] / N:.2f} points")


def table(name, val, edges, note=''):
    v = np.array([val[i] for i in ids], float); e = np.array([per[i][0] for i in ids]); n = np.array([per[i][1] for i in ids])
    from numpy import argsort
    rk = argsort(argsort(v)); rw = argsort(argsort(e / n)); print(f'\nBY {name} {note}  rank correlation with sentence WER {np.corrcoef(rk, rw)[0, 1]:+.2f}')
    q = edges if edges is not None else np.quantile(v, [0, .25, .5, .75, 1])
    for lo, hi in zip(q[:-1], q[1:]):
        s = (v >= lo) & ((v < hi) | (hi == q[-1]))
        if s.any():
            ci = boot(e[s], n[s]); print(f'  {lo:8.2f} to {hi:8.2f}: {s.sum():4d} clips {n[s].sum():5d} words, WER {100 * e[s].sum() / n[s].sum():5.1f}% ({ci[0]:.0f}-{ci[1]:.0f}), {100 * e[s].sum() / E:4.1f}% of errors')
    return v


V = {}
V['words'] = table('SENTENCE LENGTH (words)', {i: per[i][1] for i in ids}, [1, 4, 6, 9, 13, 60])
nph = {i: sum(len(phones(w)[0]) for w in T[i]['ref'].split()) for i in ids}; fr = {i: nbest()[i]['frames'] for i in ids}
V['speed'] = table('SPEED (sounds per second)', {i: nph[i] / (fr[i] / 25) for i in ids}, None)
import glob
Q = {}
for i in ids:
    v = np.load(f'/home/user/data/roi/lrs3/{i}.npy')[:, 4:92, 4:92].astype(np.float32)
    lap = -4 * v[:, 1:-1, 1:-1] + v[:, :-2, 1:-1] + v[:, 2:, 1:-1] + v[:, 1:-1, :-2] + v[:, 1:-1, 2:]
    fl = v[:, :, ::-1]; m = v.mean(0); mf = m[:, ::-1]
    d = np.abs(np.diff(v, axis=0)); Q[i] = dict(sharp=np.log(lap.var() / v.var() + 1e-6), contrast=v.std(), asym=1 - np.corrcoef(m.ravel(), mf.ravel())[0, 1],
                                                 motion=d[:, 30:75, 20:68].mean() / v.std() if len(v) > 1 else 0, bright=v.mean())
V['sharp'] = table('SHARPNESS OF THE CROP (stands in for mouth size in the source video)', {i: Q[i]['sharp'] for i in ids}, None)
V['asym'] = table('LEFT-RIGHT ASYMMETRY (stands in for head angle)', {i: Q[i]['asym'] for i in ids}, None)
V['contrast'] = table('CONTRAST', {i: Q[i]['contrast'] for i in ids}, None)
V['motion'] = table('MOUTH MOTION PER FRAME', {i: Q[i]['motion'] for i in ids}, None)
talk = {i: meta()[i]['talk'] for i in ids}; g = collections.defaultdict(lambda: [0, 0, 0])
for i in ids: g[talk[i]][0] += per[i][0]; g[talk[i]][1] += per[i][1]; g[talk[i]][2] += 1
q = sorted(g.values(), key=lambda x: -x[0] / x[1]); big = [x for x in q if x[2] >= 4]
print(f'\nBY TALK (one speaker each): {len(q)} talks; with 4 clips or more {len(big)}, their WER: ' + ' '.join(f'{100 * x[0] / x[1]:.0f}' for x in big))
s = sorted(g.values(), key=lambda x: -x[0]); c = np.cumsum([x[0] for x in s]); w = np.cumsum([x[1] for x in s])
for f in (.1, .25, .5): k = int(len(s) * f); print(f'  the {100 * f:.0f}% of talks with most errors hold {100 * c[k - 1] / E:.0f}% of errors and {100 * w[k - 1] / N:.0f}% of words')
# how much of the spread between talks is real: observed variance of talk WER against shuffled clips
e = np.array([per[i][0] for i in ids], float); n = np.array([per[i][1] for i in ids], float); u, gi = np.unique([talk[i] for i in ids], return_inverse=True); res = e - n * E / N
ss = lambda gi: (np.bincount(gi, res) ** 2 / np.bincount(gi, n)).sum(); rng = np.random.default_rng(0); null = [ss(rng.permutation(gi)) for _ in range(500)]
print(f'  spread between talks {ss(gi):.1f} against {np.mean(null):.1f} (sd {np.std(null):.1f}) if clips were dealt at random')

X = np.stack([(np.argsort(np.argsort(V[k])) / len(ids) - .5) for k in V] + [np.ones(len(ids))], 1); y = e / n; sw = np.sqrt(n)
b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]; r2 = 1 - (((y - X @ b) * sw) ** 2).sum() / (((y - E / N) * sw) ** 2).sum()
print('\nALL TOGETHER (linear, each from lowest to highest rank; WER points): ' + ', '.join(f'{k} {100 * v:+.0f}' for k, v in zip(V, b)) + f'; explains {100 * r2:.0f}% of the variance between sentences')
