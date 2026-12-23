"""Does the encoder hold the right word when the decoder writes a wrong one?   One linear layer, trained to spell out sounds
(39 phonemes, CTC) from the two frozen encoders' outputs; five folds, no talk (speaker) in both training and test. It has no
language model and has seen about 530 sentences. For every clip it then scores the truth, the app's first 10 sentences and the
mixtures of truth and guess.

    /home/user/data/locks/lane.sh short python eval/r6_diagnose_probe.py          # writes probe.jsonl (once), then the report
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, torch.nn.functional as F
from eval.r6_diagnose_lib import *

PH = sorted(FINE); PI = {p: k + 1 for k, p in enumerate(PH)}; OUT = f'{D}/probe.jsonl'


def spell(text): return [PI[x] for w in text.split() for x in (phones(w) or ((),))[0]]


def ctc(lp, seqs):
    T = lp.shape[0]; v = -F.ctc_loss(lp[:, None].expand(T, len(seqs), lp.shape[1]), torch.tensor([x for s in seqs for x in s]), torch.full((len(seqs),), T), torch.tensor([len(s) for s in seqs]), reduction='none')
    return torch.where(torch.isfinite(v), v, torch.full_like(v, -1e4))


def train():
    T = rows(f'{D}/truth.jsonl'); P = rows(f'{D}/patch.jsonl'); nb = nbest(); ids = sorted(T); X = {}
    for s in 'ABC':
        for i, (a, b) in encodings(s).items(): X[i] = torch.cat([a, b], 1).clone()
    mu = torch.cat([X[i] for i in ids]).mean(0); sd = torch.cat([X[i] for i in ids]).std(0); X = {i: (x - mu) / sd for i, x in X.items()}
    talks = sorted({meta()[i]['talk'] for i in ids}); np.random.default_rng(0).shuffle(talks); fold = {t: k % 5 for k, t in enumerate(talks)}
    per = tot = 0; f = open(OUT + '.tmp', 'w')
    for k in range(5):
        tr = [i for i in ids if fold[meta()[i]['talk']] != k]; te = [i for i in ids if fold[meta()[i]['talk']] == k]; torch.manual_seed(k)
        net = torch.nn.Linear(X[ids[0]].shape[1], len(PH) + 1); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.1); rng = np.random.default_rng(k); ep = 25
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ep * ((len(tr) + 15) // 16))
        for _ in range(ep):
            o = rng.permutation(tr)
            for b in range(0, len(o), 16):
                q = o[b:b + 16]; x = torch.nn.utils.rnn.pad_sequence([X[i] for i in q]); y = [spell(T[i]['ref']) for i in q]
                l = F.ctc_loss(net(F.dropout(x, .3)).log_softmax(-1), torch.tensor([v for s in y for v in s]), torch.tensor([len(X[i]) for i in q]), torch.tensor([len(s) for s in y]), zero_infinity=True)
                opt.zero_grad(); l.backward(); opt.step(); sch.step()
        with torch.no_grad():
            for i in te:
                lp = net(X[i]).log_softmax(-1); g = lp.argmax(1).tolist(); g = [t for n, t in enumerate(g) if t and (n == 0 or g[n - 1] != t)]; y = spell(T[i]['ref']); per += lev(g, y); tot += len(y)
                tx = list(dict.fromkeys([T[i]['hyp'], T[i]['ref']] + [h['text'] for h in nb[i]['hyps'][:10]] + (P[i]['texts'] if i in P else []))); sc = ctc(lp, [spell(t) for t in tx]).tolist()
                f.write(json.dumps(dict(i=i, fold=k, texts=tx, sc=[round(v, 3) for v in sc], per=[lev(g, y), len(y)], said=[PH[t - 1] for t in g])) + '\n')
        print('fold', k, 'phoneme error so far', round(100 * per / tot, 1), flush=True)
    f.close(); os.replace(OUT + '.tmp', OUT)


def report():
    T = rows(f'{D}/truth.jsonl'); Q = rows(OUT); P = rows(f'{D}/patch.jsonl'); nb = nbest()
    pe = np.array([Q[i]['per'] for i in sorted(Q)]); print(f'probe: {100 * pe[:, 0].sum() / pe[:, 1].sum():.1f}% of sounds wrong on unseen speakers (greedy, no language model)')
    ok = [i for i in Q if T[i]['hyp'] == T[i]['ref']]; bad = [i for i in Q if T[i]['hyp'] != T[i]['ref']]
    print(f"  in sentences the app reads right {100 * sum(Q[i]['per'][0] for i in ok) / sum(Q[i]['per'][1] for i in ok):.1f}%, in the others {100 * sum(Q[i]['per'][0] for i in bad) / sum(Q[i]['per'][1] for i in bad):.1f}%")
    # one wrong place at a time: truth put in there against the first guess
    def part(i, x): return {}
    n = 0; win = collections.Counter(); look = collections.defaultdict(collections.Counter)
    for i in bad:
        s = dict(zip(Q[i]['texts'], Q[i]['sc'])); h, r = T[i]['hyp'].split(), T[i]['ref'].split(); base = s[T[i]['hyp']]
        for x, y, p, q in regions(r, h):
            t = ' '.join(h[:q] + x + h[q + len(y):]); e = region_errors((x, y))
            if t not in s or s[t] < -9e3: continue
            d, L = look_distance(x, y); b = 'looks alike or nearly' if d is not None and (d <= 1 or d / L <= 1 / 3) else 'differs visibly'; look[b]['n'] += 1; look[b]['win'] += s[t] > base; look[b]['words'] += e; look[b]['winw'] += e * (s[t] > base)
    print('  one wrong place at a time, the truth put in there: the probe prefers the truth in')
    for b, c in look.items(): print(f"    {b:24s} {c['win']}/{c['n']} places = {100 * c['win'] / c['n']:.0f}%   ({c['winw']}/{c['words']} words)")
    c2 = [(s[T[i]['ref']], max(v for t, v in s.items() if t != T[i]['ref'])) for i in ok for s in [dict(zip(Q[i]['texts'], Q[i]['sc']))] if len(s) > 1]
    print(f'  for comparison, sentences the app reads right: the probe ranks the truth above all of the next nine guesses in {100 * np.mean([a > b for a, b in c2]):.0f}%, above the second guess alone in ' + f"{100 * np.mean([dict(zip(Q[i]['texts'], Q[i]['sc']))[T[i]['ref']] > dict(zip(Q[i]['texts'], Q[i]['sc']))[nb[i]['hyps'][1]['text']] for i in ok if len(nb[i]['hyps']) > 1]):.0f}%")
    # does it help to rank the app's own ten? weight chosen on the other folds
    def err(i, w):
        s = dict(zip(Q[i]['texts'], Q[i]['sc'])); hs = nb[i]['hyps'][:10]; k = max(range(len(hs)), key=lambda k: hs[k]['beam']['fused'] + w * s[hs[k]['text']]); return edits(hs[k]['text'].split(), T[i]['ref'].split())
    ws = [0, .02, .05, .1, .15, .2, .3, .5]; E = {w: {i: err(i, w) for i in Q} for w in ws}; pick = {k: min(ws, key=lambda w: sum(E[w][i] for i in Q if Q[i]['fold'] != k)) for k in range(5)}
    e1 = {i: E[pick[Q[i]['fold']]][i] for i in Q}; e0 = E[0]; ids = sorted(Q); N = [len(T[i]['ref'].split()) for i in ids]; d = np.array([e1[i] - e0[i] for i in ids]); ci = boot(d, N)
    print(f'  added to the score of the first 10 (weight from the other folds {pick}): {100 * sum(e0.values()) / sum(N):.2f}% -> {100 * sum(e1.values()) / sum(N):.2f}% ({ci[0]:+.2f} to {ci[1]:+.2f}); every weight: ' + ' '.join(f'{w}:{100 * sum(E[w].values()) / sum(N):.2f}' for w in ws))


if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
    if not os.path.exists(OUT): train()
    report()
