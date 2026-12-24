"""Does the time that passes say which sentence was spoken, beyond what the lip reader's own score says? (docs/research/r7_idea_signal.md, test 3)

  python eval/r7_signal_clock.py read --procs 4     # needs r6/opentrain's clips and code in /home/user/deep; keeps texts outside git
  python eval/r7_signal_clock.py test
"""
import argparse, collections, glob, hashlib, json, math, os, re, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
OUT = '/home/user/data/r7sig/clock'; DICT = '/home/user/data/r7sig/dict/pkg/cmudict/data/cmudict.dict'


def align(logp, toks):
    """Best CTC path through the tokens: the frame at which each token begins."""
    T, U = len(logp), 2 * len(toks) + 1; lab = np.zeros(U, int); lab[1::2] = toks; e = logp[:, lab]
    s = np.full(U, -np.inf); s[:2] = e[0, :2]; back = np.zeros((T, U), np.int8)
    skip = np.array([u >= 2 and u % 2 == 1 and lab[u] != lab[u - 2] for u in range(U)])
    for t in range(1, T):
        c = np.stack([s, np.r_[-np.inf, s[:-1]], np.where(skip, np.r_[-np.inf, -np.inf, s[:-2]], -np.inf)]); k = c.argmax(0); back[t] = k; s = c[k, np.arange(U)] + e[t]
    u = U - 1 if s[-1] >= s[-2] else U - 2
    if not np.isfinite(s[u]): return None
    first = {}
    for t in range(T - 1, -1, -1):
        if u % 2: first[u // 2] = t
        u -= int(back[t, u])
    return [first[i] for i in range(len(toks))]


def read(part, procs):
    import torch
    sys.path[:0] = ['/home/user/deep', '/home/user/deep/eval']; import r6_opentrain_data as D
    from eval.selfadapt_lib import _mmap_load
    from hush.adapt import Tokenizer
    from hush.recognizer import Recognizer
    per = collections.defaultdict(list)
    for c in sorted(D.clips('train'), key=lambda c: hashlib.md5(c['id'].encode()).hexdigest()): per[c['talk']].append(c)
    todo = [(j, c) for t in sorted(per) for j, c in enumerate(per[t][:7])]; todo.sort(key=lambda x: (x[0], x[1]['id']))
    _mmap_load(); torch.set_num_threads(1); rec = Recognizer(beam=10, quantize=False); tok = Tokenizer(rec.token_list); t0 = time.time(); n = 0; L = rec.token_list
    def words(ids, logp):
        a = align(logp, ids)
        return None if a is None else [a[i] for i, k in enumerate(ids) if L[k].startswith('▁')]
    for j, c in todo[part::procs]:
        f = f'{OUT}/{c["id"]}.json'
        if os.path.exists(f): continue
        with torch.no_grad():
            e = rec.encode(D.crops(c)); logp = torch.log_softmax(rec.model.ctc.ctc_lo(e.unsqueeze(0)), -1)[0].numpy(); ids = [int(i) for i in tok(c['text'])]
            r = dict(talk=c['talk'], n=len(logp), text=c['text'], at=words(ids, logp), hyps=[])
            if j < 3:
                for h in rec.decode(e, 10):
                    k = [i for i in h['toks'] if L[i] not in ('<eos>', '<blank>')]
                    r['hyps'].append(dict(text=h['text'], score=h['score'], at=words(k, logp) if k else None))
        json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f); n += 1
        if n % 25 == 0: print(part, n, f'{(time.time() - t0) / n:.2f} s each', flush=True)


def edits(a, b):
    a, b = a.split(), b.split(); d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        p = d.copy(); d[0] = i
        for j, y in enumerate(b, 1): d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (x != y))
    return int(d[-1])


def lexicon():
    D = {}
    for l in open(DICT):
        w = l.split('#')[0].split()
        if w: D.setdefault(re.sub(r'\(\d+\)$', '', w[0]).upper(), [re.sub(r'\d', '', p) for p in w[1:]])
    return D


def test():
    lex = lexicon(); P = sorted({p for v in lex.values() for p in v}); ix = {p: i for i, p in enumerate(P)}
    LET = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'AE B K D EH F G HH IH JH K L M N AA P K R S T AH V W K Y Z'.split()))
    R = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/*.json'))]; R = [r for r in R if r['at']]; rng = np.random.default_rng(0)
    def phones(w): return lex.get(w) or [LET[c] for c in w if c in LET] or ['AH']
    def feats(text, at):
        w = text.split()
        if not at or len(at) != len(w): return None
        ph = [phones(x) for x in w]; X = np.zeros((len(w) - 1, len(P) + 3)); g = np.maximum(np.diff(at), 1).astype(float)
        for i in range(len(w) - 1):
            for p in ph[i]: X[i, ix[p]] += 1
            X[i, -3] = len(ph[i + 1]); X[i, -2] = math.log(len(ph[i])); X[i, -1] = 1
        return X, g
    F = [feats(r['text'], r['at']) for r in R]; talks = sorted({r['talk'] for r in R}); fold = {t: i % 5 for i, t in enumerate(rng.permutation(talks))}; res = []
    for k in range(5):
        tr = [f for r, f in zip(R, F) if fold[r['talk']] != k and f]; X, y = np.concatenate([f[0] for f in tr]), np.log(np.concatenate([f[1] for f in tr]))
        A = X.T @ X + 3 * np.eye(X.shape[1]); w = np.linalg.solve(A, X.T @ y)
        for _ in range(10):                      # less weight for pauses
            q = 1 / (1 + ((y - X @ w) / .5) ** 2); w = np.linalg.solve((X * q[:, None]).T @ X + 3 * np.eye(X.shape[1]), (X * q[:, None]).T @ y)
        e = y - X @ w; sd = 1.4826 * np.median(np.abs(e - np.median(e)))
        if k == 0: print(f'{len(R)} clips, {len(talks)} talks; duration model: spread of log time {np.std(y):.2f}, left over {np.std(e):.2f} (robust {sd:.2f})')
        def like(f, rate):
            z = (np.log(f[1]) - f[0] @ w - rate) / sd; return float(np.log(.95 * np.exp(-z * z / 2) / (sd * 2.5066 * f[1]) + .05 / 100).sum())
        byt = collections.defaultdict(list)
        for i, r in enumerate(R):
            if fold[r['talk']] == k: byt[r['talk']].append(i)
        for t, ii in byt.items():
            top = {i: feats(R[i]['hyps'][0]['text'], R[i]['hyps'][0]['at']) for i in ii if R[i]['hyps']}
            for i in ii:
                if not R[i]['hyps']: continue
                o = [np.log(f[1]) - f[0] @ w for a, f in top.items() if a != i and f and len(f[1])]; rate = float(np.median(np.concatenate(o))) if o else 0.
                H = []
                for h in R[i]['hyps']:
                    f = feats(h['text'], h['at'])
                    if f: H.append((h['score'], len(h['text'].split()), like(f, rate), edits(R[i]['text'], h['text'])))
                f = F[i]
                if len(H) > 1 and f: res.append(dict(talk=t, H=np.array(H, float), words=len(R[i]['text'].split()), truth=like(f, rate), nt=len(R[i]['text'].split())))
    print(len(res), 'clips with lists,', len({r["talk"] for r in res}), 'talks')
    def picks(a, b): return np.array([r['H'][np.argmax(r['H'][:, 0] + a * r['H'][:, 1] + b * r['H'][:, 2]), 3] for r in res])
    N = np.array([r['words'] for r in res]); tk = np.array([r['talk'] for r in res]); ut = np.unique(tk); fo = np.array([fold[t] for t in tk])
    Agrid, Bgrid = (0, .25, .5, 1, 2), (0, .05, .1, .2, .4, .8); E = {(a, b): picks(a, b) for a in Agrid for b in Bgrid}
    def fair(keys):
        out = np.zeros(len(res)); ch = []
        for k in range(5): best = min(keys, key=lambda q: E[q][fo != k].sum()); out[fo == k] = E[best][fo == k]; ch.append(best)
        return out, ch
    base = E[0, 0]; ctl, c1 = fair([(a, 0) for a in Agrid]); clk, c2 = fair(list(E)); orc = np.array([r['H'][:, 3].min() for r in res])
    M = np.array([[(x[tk == t]).sum() for t in ut] for x in (base, ctl, clk, orc, N)]).astype(float); ii = rng.integers(0, len(ut), (5000, len(ut)))
    def ci(d): b = 100 * d[ii].sum(1) / M[4][ii].sum(1); return '%+.2f (%+.2f to %+.2f)' % (100 * d.sum() / M[4].sum(), *np.percentile(b, [2.5, 97.5]))
    for n, x in zip(('reader', 'with word bonus', 'with bonus and clock', 'best in list'), M[:4]): print(f'{n:22s}{100 * x.sum() / M[4].sum():5.1f}% words wrong')
    print('clock against bonus:', ci(M[2] - M[1]), ' chosen', c2, c1); print('all weights, bonus 0:', {b: round(100 * E[0, b].sum() / N.sum(), 2) for b in Bgrid})
    d = np.array([(r['H'][i, 2] - r['H'][j, 2]) * np.sign(r['H'][j, 3] - r['H'][i, 3]) for r in res for i in range(len(r['H'])) for j in range(i) if r['H'][i, 3] != r['H'][j, 3] and r['H'][i, 1] == r['H'][j, 1] and r['H'][i, 2] != r['H'][j, 2]])
    s = np.array([(r['H'][i, 0] - r['H'][j, 0]) * np.sign(r['H'][j, 3] - r['H'][i, 3]) for r in res for i in range(len(r['H'])) for j in range(i) if r['H'][i, 3] != r['H'][j, 3] and r['H'][i, 1] == r['H'][j, 1] and r['H'][i, 2] != r['H'][j, 2]])
    print(f'pairs with equally many words, one better: the clock prefers the better in {100 * (d > 0).mean():.1f}%, the reader in {100 * (s > 0).mean():.1f}%; {len(d)} pairs')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['read', 'test']); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--part', type=int, default=-1); a = ap.parse_args()
    if a.what == 'test': test()
    elif a.part >= 0: read(a.part, a.procs)
    else: os.makedirs(OUT, exist_ok=True); sys.exit(max(p.wait() for p in [subprocess.Popen([sys.executable, __file__, 'read', '--procs', str(a.procs), '--part', str(i)]) for i in range(a.procs)]))
