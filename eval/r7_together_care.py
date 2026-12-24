"""Test D of docs/research/r7_idea_together.md: does the care taken with a word tell how surprising it is, and does that help to choose a sentence?
  python eval/r7_together_care.py          # open benchmark dev, stored lists of the three-model vote and stored encoder outputs; prints numbers only, no text"""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.openbench import boot as _b, meta
from eval.r6_flare_lib import boot, errors, norm
D = '/home/user/data'; CACHE = D + '/together_care.pkl'


def align(lp, ids):
    """CTC forced alignment -> the frame at which each piece starts. lp: (T, V) log-probabilities, blank 0."""
    y = [0]; [y.extend((i, 0)) for i in ids]; T, S = len(lp), len(y); 
    if T < len(ids): return None
    a = np.full(S, -np.inf); a[0], a[1] = lp[0, 0], lp[0, y[1]]; back = np.zeros((T, S), np.int8); e = lp[:, y]
    for t in range(1, T):
        c = np.stack([a, np.r_[-np.inf, a[:-1]], np.r_[-np.inf, -np.inf, [a[s - 2] if y[s] and y[s] != y[s - 2] else -np.inf for s in range(2, S)]]]); back[t] = c.argmax(0); a = c.max(0) + e[t]
    s = S - 1 if a[-1] > a[-2] else S - 2; first = {}
    for t in range(T - 1, -1, -1): first[s] = t; s -= back[t, s]
    return [first.get(2 * i + 1) for i in range(len(ids))]


def features():
    from eval.mbr_lib import load_decoders
    from hush.adapt import Tokenizer
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    r, _ = load_decoders(5, False); tok = Tokenizer(r.token_list); eos = len(r.token_list) - 1; lm = r.beam_search.scorers['lm']; C = {c['id']: c for c in meta('dev')}; out = []
    @torch.no_grad()
    def surprisal(ids):
        x = torch.tensor([[eos] + ids]); h, _ = lm.encoder(lm.embed(x), subsequent_mask(x.shape[1]).unsqueeze(0)); p = lm.decoder(h)[0].log_softmax(-1); return [-float(p[i, t]) for i, t in enumerate(ids)]
    alone = {}
    for l in open(D + '/dev258/secondary.jsonl'):
        q = json.loads(l); c = C[q['id']]; e = np.load(f'{D}/run_ob_dev/enc/hush/{q["id"]}.npz'); k = sorted(e.files)[0]; enc = torch.tensor(e[k]).float()
        with torch.no_grad(): lp = r.model.ctc.log_softmax(enc[None])[0].numpy()
        ref = norm(c['text']); cands = []
        for t in [ref] + [h['text'] for h in q['nbest']]:
            ids = tok(t); st = align(lp, ids) if ids else None; W = None
            if st and None not in st:
                s = surprisal(ids); start = [i for i, x in enumerate(ids) if r.token_list[x][0] == '\u2581'] or [0]; start[0] = 0; W = []
                for a, b in zip(start, start[1:] + [len(ids)]):
                    w = tuple(ids[a:b])
                    if w not in alone: alone[w] = sum(surprisal(list(w)))
                    W.append((sum(len(r.token_list[x].lstrip('\u2581')) for x in w), alone[w], sum(s[a:b]), ((st[b] if b < len(ids) else len(lp)) - st[a]) / 25, a == 0, b == len(ids)))
            cands.append((errors(ref, norm(t)) if t else len(ref.split()), W))
        out.append(dict(speaker=c['speaker'], n=len(ref.split()), true=cands[0][1], cands=cands[1:], score=[h['score'] for h in q['nbest']]))
    pickle.dump(out, open(CACHE, 'wb'))


def design(W, care):
    """Rows for log duration: letters, how rare the word is, first or last in the clip, and (care) how unexpected it is in its place."""
    W = np.array(W, float); return np.c_[np.ones(len(W)), np.log(W[:, 0]), W[:, 1], W[:, 4], W[:, 5], *([W[:, 2]] if care else [])], np.log(np.maximum(W[:, 3], .04))


def main():
    if not os.path.exists(CACHE): features()
    R = [r for r in pickle.load(open(CACHE, 'rb'))]; who = np.array([r['speaker'] for r in R]); n = [r['n'] for r in R]; base = [r['cands'][0][0] for r in R]; ok = [r for r in R if r['true']]
    print(f'{len(R)} clips, {len(set(who))} speakers, {sum(n)} words; the vote {100 * sum(base) / sum(n):.1f}% wrong; best in the lists {100 * sum(min(c[0] for c in r["cands"]) for r in R) / sum(n):.1f}%')
    # (a) within clip (tempo taken out), true text
    X, y = zip(*(design(r['true'], True) for r in ok if len(r['true']) > 2)); X = [a - a.mean(0) for a in X]; y = [b - b.mean() for b in y]; sp = [r['speaker'] for r in ok if len(r['true']) > 2]; S = sorted(set(sp))
    fit = lambda idx: np.linalg.lstsq(np.concatenate([X[i] for i in idx])[:, 1:], np.concatenate([y[i] for i in idx]), rcond=None)[0]
    by = {s: [i for i, q in enumerate(sp) if q == s] for s in S}; rng = np.random.default_rng(0); full = fit(range(len(X))); bs = np.array([fit([i for s in rng.choice(S, len(S)) for i in by[s]]) for _ in range(2000)])
    print('(a) longer per nat of surprise in its place, same length and rarity: %+.2f%% (%+.2f to %+.2f); per nat of rarity %+.2f%%' % (100 * full[-1], *(100 * np.percentile(bs[:, -1], [2.5, 97.5])), 100 * full[1]))
    # (b) choosing a sentence, the relation fitted on other speakers
    def pick(extra, lam): return [r['cands'][int(np.argmax([s + lam * x for s, x in zip(r['score'], e)]))][0] for r, e in zip(R, extra)]
    def scores(care):
        folds = {s: i % 10 for i, s in enumerate(np.random.default_rng(1).permutation(sorted(set(who))))}; out = [None] * len(R)
        for f in range(10):
            tr = [r for r in ok if folds[r['speaker']] != f and len(r['true']) > 2]; A, b = zip(*(design(r['true'], care) for r in tr)); B = np.linalg.lstsq(np.concatenate([a - a.mean(0) for a in A])[:, 1:], np.concatenate([q - q.mean() for q in b]), rcond=None)[0]
            sd = np.concatenate([(q - q.mean()) - (a - a.mean(0))[:, 1:] @ B for a, q in zip(A, b)]).std()
            for i, r in enumerate(R):
                if folds[r['speaker']] != f: continue
                e = []
                for _, W in r['cands']:
                    if not W: e.append(-50.); continue
                    a, q = design(W, care); d = (q - q.mean()) - (a - a.mean(0))[:, 1:] @ B; e.append(float(np.sum(-.5 * (d / sd) ** 2 - np.log(sd))))
                out[i] = e
        return out
    sc = {c: scores(c) for c in (False, True)}; show = lambda name, e: print(f'{name:70s}{100 * sum(e) / sum(n):5.1f}%  change', '%+.2f (%+.2f to %+.2f)' % boot(base, e, n, who))
    for lam in (.1, .3, 1.): show(f'(b) durations without surprise, weight {lam}', pick(sc[False], lam)); show(f'(b) durations with surprise, weight {lam}' + (' (counts)' if lam == .3 else ''), pick(sc[True], lam))
    # (c) a sender who marks the surprising words
    cut = np.quantile([w[2] for r in ok for w in r['true']], .8); rng = np.random.default_rng(2)
    def match(a, b, p):
        """log-probability that marks b were sent as a, marks wrong with probability p, words missing or extra with 5%."""
        g = np.log(.05); M = np.zeros((len(a) + 1, len(b) + 1)); M[:, 0] = g * np.arange(len(a) + 1); M[0] = g * np.arange(len(b) + 1)
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1): M[i, j] = max(M[i - 1, j] + g, M[i, j - 1] + g, M[i - 1, j - 1] + np.log(1 - p if a[i - 1] == b[j - 1] else p))
        return M[-1, -1]
    for p in (.02, .1, .2):
        tot = np.zeros(len(R)); 
        for _ in range(10):
            ex = []
            for r in R:
                if not r['true']: ex.append([0.] * len(r['cands'])); continue
                m = [(w[2] > cut) ^ (rng.random() < p) for w in r['true']]; ex.append([match([w[2] > cut for w in W], m, p) if W else -50. for _, W in r['cands']])
            tot += pick(ex, 1.)
        show(f'(c) a mark on the fifth of words Hush finds least likely, {p:.0%} wrong' + (' (counts)' if p == .1 else ''), list(tot / 10))
    # control: the same marks carry the number of words as well. A mark that says nothing about surprise:
    tot = np.zeros(len(R))
    for _ in range(10): tot += pick([[match([0] * len(W), [0] * len(r['true']), .1) if W and r['true'] else -50. for _, W in r['cands']] for r in R], 1.)
    show('    control: knowing only how many words were said', list(tot / 10))


if __name__ == '__main__': main()
