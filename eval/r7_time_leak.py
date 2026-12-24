"""Round 7, idea 1 (docs/research/r7_idea_time.md): how many bits per word does the time a word takes tell about its surprise in context?

  python eval/r7_time_leak.py TIMES.jsonl      # one clip a line: {"id", "speaker", "text", "w": [[WORD, start, end], ...]}, words as a speech recogniser times them
  python eval/r7_time_leak.py --toy            # invented data with a known answer

Per word: log(time from the end of the word before to its own end). Two linear models of it, fitted on nine tenths of the people and read on the others, each person's mean pace taken out:
A knows length, how common the word is and its neighbours' lengths; B also knows the surprise in context (Qwen2.5-0.5B, only text before). Bits per word = 0.5 log2(var A / var B)."""
import sys, json, re, difflib, collections
import numpy as np


def syllables(w): return max(1, len(re.findall(r'[AEIOUY]+', w)) - (w.endswith('E') and not w.endswith('LE') and len(w) > 3))


def surprise(texts):
    """per text: for every word [bits in context, bits without context (how common)]"""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    n = 'Qwen/Qwen2.5-0.5B'; tok = AutoTokenizer.from_pretrained(n); lm = AutoModelForCausalLM.from_pretrained(n, dtype=torch.float32).eval(); start = tok('<|endoftext|>')['input_ids']; out, alone = [], {}
    def bits(words):
        ids, own = list(start), []
        for i, w in enumerate(words):
            t = tok(' ' + w)['input_ids']; ids += t; own += [i] * len(t)
        with torch.no_grad(): lp = torch.log_softmax(lm(input_ids=torch.tensor([ids])).logits[0, :-1], -1)
        b = np.zeros(len(words)); [b.__setitem__(i, b[i] - float(lp[k, ids[k + 1]]) / np.log(2)) for k, i in enumerate(own)]; return b
    for t in texts:
        ws = [w if re.fullmatch(r"I('.*)?", w) else w.lower() for w in t.split()]
        for w in ws:
            if w not in alone: alone[w] = bits([w])[0]
        out.append(np.stack([bits(ws), [alone[w] for w in ws]], 1))
    return out


def rows(clips):
    S = surprise([c['text'] for c in clips]); R = []
    for c, s in zip(clips, S):
        r = c['text'].split(); h = [w[0] for w in c['w']]; at = {}
        for a, b, n in difflib.SequenceMatcher(None, r, h, autojunk=False).get_matching_blocks(): at.update({a + k: b + k for k in range(n)})
        for i in range(2, len(r) - 1):   # not the first two and not the last word: edges of the clip
            if not all(j in at for j in (i - 2, i - 1, i)) or at[i] - at[i - 2] != 2: continue
            e = [c['w'][at[j]][2] for j in (i - 2, i - 1, i)]
            if min(e[2] - e[1], e[1] - e[0]) <= 0.02: continue
            L = lambda w: [len(w), syllables(w)]
            R.append((c['speaker'], np.log(e[2] - e[1]), np.log(e[1] - e[0]), L(r[i]) + L(r[i - 1]) + L(r[i + 1]) + [s[i, 1], s[i - 1, 1]], s[i, 0], s[i - 1, 0]))
    return R


def fit_read(X, y, who, folds=10, seed=0):
    """variance left on people not in the fit"""
    p = sorted(set(who)); np.random.default_rng(seed).shuffle(p); f = {s: i % folds for i, s in enumerate(p)}; k = np.array([f[s] for s in who]); e = np.zeros(len(y))
    for i in range(folds):
        a = k != i; m, d = X[a].mean(0), X[a].std(0) + 1e-9; Z = np.c_[np.ones(len(y)), (X - m) / d]
        e[~a] = y[~a] - Z[~a] @ np.linalg.solve(Z[a].T @ Z[a] + 1e-3 * np.eye(Z.shape[1]), Z[a].T @ y[a])
    return e


def bits(A, X, y, who, draws=2000):
    """bits per word that columns X add to columns A, with a 95% interval over people"""
    c = lambda v: v - np.array([dict_mean[s] for s in who]) if (dict_mean := {s: v[who == s].mean() for s in set(who)}) else v
    y = c(y); a, b = fit_read(A, y, who), fit_read(np.c_[A, X], y, who); g = [np.flatnonzero(who == s) for s in sorted(set(who))]; r = np.random.default_rng(0)
    one = lambda i: 0.5 * np.log2((a[i] ** 2).sum() / (b[i] ** 2).sum()); d = [one(np.concatenate([g[j] for j in r.integers(len(g), size=len(g))])) for _ in range(draws)]
    return one(np.arange(len(y))), *np.percentile(d, [2.5, 97.5]), 1 - (a ** 2).sum() / (y ** 2).sum()


def report(R):
    who = np.array([r[0] for r in R]); y, yb = (np.array([r[i] for r in R]) for i in (1, 2)); A = np.array([r[3] for r in R], float); s, sb = (np.array([r[i] for r in R], float) for i in (4, 5))
    print(f'{len(R)} words, {len(set(who))} people')
    for name, t, base, x in (("this word's time, from its surprise", y, A, s), ("the time of the word before, from this word's surprise", yb, np.c_[A, sb], s),
                             ("this word's time, nothing known of how common it is", y, A[:, :6], s)):
        b, lo, hi, r2 = bits(base, x, t, who); res = lambda v: v - np.c_[np.ones(len(v)), base] @ np.linalg.lstsq(np.c_[np.ones(len(v)), base], v, rcond=None)[0]
        print(f'  {name}: {b:+.4f} bits per word ({lo:+.4f} to {hi:+.4f}); partial correlation {np.corrcoef(res(t), res(x))[0, 1]:+.3f}; the rest explains {r2:.0%} of the time')


def toy():
    r = np.random.default_rng(0)
    for beta in (0, .2, .5):
        n = 6000; who = np.array([f'p{i % 60}' for i in range(n)]); A = r.normal(size=(n, 3)); s = A[:, 0] * .5 + r.normal(size=n); y = A @ [.5, .2, 0] + beta * s + r.normal(size=n)
        b = bits(A, s, y, who, 200); print(f'effect {beta}: {b[0]:.3f} bits ({b[1]:.3f} to {b[2]:.3f}), true {0.5 * np.log2(1 + beta ** 2):.3f}')


if __name__ == '__main__':
    toy() if '--toy' in sys.argv else report(rows([json.loads(l) for f in sys.argv[1:] for l in open(f)]))
