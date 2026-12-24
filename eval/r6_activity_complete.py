"""Is the sentence over? At real pauses in interviews (people the lip models and the detector were not tuned on): does the
text read so far tell a pause inside a sentence from its end?

A pause = the person in view stops for at least 0.4 s. Two truths: "goes on" = they speak again within 1.3 s of stopping;
"unfinished" = the transcript (Whisper base.en, from the sound) has no . ? ! at the pause. What is read: the lips from
the last pause of 0.8 s or more (at most 8 s) to 0.4 s after the sound. Predictors:
  eos_lm    language model: log-probability that the sentence ends after the words read
  eos_true  the same for the true words (what perfect lip reading would give)
  eos_dec   attention decoder: the same from the lips
  blank     CTC: share of blank frames in the last 0.6 s
  visual    the detector's log-odds of speaking at the end of those 0.4 s
  words, len, conf

  python eval/r6_activity_complete.py asr val|test        # transcripts
  python eval/r6_activity_complete.py read val|test [n]   # partial readings (resumable)
  python eval/r6_activity_complete.py report
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import r6_activity_lib as A

D = A.OUT + '/complete'; os.makedirs(D, exist_ok=True)


def asr(part):
    from faster_whisper import WhisperModel
    m = WhisperModel('base.en', device='cpu', compute_type='int8', cpu_threads=int(os.environ.get('T', 1)))
    for k in A.keys('nasa', part):
        out = f'{D}/{k}.words.json'
        if os.path.exists(out): continue
        x = np.fromfile(f'{A.OUT}/nasa/{k}.s16', np.int16).astype(np.float32) / 32768
        seg, _ = m.transcribe(x, language='en', beam_size=1, condition_on_previous_text=True, word_timestamps=True, vad_filter=True)
        json.dump([[w.word.strip(), round(w.start, 2), round(w.end, 2)] for s in seg for w in s.words], open(out, 'w')); print(k, flush=True)


def pauses(k):
    z = A.load('nasa', k); W = json.load(open(f'{D}/{k}.words.json')); rs = [r for r in z['runs']]; out = []; start = None
    for i, (a, b, w) in enumerate(rs):
        if w != 1: start = None; continue
        if start is None: start = a
        nx = next((r for r in rs[i + 1:]), None); gap = 9.0 if nx is None else nx[0] - b; other = nx is not None and nx[2] != 1
        if gap < 0.4: continue
        y = z['y'][int(max(start, b - 8) * 25):int(b * 25)]
        said = [w_ for w_ in W if start - 0.15 <= (w_[1] + w_[2]) / 2 <= b + 0.15]
        if (y >= 0).mean() > 0.9 and b - start > 0.6 and said and int((b + 0.4) * 25) < len(z['y']):
            out.append(dict(key=k, start=round(float(max(start, b - 8)), 2), end=round(float(b), 2), whole=bool(b - start <= 8), gap=round(float(gap), 2), other=bool(other),
                            goes_on=bool(gap < 1.3 and not other), unfinished=said[-1][0][-1] not in '.?!', said=' '.join(w_[0] for w_ in said)))
        if gap >= 0.8: start = None
    return out


def read(part, n):
    import torch
    from eval.r6_activity_train import crops48
    torch.set_num_threads(int(os.environ.get('T', 1)))
    from hush.recognizer import Recognizer
    from hush import quality
    import sentencepiece, re
    S = sentencepiece.SentencePieceProcessor(model_file=os.path.join(os.path.dirname(A.LOG), '..', 'models/spm/unigram5000.model'))
    out = f'{D}/read_{part}.jsonl'; have = {(json.loads(l)['key'], json.loads(l)['end']) for l in open(out)} if os.path.exists(out) else set()
    ev = [p for k in A.keys('nasa', part) if os.path.exists(f'{D}/{k}.words.json') for p in pauses(k)]
    np.random.default_rng(0).shuffle(ev); ev = ev[:n]; print(len(ev), 'pauses', flush=True)
    rec = Recognizer(beam=5, second_model=None, quantize=True); lm = rec.beam_search.scorers['lm']; eos = len(rec.token_list) - 1; ix = {t: i for i, t in enumerate(rec.token_list)}

    def lm_eos(toks):
        y, st, tot = [eos] + toks, None, []
        with torch.no_grad():
            for i in range(1, len(y) + 1): s, st = lm.score(torch.tensor(y[:i]), st, None)
        return float(torch.log_softmax(s, -1)[eos])
    for p in ev:
        if (p['key'], p['end']) in have: continue
        c = np.load(f"{A.OUT}/nasa/{p['key']}.npy", mmap_mode='r')[int(p['start'] * 25) - 6 if p['start'] > 0.3 else 0:int((p['end'] + 0.4) * 25)]
        t = time.time(); e = rec.encode(np.asarray(c)); te = time.time() - t; nb = rec.decode(e, nbest=1) if hasattr(rec, 'decode') else None; td = time.time() - t - te
        if not nb: continue
        h = nb[0]['text']; toks = [ix.get(q, 1) for q in S.encode(h.upper(), out_type=str)]
        with torch.no_grad():
            x = e if torch.is_tensor(e) else e[0]; x = x.squeeze(0) if x.dim() == 3 else x
            ctc = rec.model.ctc.log_softmax(x[None])[0]; blank = float((ctc[-15:].argmax(-1) == 0).float().mean())
            g = ctc.argmax(-1).tolist(); g = [a for i, a in enumerate(g) if a and (i == 0 or a != g[i - 1])]
            ds, _ = rec.model.decoder.score(torch.tensor([eos] + toks), None, x)
        tr = [ix.get(q, 1) for q in S.encode(re.sub(r"[^A-Z' ]", '', p['said'].upper()), out_type=str)][-60:]
        r = dict(p, hyp=h, eos_lm=lm_eos(toks), eos_ctc=lm_eos(g[-60:]), eos_true=lm_eos(tr), eos_dec=float(ds[eos]), blank=blank, conf=float(quality.confidence(nb[0])), t_enc=round(te, 3), t_dec=round(td, 3))
        open(out, 'a').write(json.dumps(r) + '\n')


def rows(part):
    return [json.loads(l) for l in open(f'{D}/read_{part}.jsonl')]


FEATS = ['eos_lm', 'eos_dec', 'blank', 'conf', 'words']


def design(R, feats=FEATS):
    X = np.array([[len(r['hyp'].split()) if f == 'words' else r[f] for f in feats] for r in R], float)
    if 'words' in feats: X[:, feats.index('words')] = np.log1p(X[:, feats.index('words')])
    return X


def fit(X, y, l2=1.0):
    """Logistic regression -> (mean, sd, weights with bias last)"""
    from scipy.optimize import minimize
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; t = 2 * y - 1
    f = lambda w: (np.logaddexp(0, -t * (Z @ w)).sum() + l2 / 2 * (w[:-1] ** 2).sum(), -(Z.T @ (t / (1 + np.exp(t * (Z @ w))))) + l2 * np.r_[w[:-1], 0])
    return mu, sd, minimize(f, np.zeros(Z.shape[1]), jac=True).x


def apply(m, X):
    return np.c_[(X - m[0]) / m[1], np.ones(len(X))] @ m[2]


def boot(p, y, spk, n=2000):
    from eval.r6_activity_train import auc
    r = np.random.default_rng(0); u = sorted(set(spk)); ix = {s: np.flatnonzero(np.array(spk) == s) for s in u}; v = []
    for _ in range(n):
        i = np.concatenate([ix[s] for s in r.choice(u, len(u))])
        if 0 < y[i].sum() < len(i): v.append(auc(p[i], y[i]))
    return f'{auc(p, y):.2f} [{np.percentile(v, 2.5):.2f}, {np.percentile(v, 97.5):.2f}]'


def report():
    va = rows('val'); m = {t: fit(design(va), np.array([r[t] for r in va], float)) for t in ('goes_on', 'unfinished')}
    for part in ('val', 'test'):
        if not os.path.exists(f'{D}/read_{part}.jsonl'): continue
        R = rows(part); spk = [r['key'][:24] for r in R]
        A.log(f"\n== is the sentence over? {part}: {len(R)} pauses of 0.4 s or more, {len(set(spk))} interviews; the speaker goes on within 1.3 s in {np.mean([r['goes_on'] for r in R]) * 100:.0f}%, "
              f"the transcript is unfinished in {np.mean([r['unfinished'] for r in R]) * 100:.0f}%; AUC [95% over interviews] for both truths")
        for name in ('eos_true', 'eos_lm', 'eos_ctc', 'eos_dec', 'blank', 'conf', 'all five (fitted on val)'):
            q = [boot(apply(m[t], design(R)) if name[:3] == 'all' else -np.array([r[name] for r in R]), np.array([r[t] for r in R]).astype(int), spk) for t in ('goes_on', 'unfinished')]
            A.log(f'   {name:26s} goes on {q[0]}   unfinished {q[1]}')
        A.log(f"   transcript punctuation itself against goes on: {boot(np.array([float(r['unfinished']) for r in R]), np.array([r['goes_on'] for r in R]).astype(int), spk)};  "
              f"encoder {np.median([r['t_enc'] for r in R]):.2f} s, beam 5 {np.median([r['t_dec'] for r in R]):.2f} s (one busy core)")


def policy():
    """Wait short after text that sounds finished, long after text that does not, against one wait for all. Cut = the
    transcript is unfinished there, and the wait is over before the speaker goes on. Settings from val, scored on test."""
    def score(R, w):
        w = np.array(w); g = np.array([r['gap'] for r in R]); u = np.array([r['unfinished'] and not r['other'] for r in R])
        return 100 * (u & (g > w)).sum() / max(1, u.sum()), float(np.mean(w[~u]))
    waits = lambda R, th, a, b, key='eos_lm': [a if r[key] > th else b for r in R]
    va, te = rows('val'), rows('test')
    A.log('\n== waiting by what was read: unfinished sentences cut, and mean wait after finished ones')
    for lab, key in (('lip-read text', 'eos_lm'), ('true words', 'eos_true')):
        for fixed in (0.6, 0.7, 0.8, 1.0):
            c0, d0 = score(va, [fixed] * len(va)); best = None
            for th in np.arange(-6, -0.5, .25):
                for a in np.arange(.45, 1.01, .05):
                    for b in np.arange(a, 2.01, .1):
                        c, d = score(va, waits(va, th, a, b, key))
                        if d <= d0 + 1e-9 and (best is None or c < best[0]): best = (c, d, th, a, b)
            _, _, th, a, b = best; f, v = score(te, [fixed] * len(te)), score(te, waits(te, th, a, b, key)); r = np.random.default_rng(0); D = []
            for _ in range(2000):
                q = [te[i] for i in r.integers(0, len(te), len(te))]; D.append((score(q, waits(q, th, a, b, key))[0] - score(q, [fixed] * len(q))[0], score(q, waits(q, th, a, b, key))[1] - fixed))
            D = np.percentile(np.array(D), (2.5, 97.5), 0)
            A.log(f'   {lab:14s} one wait {fixed:.1f} s: cut {f[0]:.0f}%  |  {a:.2f} s if log P(end) > {th:.2f}, else {b:.2f} s: cut {v[0]:.0f}%, mean wait {v[1]:.2f} s; '
                  f'change {v[0] - f[0]:+.0f} points [{D[0][0]:+.0f}, {D[1][0]:+.0f}], {v[1] - fixed:+.2f} s [{D[0][1]:+.2f}, {D[1][1]:+.2f}]')


if __name__ == '__main__':
    if sys.argv[1] == 'policy': policy(); sys.exit()
    if sys.argv[1] == 'asr': asr(sys.argv[2])
    elif sys.argv[1] == 'read': read(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6)
    else: report()
