"""Do silent lips carry the sentence even when Hush cannot write it down? Matching instead of open reading. No training.

  uv run python eval/sonispeech_match.py            # after eval/sonispeech.py; stop and start again as you like

For every test sentence (silent, then aloud as a control) the lip model scores a list of candidate texts, the true one among
them: the 100 test texts, then all texts found in the cache (about 1,000). Is the true one first?
  plain   the loss of the text given the clip
  prior   the same, minus the text's mean loss on 5 OTHER silent clips: what the model thinks of the text without these lips
Not yet run on the real corpus by its author. No leak: the 5 clips are fixed beforehand (the first sentences of a silent TRAINING session that is not tested), they are
silent for both modes, their true texts are never used, and texts equal to theirs are taken out of the candidates. No test clip is ever
used for a prior. "Same length" compares only texts with exactly as many word pieces as the true one, so length cannot help.
Then Hush's own 10 best guesses are put in a new order with the prior subtracted; the strength is chosen on one session and
tested on the other. Original models; everything stays in ~/.cache/hush-sonispeech."""
import argparse, collections, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch

TEST = ('eval_013', 'train_115'); W = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0); N_PRIOR = 5


@torch.no_grad()
def losses(model, enc, Y, batch=64):
    """Attention loss of every text (lists of word pieces) given one clip's encoder output."""
    import torch.nn.functional as F
    from espnet.nets.pytorch_backend.transformer.mask import target_mask
    out = np.zeros(len(Y)); order = sorted(range(len(Y)), key=lambda i: len(Y[i]))
    for a in range(0, len(Y), batch):
        ix = order[a:a + batch]; L = max(len(Y[i]) for i in ix) + 1
        x = torch.full((len(ix), L), model.eos); y = torch.full((len(ix), L), -1); x[:, 0] = model.sos
        for k, i in enumerate(ix):
            s = torch.tensor(Y[i]); x[k, 1:len(s) + 1] = s; y[k, :len(s)] = s; y[k, len(s)] = model.eos
        p, _ = model.decoder(x, target_mask(x, -1), enc[None].expand(len(ix), -1, -1), None)
        out[ix] = F.cross_entropy(p.transpose(1, 2), y, ignore_index=-1, reduction='none').sum(1).numpy()
    return out


def matched(D, true, group=None):
    """Share of rows whose true column has the lowest value; group: compare only columns of the same group. -> hits, chance"""
    h, c = [], []
    for i, t in enumerate(true):
        k = np.arange(D.shape[1]) if group is None else np.nonzero(group == group[t])[0]
        if len(k) > 1: h.append(D[i, t] <= D[i, k].min()); c.append(1 / len(k))
    return np.array(h, float), np.array(c)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', default='~/.cache/hush-sonispeech'); a = ap.parse_args(); D = os.path.expanduser(a.dir)
    from hush.adapt import Tokenizer, normalize_text
    from hush.trainer import word_errors
    S = {os.path.basename(f)[:-5]: [dict(r, ref=normalize_text(r['text'])) for r in json.load(open(f))] for f in sorted(glob.glob(f'{D}/*_*_*.json'))}
    for m in ('silent', 'voiced'):
        for t in TEST:
            if f'{m}_{t}' not in S: sys.exit(f'{m}_{t} is missing. Run eval/sonispeech.py on the zip first.')
    spare = next((k for k in S if k.startswith('silent_train') and k[7:] not in TEST and sum(r['file'] is not None for r in S[k]) >= N_PRIOR), None)
    if spare is None: sys.exit('A silent session that is not tested is needed for the prior. Run: eval/sonispeech.py ZIP --prepare')
    prior = [r for r in S[spare] if r['file']][:N_PRIOR]; taken = {r['ref'] for r in prior}
    clips = {m: [r for t in TEST for r in S[f'{m}_{t}'] if r['file'] and r['ref'] and r['ref'] not in taken] for m in ('silent', 'voiced')}
    first = list(dict.fromkeys(r['ref'] for m in clips for r in clips[m])); rest = list(dict.fromkeys(r['ref'] for k in S for r in S[k] if r['ref'] and r['ref'] not in taken))
    T = first + [t for t in rest if t not in set(first)]
    print(f'{len(first)} test texts, {len(T)} candidate texts in all; prior from the first {N_PRIOR} clips of {spare}', flush=True)
    from sonispeech import recognizer
    rec = recognizer(); tok = Tokenizer(rec.token_list); Y = [tok(t) for t in T]; n = np.array(list(map(len, Y))); enc1 = lambda e: e[0] if isinstance(e, tuple) else e
    import hashlib
    key = hashlib.md5('\n'.join(T).encode()).hexdigest()[:8]; keep = f'{D}/match_{key}'; os.makedirs(keep, exist_ok=True)

    def saved(name, f):                                    # one small file per clip, so a stopped run goes on
        p = f'{keep}/{name}.npy'
        if not os.path.exists(p): np.save(p[:-4] + '.tmp.npy', f()); os.replace(p[:-4] + '.tmp.npy', p)
        return np.load(p)
    load = lambda r: np.load(f'{D}/{r["file"]}'); E = [enc1(rec.encode(load(r))) for r in prior]; t0 = time.time()
    P = np.mean([saved('prior_' + r['file'][:-4], lambda: losses(rec.model, e, Y)) for r, e in zip(prior, E)], 0)
    lines = []

    def say(s): lines.append(s); print(s, flush=True)
    for m, name in (('silent', 'silent'), ('voiced', 'aloud')):
        M = []
        for i, r in enumerate(clips[m]):
            M.append(saved(r['file'][:-4], lambda: losses(rec.model, enc1(rec.encode(load(r))), Y))); print(f'\r  {name}: {i + 1}/{len(clips[m])} ({time.time() - t0:.0f} s) ', end='', flush=True)
        print(); M = np.stack(M); true = [T.index(r['ref']) for r in clips[m]]
        for k in dict.fromkeys((len(first), len(T))):
            for how, X in (('plain', M), ('prior', M - P)):
                h, _ = matched(X[:, :k], true); g, c = matched(X[:, :k], true, n[:k])
                b = np.percentile(h[np.random.default_rng(0).integers(0, len(h), (4000, len(h)))].mean(1), [2.5, 97.5])
                say(f'{name:<6} among {k:>4} texts, {how}: true text first {100 * h.mean():5.1f}% [{100 * b[0]:.0f}, {100 * b[1]:.0f}] of {len(h)} (chance {100 / k:.1f}%)' + (f'; same length only {100 * g.mean():5.1f}% of {len(g)} (chance {100 * c.mean():.0f}%)' if len(g) else ''))
    # Hush's own 10 best guesses in a new order
    f = f'{D}/match_nbest.jsonl'; done = {}
    if os.path.exists(f):
        for l in open(f):
            try: r = json.loads(l); done[r['file']] = r
            except ValueError: pass
    with open(f, 'a') as out:
        for i, r in enumerate(clips['silent']):
            if r['file'] not in done:
                nb = [h for h in rec(load(r), nbest=10) if tok(h['text'])]; ys = [tok(h['text']) for h in nb]
                pr = np.mean([losses(rec.model, e, ys) for e in E], 0) if nb else []
                done[r['file']] = dict(file=r['file'], half=r['session'][7:], words=len(r['ref'].split()), score=[h['score'] for h in nb], prior=list(map(float, pr)), errors=[word_errors(r['ref'], normalize_text(h['text'])) for h in nb])
                out.write(json.dumps(done[r['file']]) + '\n'); out.flush()
            print(f'\r  own guesses: {i + 1}/{len(clips["silent"])} ({time.time() - t0:.0f} s) ', end='', flush=True)
    print(); R = [done[r['file']] for r in clips['silent']]
    pick = lambda r, w: r['errors'][int(np.argmax(np.array(r['score']) + w * np.array(r['prior'])))] if r['errors'] else r['words']
    best = {h: min(W, key=lambda w: (sum(pick(r, w) for r in R if r['half'] == h), w)) for h in TEST}; other = dict(zip(TEST, TEST[::-1]))
    e = np.array([(r['errors'][0] if r['errors'] else r['words'], pick(r, best[other[r['half']]]), min(r['errors'] or [r['words']]), r['words']) for r in R], float)
    g = np.random.default_rng(0).integers(0, len(e), (4000, len(e))); d = np.percentile(100 * (e[g, 1] - e[g, 0]).sum(1) / e[g, 3].sum(1), [2.5, 97.5]); q = 100 * e[:, :3].sum(0) / e[:, 3].sum()
    say(f'silent, own 10 guesses: first guess {q[0]:.1f}% of words wrong; re-ordered with the prior {q[1]:.1f}% (change {q[1] - q[0]:+.1f} [{d[0]:+.1f}, {d[1]:+.1f}], strengths {", ".join(str(best[other[h]]) for h in TEST)}); best of the 10 {q[2]:.1f}%')
    print('\n===== Result (paste from here) =====\n' + '\n'.join(lines) + f'\n{time.time() - t0:.0f} s in this run. One speaker: the intervals cover sentences, not people.\n===== to here =====')


if __name__ == '__main__':
    main()
