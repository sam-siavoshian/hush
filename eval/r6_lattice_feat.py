"""Word-level evidence for the judge: for the best sentences of each clip's pool (eval/r6_lattice_gen.py), what a beam
search cannot see but a finished sentence can. Resumable.
    lane.sh short .venv/bin/python eval/r6_lattice_feat.py --split A
Writes OUT/feat_<split>.pkl: {clip: {texts, F: (sentences, features)}}; feature names in NAMES.

  fit1, fit2   how much worse the sentence explains the frames than the best free CTC reading, summed over words
               (forced alignment, word by word); worst1, worst2: the same for its worst word
  dur          squared surprise of each word's length in frames given its phones (alignment of model 1), summed
  gap          frames given to no word: before, between and after words (log)
  low          per word, the lower of the two decoders, summed;  apart: the decoders' disagreement per word, summed
  halves1, 2   the sentence cut in two at a fixed frame and each half scored alone by a decoder that sees only that half
               of the video, so a half cannot lean on the words before it
"""
import sys, os, time, argparse, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

NAMES = ['d1', 'd2', 'c1', 'c2', 'lm', 'words', 'pieces', 'fit1', 'fit2', 'worst1', 'worst2', 'low', 'apart', 'halves1', 'halves2', 'gap']


def force_align(lp, toks):
    """Viterbi alignment of piece lists to CTC frames, all at once. lp: (T, V) numpy; toks: lists.
    Returns per sentence (path score per piece incl. the blanks after it, first frame, last frame) arrays, or None."""
    T = lp.shape[0]; n = len(toks); S = max(2 * len(t) + 1 for t in toks)
    ext = np.zeros((n, S), int); ends = np.array([2 * len(t) + 1 for t in toks])
    for k, t in enumerate(toks): ext[k, 1:2 * len(t):2] = t
    em = lp[:, ext]                                                   # (T, n, S)
    skip = np.zeros((n, S), bool); skip[:, 3::2] = ext[:, 3::2] != ext[:, 1:-2:2]
    a = np.full((n, S), -1e9); a[:, 0] = em[0, :, 0]; a[:, 1] = em[0, :, 1]; back = np.zeros((T, n, S), np.int8)
    for t in range(1, T):
        c = np.stack([a, np.pad(a, ((0, 0), (1, 0)), constant_values=-1e9)[:, :-1], np.where(skip, np.pad(a, ((0, 0), (2, 0)), constant_values=-1e9)[:, :-2], -1e9)])
        back[t] = c.argmax(0); a = c.max(0) + em[t]
    out = []
    for k in range(n):
        e = ends[k]; s = e - 1 if a[k, e - 1] >= a[k, e - 2] else e - 2
        if a[k, s] < -1e8: out.append(None); continue
        path = np.zeros(T, int)
        for t in range(T - 1, -1, -1): path[t] = s; s -= back[t, k, s]
        out.append((path, em[np.arange(T), k, path]))
    return out


def word_spans(path, words):
    """Frames [first, last] of each word (list of piece lists) from an alignment path."""
    sp, p = [], 0
    for w in words:
        fr = np.flatnonzero((path >= 2 * p + 1) & (path <= 2 * (p + len(w)) - 1)); sp.append((fr[0], fr[-1])); p += len(w)
    return sp


def main():
    import torch
    from eval.r6_lattice_lib import OUT, Data, scorer
    from eval.r6_lattice_words import flat
    ap = argparse.ArgumentParser(); ap.add_argument('--split', default='A'); ap.add_argument('--tag', default='full'); ap.add_argument('--top', type=int, default=60); ap.add_argument('--budget', type=float, default=660)
    a = ap.parse_args(); torch.set_num_threads(1); T0 = time.time()
    path = f'{OUT}/feat_{a.split}.pkl'; done = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
    G = pickle.load(open(f'{OUT}/gen_{a.tag}_{a.split}.pkl', 'rb')); D = Data(a.split); sc = scorer()
    def save(): pickle.dump(done, open(path + '.tmp', 'wb')); os.replace(path + '.tmp', path)
    for c in D.clips:
        i = c['i']
        if i in done or i not in G: continue
        if time.time() - T0 > a.budget: break
        t0 = time.time(); e1, e2 = D.enc(i); sc.set_input((e1, e2)); P = [e for e in G[i]['pool'] if e['words']][:a.top]
        lp = {k: v.numpy() for k, v in sc.ctc_lp.items()}; free = {k: v.max(1) for k, v in lp.items()}
        al = {k: force_align(lp[k], [flat(e['words']) for e in P]) for k in lp}
        keep = [n for n in range(len(P)) if al['1'][n] is not None and al['2'][n] is not None]; P = [P[n] for n in keep]; al = {k: [v[n] for n in keep] for k, v in al.items()}
        spans = [word_spans(x[0], e['words']) for x, e in zip(al['1'], P)]
        # cut at the word boundary of the best sentence nearest the middle (between the two words' frames)
        cuts = [(spans[0][w][1] + spans[0][w + 1][0] + 1) // 2 for w in range(len(spans[0]) - 1)]; Tn = len(e1); cut = min(cuts, key=lambda t: abs(t - Tn / 2)) if cuts else None
        half = {}
        if cut is not None:
            L = [[w for w, s in zip(e['words'], sp) if (s[0] + s[1]) / 2 < cut] for e, sp in zip(P, spans)]
            R = [list(e['words'][len(l):]) for e, l in zip(P, L)]
            for sents, sl in ((L, slice(0, cut + 1)), (R, slice(max(cut - 1, 0), None))):
                u = list(dict.fromkeys(tuple(flat(s)) for s in sents)); sc.set_input((e1[sl], e2[sl]))
                r = dict(zip(u, half_scores(sc, u)))
                for n, s in enumerate(sents):
                    x = r[tuple(flat(s))]; half[n] = np.add(half.get(n, 0.0), x)
        rows, durs = [], []
        for n, e in enumerate(P):
            s = e['s']; at = np.cumsum([0] + [len(w) for w in e['words']]); W = len(e['words'])
            dw = [np.array([s[k][at[w]:at[w + 1]].sum() for w in range(W)]) for k in ('d1', 'd2')]
            fit = []
            for k in ('1', '2'):
                p, em = al[k][n]; loss = free[k] - em; sp = word_spans(p, e['words']); b = [0] + [(sp[w][1] + sp[w + 1][0] + 1) // 2 for w in range(W - 1)] + [len(p)]
                fit.append(np.array([loss[b[w]:b[w + 1]].sum() for w in range(W)]))
            sp = spans[n]; g = [sp[0][0]] + [sp[w + 1][0] - sp[w][1] - 1 for w in range(W - 1)] + [Tn - 1 - sp[-1][1]]
            h = half.get(n, np.array([s['d1'].sum(), s['d2'].sum()]))
            rows.append([s['d1'].sum(), s['d2'].sum(), s['c1'], s['c2'], s['lm'].sum(), W, at[-1], -fit[0].sum(), -fit[1].sum(), -fit[0].max(), -fit[1].max(),
                         np.minimum(*dw).sum(), -np.abs(dw[0] - dw[1]).sum(), h[0], h[1], -np.log1p(np.array(g, float)).sum()])
            durs.append([x[1] - x[0] + 1 for x in sp])
        done[i] = dict(texts=[e['text'] for e in P], F=np.array(rows, np.float32), dur=durs, how=[e['how'] for e in P], T=Tn, sec=time.time() - t0)
        if len(done) % 20 == 0: save(); print(len(done), round(np.mean([x['sec'] for x in done.values()]), 2), 's per clip', flush=True)
    save(); print('done', len(done), 'of', len(D.clips))


def half_scores(sc, toks):
    """Decoder scores only (no language model, no CTC) of short piece lists on the input that is set."""
    import torch
    out = []
    with torch.no_grad():
        for a in range(0, len(toks), 32):
            part = [list(t) for t in toks[a:a + 32]]; inp, tgt, valid, mask = sc._batch(part); n = len(part); res = []
            for name, m, e in sc.inputs:
                d = m.decoder; h = d.after_norm(d.decoders(d.embed(inp), mask, e.unsqueeze(0).expand(n, *e.shape), None)[0])
                lp = d.output_layer(h[valid]).log_softmax(-1).gather(1, tgt[valid].unsqueeze(1))[:, 0]
                res.append([float(x.sum()) for x in lp.split([len(t) + 1 for t in part])])
            out += [np.array(x) for x in zip(*res)]
    return out


if __name__ == '__main__': main()
