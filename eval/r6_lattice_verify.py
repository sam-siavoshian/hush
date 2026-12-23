"""New evidence about the video for today's first sentences (top 20 of the beam list), to be tested as a verifier.
Every feature is a log-probability-like number per sentence; both models (suffix 1, 2). Resumable.
    lane.sh short .venv/bin/python eval/r6_lattice_verify.py --split A
Writes OUT/ver_<split>.pkl: {clip: {texts, spans, F: {name: array}, W: {name: list of per-word arrays}}}

  d, lm, c     today's scores (decoder, language model, CTC), per word for the first two
  fit          forced alignment of the sentence against the best free CTC reading, per word (<= 0)
  dur          frames of each word (alignment of model 1); gap: frames given to no word
  half         the sentence cut in two at one frame; each half scored by the decoder on its half of the video alone
  own          each word scored while the decoder may look only at that word's own frames (+-2)
  blind        each word scored while the decoder may NOT look at that word's own frames (+-2)
  null         the decoder with a video that says nothing (every frame = the clip's mean): its own language prior
"""
import sys, os, time, argparse, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_lattice_feat import force_align, word_spans, half_scores


def decoder_pass(sc, m, e, part, mem_mask=None):
    """Per-piece log-probabilities (with <eos>) of one decoder. mem_mask: (n, L, T) bool, which frames each piece may see."""
    inp, tgt, valid, mask = sc._batch(part); n = len(part); d = m.decoder
    h = d.after_norm(d.decoders(d.embed(inp), mask, e.unsqueeze(0).expand(n, *e.shape), mem_mask)[0])
    lp = d.output_layer(h[valid]).log_softmax(-1).gather(1, tgt[valid].unsqueeze(1))[:, 0]
    return [x.numpy().copy() for x in lp.split([len(t) + 1 for t in part])]


def main():
    import torch
    from eval.r6_lattice_lib import OUT, Data, scorer
    from eval.r6_lattice_words import flat, to_words
    ap = argparse.ArgumentParser(); ap.add_argument('--split', default='A'); ap.add_argument('--top', type=int, default=20); ap.add_argument('--budget', type=float, default=660); ap.add_argument('--limit', type=int, default=999)
    a = ap.parse_args(); torch.set_num_threads(1); T0 = time.time()
    path = f'{OUT}/ver_{a.split}.pkl'; done = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
    D = Data(a.split); sc = scorer(); starts = [u.startswith('▁') for u in sc.rec.token_list]
    def save(): pickle.dump(done, open(path + '.tmp', 'wb')); os.replace(path + '.tmp', path)
    for c in D.clips[:a.limit]:
        i = c['i']
        if i in done: continue
        if time.time() - T0 > a.budget: break
        with torch.no_grad():
            t0 = time.time(); enc = D.enc(i); sc.set_input(enc); T = len(enc[0])
            H = [h for h in c['hyps'][:a.top] if h['toks']]; W = [to_words(h['toks'], starts) for h in H]; toks = [flat(w) for w in W]
            lp = {k: v.numpy() for k, v in sc.ctc_lp.items()}; al = {k: force_align(lp[k], toks) for k in lp}
            ok = [n for n in range(len(H)) if al['1'][n] is not None and al['2'][n] is not None]
            H, W, toks = ([x[n] for n in ok] for x in (H, W, toks)); al = {k: [v[n] for n in ok] for k, v in al.items()}
            S = sc.score(toks); at = [np.cumsum([0] + [len(w) for w in ws]) for ws in W]
            per = lambda v, n: np.array([v[at[n][w]:at[n][w + 1]].sum() for w in range(len(W[n]))] + [v[at[n][-1]:].sum()], np.float32)   # last: <eos>
            words = {k: [per(s[k], n) for n, s in enumerate(S)] for k in ('d1', 'd2', 'lm')}
            F = {k: np.array([s[k] for s in S], np.float32) for k in ('c1', 'c2')}
            spans = {k: [word_spans(x[0], ws) for x, ws in zip(al[k], W)] for k in al}
            for k in al:
                free = lp[k].max(1); words['fit' + k] = []
                for (p, em), sp in zip(al[k], spans[k]):
                    b = [0] + [(sp[w][1] + sp[w + 1][0] + 1) // 2 for w in range(len(sp) - 1)] + [T]
                    words['fit' + k].append(np.array([(em - free)[b[w]:b[w + 1]].sum() for w in range(len(sp))], np.float32))
            L = max(map(len, toks)) + 1
            for name, m, e in sc.inputs:
                own = torch.zeros(len(toks), L, T, dtype=torch.bool); blind = torch.ones_like(own)
                for n, sp in enumerate(spans[name]):
                    for w, (x, y) in enumerate(sp):
                        x, y = max(0, x - 2), min(T, y + 3); r = slice(at[n][w], at[n][w + 1])
                        own[n, r, x:y] = True
                        if y - x < T: blind[n, r, x:y] = False
                    own[n, at[n][-1]:, max(0, sp[-1][0] - 2):] = True     # <eos>: the last word's frames and what follows
                for key, mm, mem in (('own', own, e), ('blind', blind, e), ('null', None, e.mean(0, keepdim=True).expand(T, -1).contiguous())):
                    r = decoder_pass(sc, m, mem, toks, mm); words[key + name] = [per(v, n) for n, v in enumerate(r)]
            sp0 = spans['1'][0]; cuts = [(sp0[w][1] + sp0[w + 1][0] + 1) // 2 for w in range(len(sp0) - 1)]
            F['half1'] = np.array([v.sum() for v in words['d1']]); F['half2'] = np.array([v.sum() for v in words['d2']])
            if cuts:
                cut = min(cuts, key=lambda t: abs(t - T / 2)); F['half1'] = np.zeros(len(H)); F['half2'] = np.zeros(len(H))
                nl = [sum((s[0] + s[1]) / 2 < cut for s in sp) for sp in spans['1']]
                for sents, sl in (([toks[n][:at[n][k]] for n, k in enumerate(nl)], slice(0, cut + 1)), ([toks[n][at[n][k]:] for n, k in enumerate(nl)], slice(max(cut - 1, 0), None))):
                    u = list(dict.fromkeys(map(tuple, sents))); sc.set_input((enc[0][sl].clone(), enc[1][sl].clone())); r = dict(zip(u, half_scores(sc, u)))
                    for n, s in enumerate(sents): F['half1'][n] += r[tuple(s)][0]; F['half2'][n] += r[tuple(s)][1]
            done[i] = dict(texts=[h['text'] for h in H], score=[h['score'] for h in H], spans=spans['1'], T=T, F=F, W=words, sec=time.time() - t0)
        if len(done) % 20 == 0: save(); print(len(done), round(np.mean([x['sec'] for x in done.values()]), 2), 's per clip', flush=True)
    save(); print('done', len(done), 'of', len(D.clips))


if __name__ == '__main__': main()
