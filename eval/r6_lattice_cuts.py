"""The one new number that looked useful on split A (eval/r6_lattice_judge.py): the sentence cut in two, each part judged by
decoders that see only that part of the video. Here with several cuts per sentence. Resumable.
    lane.sh short .venv/bin/python eval/r6_lattice_cuts.py --split A
Writes OUT/cuts_<split>.pkl: {clip: {texts, cuts: [(fraction of the clip, scores (sentences, 2 models))]}}"""
import sys, os, time, argparse, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_lattice_feat import force_align, word_spans, half_scores
from eval.r6_lattice_lib import OUT, Data, scorer
from eval.r6_lattice_words import flat, to_words
ap = argparse.ArgumentParser(); ap.add_argument('--split', default='A'); ap.add_argument('--top', type=int, default=20); ap.add_argument('--budget', type=float, default=660)
a = ap.parse_args(); torch.set_num_threads(1); T0 = time.time()
path = f'{OUT}/cuts_{a.split}.pkl'; done = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
D = Data(a.split); sc = scorer(); starts = [u.startswith('▁') for u in sc.rec.token_list]
def save(): pickle.dump(done, open(path + '.tmp', 'wb')); os.replace(path + '.tmp', path)
with torch.no_grad():
    for c in D.clips:
        i = c['i']
        if i in done: continue
        if time.time() - T0 > a.budget: break
        t0 = time.time(); enc = D.enc(i); sc.set_input(enc); T = len(enc[0]); H = [h for h in c['hyps'][:a.top] if h['toks']]; W = [to_words(h['toks'], starts) for h in H]
        al = {k: force_align(v.numpy(), [flat(w) for w in W]) for k, v in sc.ctc_lp.items()}
        ok = [n for n in range(len(H)) if al['1'][n] is not None and al['2'][n] is not None]; H, W = [H[n] for n in ok], [W[n] for n in ok]
        spans = [word_spans(al['1'][n][0], w) for n, w in zip(ok, W)]; sp0 = spans[0]
        b = [(sp0[w][1] + sp0[w + 1][0] + 1) // 2 for w in range(len(sp0) - 1)]
        cuts = list(dict.fromkeys(min(b, key=lambda t: abs(t - T * f)) for f in (.5, .25, .75, .375, .625))) if b else []; out = []
        for cut in cuts:
            nl = [sum((s[0] + s[1]) / 2 < cut for s in sp) for sp in spans]; tot = np.zeros((len(H), 2))
            for sents, sl in (([flat(w[:k]) for w, k in zip(W, nl)], slice(0, cut + 1)), ([flat(w[k:]) for w, k in zip(W, nl)], slice(max(cut - 1, 0), None))):
                u = list(dict.fromkeys(map(tuple, sents))); sc.set_input((enc[0][sl].clone(), enc[1][sl].clone())); r = dict(zip(u, half_scores(sc, u)))
                tot += np.array([r[tuple(s)] for s in sents])
            out.append((cut / T, tot))
        done[i] = dict(texts=[h['text'] for h in H], cuts=out, sec=time.time() - t0)
        if len(done) % 20 == 0: save(); print(len(done), round(np.mean([x['sec'] for x in done.values()]), 2), 's per clip', flush=True)
save(); print('done', len(done), 'of', len(D.clips))
