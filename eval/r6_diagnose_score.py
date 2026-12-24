"""Score the TRUE sentence with the parts of the beam's score, and record what the parts say token by token.

Per clip, for the truth and for the app's first guess: every part's log-probability per word piece, the CTC total, and
for each piece of the first guess whether each decoder's own favourite was that piece. Also what each CTC head reads
alone (greedy) with its confidence per frame, and the frames the CTC heads give to each piece of the truth and of the
guess (forced alignment on the mean of both heads). Uses cached encoder outputs; resumes; about 1 GB, 1 thread.

    /home/user/data/locks/lane.sh short python eval/r6_diagnose_score.py
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.r6_diagnose_lib import D, SPLITS, nbest, encodings, rows, fused
from eval.mbr_lib import load_decoders
from eval.hush_tf import HushTF

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
OUT = f'{D}/truth.jsonl'; done = rows(OUT); nb = nbest()


def viterbi(lp, toks):
    """First and last frame of each token on the best CTC path. lp (T, V)."""
    T = lp.shape[0]; ext = [0]
    for t in toks: ext += [t, 0]
    S = len(ext); e = lp[:, ext]; d = torch.full((S,), -1e9); d[0] = e[0, 0]
    if S > 1: d[1] = e[0, 1]
    bp = torch.zeros(T, S, dtype=torch.long)
    for t in range(1, T):
        a = d; b = torch.full_like(d, -1e9); b[1:] = d[:-1]; c = torch.full_like(d, -1e9)
        for s in range(3, S, 2):
            if ext[s] != ext[s - 2]: c[s] = d[s - 2]
        m, k = torch.stack([a, b, c]).max(0); d = m + e[t]; bp[t] = k
    s = S - 1 if S == 1 or d[S - 1] >= d[S - 2] else S - 2
    span = {}
    for t in range(T - 1, -1, -1):
        if s % 2: span[(s - 1) // 2] = (t, span.get((s - 1) // 2, (0, t))[1])
        s -= int(bp[t, s])
    return [span.get(k, (-1, -1)) for k in range(len(toks))]


@torch.no_grad()
def main():
    rec, _ = load_decoders(20); tf = HushTF(rec); eos = tf.eos
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    lm = rec.beam_search.scorers['lm']; names = rec.token_list
    f = open(OUT, 'a')
    for split, ids in SPLITS.items():
        if all(i in done for i in ids): continue
        encs = encodings(split)
        for i in ids:
            if i in done: continue
            t0 = time.time(); r = nb[i]; e = [x.clone() for x in encs[i]]
            hyp = r['hyps'][0]; same = next((h for h in r['all'] if h['text'] == r['ref']), None)
            seqs = dict(ref=tf.ids(r['ref']), hyp=hyp['toks'])
            out = dict(i=i, ref=r['ref'], hyp=hyp['text'])
            ctc = [m.ctc.log_softmax(x.unsqueeze(0))[0] for m, x in zip((rec.model, rec.model2), e)]
            for name, toks in seqs.items():
                y = torch.tensor([[eos] + toks]); tgt = torch.tensor(toks + [eos]); mask = subsequent_mask(len(toks) + 1).unsqueeze(0)
                o = dict(toks=toks, pieces=[names[t] for t in toks]); sc = {}
                for k, m, x in (('decoder', rec.model, e[0]), ('decoder2', rec.model2, e[1])):
                    lp = m.decoder(y, mask, x.unsqueeze(0), None)[0][0].log_softmax(-1)
                    p = lp.gather(1, tgt[:, None])[:, 0]; o[k] = [round(v, 3) for v in p.tolist()]
                    o[k + '_top'] = [round(v, 3) for v in lp.max(1).values.tolist()]
                    o[k + '_rank'] = (lp > p[:, None]).sum(1).tolist(); sc[k] = float(p.sum())
                h, _ = lm.encoder(lm.embed(y), mask); lp = lm.decoder(h)[0].log_softmax(-1)
                p = lp.gather(1, tgt[:, None])[:, 0]; o['lm'] = [round(v, 3) for v in p.tolist()]; sc['lm'] = float(p.sum())
                for k, c, x in (('ctc', rec.model.ctc, e[0]), ('ctc2', rec.model2.ctc, e[1])):
                    sc[k] = float(tf._ctc(c, x, [toks])[0]) if toks else float(ctc[k == 'ctc2'][:, 0].sum())
                o['sc'] = {k: round(v, 4) for k, v in sc.items()}; o['fused'] = round(fused(sc), 4)
                o['span'] = viterbi((ctc[0] + ctc[1]) / 2, toks)
                out['T' if name == 'ref' else 'H'] = o
            out['beam_hyp'] = hyp['beam']['fused']; out['beam_ref'] = same['beam'].get('fused') if same else None
            for k, c in zip(('ctc', 'ctc2'), ctc):
                m, g = c.max(1); g = g.tolist(); ded = [t for n, t in enumerate(g) if t and (n == 0 or g[n - 1] != t)]
                out[k + '_greedy'] = rec.tokens_to_text(ded + [eos]) if ded else ''
                out[k + '_frame'] = [[t, round(v, 3)] for t, v in zip(g, m.exp().tolist())]
            f.write(json.dumps(out) + '\n'); f.flush()
            if i % 20 == 0: print(i, round(time.time() - t0, 2), 's', out['beam_hyp'], out['H']['fused'], out['T']['fused'], '|', r['ref'], '|', hyp['text'], flush=True)


if __name__ == '__main__': main()
