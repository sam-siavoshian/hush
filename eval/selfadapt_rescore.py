"""A two-model teacher without loading two models at once. The app's two-model beam search needs ~3.5 GB and is
slow on a shared CPU; here each model decodes alone (selfadapt_decode.py, mode m1 / m2), then each model scores the
union of both n-best lists (teacher forcing: decoder, CTC and language-model log-probabilities), and the guesses are
re-ranked with the app's weights: 0.9 * mean decoder + 0.1 * mean CTC + 0.3 * LM. One light process per model.

  python eval/selfadapt_rescore.py score --actors M007 --set pool --mode m1 --from m1,m2 --tag m1 [--adapter NAME]
  python eval/selfadapt_rescore.py score --actors M007 --set pool --mode m2 --from m1,m2 --tag m2
  python eval/selfadapt_rescore.py combine --actors M007 --set pool --parts m1,m2 --from m1,m2 --tag vens
       -> dec/{actor}_{set}_vens.jsonl, same format as a decode (scores: decoder, decoder2, ctc, ctc2, lm)
"""
import os, json, argparse, time
import numpy as np, torch, torch.nn.functional as F
from selfadapt_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--actors', default='M007,W040,M005'); ap.add_argument('--set', default='pool')
ap.add_argument('--mode', default='m1'); ap.add_argument('--from', dest='src', default='m1,m2'); ap.add_argument('--tag', required=True)
ap.add_argument('--adapter', default=''); ap.add_argument('--parts', default='m1,m2'); ap.add_argument('--cands', default='')
a = ap.parse_args(); torch.set_num_threads(1)


def union(actor, which, srcs):
    ds = [read_dec(actor, which, s) for s in srcs]
    return {n: list(dict.fromkeys(h['text'] for d in ds for h in d.get(n, {}).get('nbest', []) if h['text'])) for n in ds[0]}, ds


@torch.no_grad()
def score(a):
    from hush.adapt import Tokenizer
    from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
    from espnet.nets.pytorch_backend.transformer.mask import target_mask
    rec = None
    for actor in a.actors.split(','):
        for which in a.set.split(','):
            data = actor_data(actor, which)
            if a.cands:   # candidate sentences from a file (consensus over repeated takes) instead of the clips' own guesses
                hyps = json.load(open(f'{OUT}/labels/{actor}_{a.cands}_cands.json'))['cands']; src = a.cands
                data = [d for d in data if d[0] in hyps]
            else:
                hyps, ds = union(actor, which, a.src.split(',')); src = a.src
                if not all(n in d for n, _, _ in data for d in ds):
                    print(f'{actor} {which}: decodes {a.src} incomplete, skipped'); continue
            p = sc_path(actor, which, a.tag, src); done = read_sc(p)
            todo = [d for d in data if d[0] not in done]
            if not todo: continue
            ad = f'{OUT}/adapters/{actor}_{a.adapter}.pt' if a.adapter else None
            if rec is None or ad:
                rec = make_rec(a.mode, 10, ad); tok = Tokenizer(rec.token_list); m = rec.model; lm = rec.beam_search.scorers['lm']
            t0 = time.time()
            with open(p, 'a') as f:
                for name, crops, ref in todo:
                    enc = rec.encode(crops)
                    logp_ctc = F.log_softmax(m.ctc.ctc_lo(enc.unsqueeze(0)), -1).transpose(0, 1)
                    out, texts = {}, hyps[name]
                    if texts:  # all guesses in one padded batch
                        yss = [tok(t) for t in texts]; n = max(map(len, yss)) + 1
                        ys_in = torch.full((len(yss), n), m.eos); ys_out = torch.full((len(yss), n), m.ignore_id); lm_in = torch.zeros((len(yss), n), dtype=torch.long)
                        for i, ys in enumerate(yss):
                            ys_in[i, 1:len(ys) + 1] = torch.tensor(ys); ys_out[i, :len(ys)] = torch.tensor(ys); ys_out[i, len(ys)] = m.eos
                            lm_in[i, :len(ys) + 1] = ys_in[i, :len(ys) + 1]
                        keep = ys_out != m.ignore_id; tgt = ys_out.clamp(min=0).unsqueeze(-1)
                        ymask = target_mask(torch.where(keep, ys_in, torch.full_like(ys_in, m.ignore_id)), m.ignore_id)
                        pred, _ = m.decoder(ys_in, ymask, enc.unsqueeze(0).expand(len(yss), -1, -1), None)
                        dec = (F.log_softmax(pred, -1).gather(2, tgt).squeeze(-1) * keep).sum(1)
                        h, _ = lm.encoder(lm.embed(lm_in), lm._target_mask(lm_in))
                        lms = (F.log_softmax(lm.decoder(h), -1).gather(2, tgt).squeeze(-1) * keep).sum(1)
                        for i, (text, ys) in enumerate(zip(texts, yss)):
                            ctc = -float(F.ctc_loss(logp_ctc, torch.tensor([ys]), torch.tensor([len(enc)]), torch.tensor([len(ys)]), blank=0, reduction='sum'))
                            out[text] = dict(dec=float(dec[i]), ctc=ctc, lm=float(lms[i]), ntok=len(ys))
                    f.write(json.dumps(dict(name=name, hyps=out)) + '\n'); f.flush()
            print(f'{actor} {which} score {a.tag}: {len(todo)} clips in {time.time() - t0:.0f}s', flush=True)


def combine(a):
    p1, p2 = a.parts.split(',')
    for actor in a.actors.split(','):
        for which in a.set.split(','):
            s1, s2 = read_sc(sc_path(actor, which, p1, a.src)), read_sc(sc_path(actor, which, p2, a.src))
            base = read_dec(actor, which, a.src.split(',')[0])
            if not base or not all(n in s1 and n in s2 for n in base):
                print(f'{actor} {which}: scores incomplete'); continue
            with open(dec_path(actor, which, a.tag), 'w') as f:
                for n, r in base.items():
                    nb = []
                    for text, x in s1[n]['hyps'].items():
                        y = s2[n]['hyps'][text]
                        lmv = 0.5 * (x['lm'] + y['lm'])
                        tot = 0.9 * 0.5 * (x['dec'] + y['dec']) + 0.1 * 0.5 * (max(x['ctc'], -1e4) + max(y['ctc'], -1e4)) + 0.3 * lmv
                        nb.append(dict(text=text, score=tot, ntok=x['ntok'],
                                       scores=dict(decoder=x['dec'], decoder2=y['dec'], ctc=x['ctc'], ctc2=y['ctc'], lm=lmv)))
                    nb.sort(key=lambda h: -h['score'])
                    f.write(json.dumps(dict(name=n, ref=r['ref'], T=r['T'], nbest=nb)) + '\n')
            d = read_dec(actor, which, a.tag)
            print(f'{actor} {which} {a.tag}: WER {wer([d[n]["ref"] for n in d], [d[n]["nbest"][0]["text"] if d[n]["nbest"] else "" for n in d]):.4f}'
                  + ''.join(f' | {s} {wer([x[n]["ref"] for n in x], [x[n]["nbest"][0]["text"] if x[n]["nbest"] else "" for n in x]):.4f}'
                            for s in a.src.split(',') for x in [read_dec(actor, which, s)]))


{'score': score, 'combine': combine}[a.cmd](a)
