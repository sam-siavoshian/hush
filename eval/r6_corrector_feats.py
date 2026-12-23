"""Features of every candidate of real decodes (eval/r6_corrector_decode.py output), cached, for the selection
methods of eval/r6_corrector_eval.py.

Candidate sets per clip:
  nbest    the beam's ended hypotheses (up to 40), with the beam's own teacher-forced scores
  slots    paths through the word confusion network of the n-best (hush/wordnet.py): uncertain slots take their other
           words; up to --paths new sentences, scored by both lip models (teacher-forced)
  rewrite  the trained corrector's own beam search (eval/r6_corrector_t5.py), scored by both lip models
Features per candidate: lip (0.45/0.45/0.05/0.05 of both decoders and CTCs), lm (beam LM), lmft (fine-tuned beam LM),
t5 (trained corrector's log P(candidate | n-best, text before)), qwen_ctx / qwen_plain (the shipped --context re-ranker).

    python eval/r6_corrector_feats.py --run /home/user/data/corr/real_obdev --t5 /home/user/data/corr/t5_small \
        --lmft /home/user/data/corr/lm_ft/lm_step2000.pth --qwen 1 --out /home/user/data/corr/feats_obdev.jsonl
"""
import argparse, os, sys, json, time, itertools, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch

W = dict(decoder=0.45, decoder2=0.45, ctc=0.05, ctc2=0.05)


def lip(tf):
    return sum(w * tf[k] for k, w in W.items())


def slot_paths(texts, scores, max_paths=30, per_slot=3, uncertain=0.9):
    """New sentences from the word confusion network: product of the top words of uncertain slots, best first by
    the product of slot posteriors."""
    from hush.wordnet import build
    net = build(texts, scores)
    opts = []
    for s in net:
        ws = s['words'][:per_slot] if s['p'] < uncertain else [(s['top'], 1.0)]
        z = sum(p for _, p in ws) or 1.0
        opts.append([(w, math.log(max(p / z, 1e-6))) for w, p in ws])
    beams = [((), 0.0)]
    for o in opts:  # beam over slots instead of the full product
        beams = sorted([(b + ((w,) if w else ()), s + lp) for b, s in beams for w, lp in o], key=lambda x: -x[1])[:max_paths * 3]
    out, seen = [], set(texts)
    for ws, s in beams:
        t = ' '.join(ws)
        if t and t not in seen:
            seen.add(t); out.append(t)
        if len(out) >= max_paths: break
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--t5', default=''); ap.add_argument('--lmft', default=''); ap.add_argument('--qwen', type=int, default=0)
    ap.add_argument('--paths', type=int, default=30); ap.add_argument('--rewrites', type=int, default=5)
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    from eval.mbr_lib import load_decoders, score_all
    from eval.r6_corrector_lm import BeamLM, load_lm
    rec, _ = load_decoders(20)
    blm = BeamLM(lm=rec.beam_search.scorers['lm'])
    ftlm = BeamLM(lm=load_lm(a.lmft)) if a.lmft else None
    t5 = None
    if a.t5:
        from eval.r6_corrector_t5 import Corrector, fmt
        t5 = Corrector(a.t5, threads=a.threads)
    qwen = None
    if a.qwen:
        from hush.llm import NBestRescorer
        qwen = NBestRescorer(verbose=False)
    rows = [json.loads(l) for l in open(a.run + '.jsonl')]
    if a.limit: rows = rows[:a.limit]
    done = {json.loads(l)['name'] for l in open(a.out)} if os.path.exists(a.out) else set()
    with open(a.out, 'a') as f:
        for r in rows:
            if r['name'] in done or not r['hyps']: continue
            enc = torch.load(f'{a.run}_enc/{r["name"]}.pt'); e1, e2 = enc['e1'].float(), enc['e2'].float()
            cands = [dict(text=h['text'], kind='nbest', rank=i, beam=h['score'], lip=lip(h['tf']), lm=h['tf']['lm'])
                     for i, h in enumerate(r['hyps'])]
            sec = {}
            # word-slot paths and rewrites: new sentences, scored by the lip models
            t0 = time.time()
            new = [(t, 'slots') for t in slot_paths([h['text'] for h in r['hyps']], [h['score'] for h in r['hyps']], a.paths)]
            sec['slots'] = time.time() - t0
            nb = [dict(text=c['text'], score=c['beam']) for c in cands[:10]]
            if t5 is not None and a.rewrites:
                t0 = time.time()
                src = fmt(r.get('context', ''), nb)
                have = {c['text'] for c in cands} | {t for t, _ in new}
                for t, _ in t5.generate(src, a.rewrites):
                    t = ' '.join(t.split())
                    if t and t not in have:
                        have.add(t); new.append((t, 'rewrite'))
                sec['rewrite_gen'] = time.time() - t0
            if new:
                t0 = time.time()
                toks = [blm.ids(t) for t, _ in new]
                sc = score_all(rec, toks, e1, e2)
                for (t, kind), s in zip(new, sc):
                    cands.append(dict(text=t, kind=kind, rank=-1, beam=None, lip=lip(s), lm=s['lm']))
                sec['lip_new'] = time.time() - t0
            texts = [c['text'] for c in cands]
            if ftlm is not None:
                t0 = time.time()
                for c, v in zip(cands, ftlm.logprob(texts)): c['lmft'] = float(v)
                sec['lmft'] = time.time() - t0
            if t5 is not None:
                t0 = time.time()
                for c, v in zip(cands, t5.score(fmt(r.get('context', ''), nb), texts)): c['t5'] = float(v)
                sec['t5'] = time.time() - t0
            if qwen is not None:
                t0 = time.time()
                ctx = r.get('context', '')
                top = [c for c in cands if c['kind'] == 'nbest' and c['rank'] < 10]   # what the shipped re-ranker sees
                tt = [c['text'] for c in top]
                pl = qwen.logprobs(tt)
                wc = qwen.logprobs(tt, ctx) if ctx else pl
                for c, x, y in zip(top, wc, pl): c['qwen_ctx'] = float(x); c['qwen_plain'] = float(y)
                sec['qwen'] = time.time() - t0
            f.write(json.dumps(dict(name=r['name'], ref=r['ref'], speaker=r.get('speaker'), context=r.get('context', ''),
                                    cands=cands, sec={k: round(v, 3) for k, v in sec.items()})) + '\n'); f.flush()
            print(r['name'], len(cands), {k: round(v, 2) for k, v in sec.items()}, flush=True)


if __name__ == '__main__':
    main()
