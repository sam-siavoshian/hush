"""Score Hush's candidate sentences with a third model, and get the third model's own candidates.

  third  per clip: third-model encoder once; its attention-decoder and CTC log-likelihoods of every candidate of the
         cached Hush lists (/home/user/data/mbr/nbest_*: fused beam 20 plus each model's own beam, the ~60 per clip
         that carry teacher-forced Hush scores); its own beam search (beam 10, decoder + 0.1 CTC, no LM, top 10).
  cross  this model's scores for the own candidates of the other third models (--others a,b), for combinations
  hush   Hush's teacher-forced scores (both decoders, both CTC heads, LM; eval/mbr_lib.score_all on the cached
         encoder outputs) for the third model's own candidates that Hush's lists do not contain.
Both resume after a crash. Output: /home/user/data/models3/scores/{model}_{split}.jsonl and hush_{model}_{split}.jsonl

  OMP_WAIT_POLICY=PASSIVE python eval/third_score.py third --model braven --split A --threads 2
  OMP_WAIT_POLICY=PASSIVE python eval/third_score.py hush  --model braven --split A
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval import third_lib as T

ap = argparse.ArgumentParser(); ap.add_argument('step', choices=['third', 'hush', 'cross']); ap.add_argument('--model', default='braven')
ap.add_argument('--split', default='A'); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--beam', type=int, default=10)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--others', default='')
a = ap.parse_args(); torch.set_num_threads(a.threads)
cached = T.hush_lists(a.split)
out3 = f'{T.OUT}/{a.model}_{a.split}.jsonl'

if a.step == 'third':
    done = T.read_jsonl(out3); m = None
    with open(out3, 'a') as f:
        for i, v, ref in T.clips(a.split)[:a.limit or None]:
            if i in done: continue
            m = m or T.load(a.model)
            texts = [u['text'] for u in cached[i]['hyps'] if 'sc' in u and u['text'].strip()]
            t0 = time.time(); enc = m.encode(v); t1 = time.time()
            s = m.score(enc, texts); t2 = time.time()
            own = [t for t in m.nbest(enc, beam=a.beam, n=10) if t.strip()]; t3 = time.time()
            new = [t for t in own if t not in set(texts)]
            s2 = m.score(enc, new) if new else ([], [], [])
            sc = {t: [round(x, 4), round(y, 4), n] for t, x, y, n in zip(texts + new, s[0] + s2[0], s[1] + s2[1], s[2] + s2[2])}
            f.write(json.dumps(dict(i=i, ref=ref, frames=len(v), own=own, ctc_greedy=m.ctc_greedy(enc), sc=sc, n_scored=len(texts),
                                    enc_s=round(t1 - t0, 3), score_s=round(t2 - t1, 3), beam_s=round(t3 - t2, 3))) + '\n'); f.flush()
            print(i, f'enc {t1 - t0:.2f}s score {len(texts)} in {t2 - t1:.2f}s own-beam {t3 - t2:.2f}s |', ref, '|', own[0] if own else '', flush=True)
elif a.step == 'cross':   # this model's scores for the own candidates of other third models (to combine several models)
    outx = f'{T.OUT}/{a.model}_{a.split}_x.jsonl'; done = T.read_jsonl(outx); m = None
    mine = T.read_jsonl(out3); others = [T.read_jsonl(f'{T.OUT}/{o}_{a.split}.jsonl') for o in a.others.split(',')]
    with open(outx, 'a') as f:
        for i, v, ref in T.clips(a.split)[:a.limit or None]:
            if i in done or i not in mine: continue
            new = list(dict.fromkeys(t for o in others for t in o.get(i, {}).get('own', []) if t not in mine[i]['sc']))
            sc = {}
            if new:
                m = m or T.load(a.model)
                s = m.score(m.encode(v), new)
                sc = {t: [round(x, 4), round(y, 4), n] for t, x, y, n in zip(new, *s)}
            f.write(json.dumps(dict(i=i, sc=sc)) + '\n'); f.flush()
            print(i, len(new), flush=True)
else:
    from eval.mbr_lib import load_decoders, score_all
    from eval.hush_tf import HushTF
    third = T.read_jsonl(out3); outh = f'{T.OUT}/hush_{a.model}_{a.split}.jsonl'; done = T.read_jsonl(outh)
    encs = T.hush_encodings(a.split)
    rec, _ = load_decoders(20); tf = HushTF(rec)
    with open(outh, 'a') as f, torch.no_grad():
        for i in sorted(third):
            if i in done: continue
            have = {u['text'] for u in cached[i]['hyps'] if 'sc' in u}
            new = [t for t in third[i]['own'] if t not in have]
            sc = score_all(rec, [tf.ids(t) for t in new], encs[i][0].clone(), encs[i][1].clone()) if new else []
            f.write(json.dumps(dict(i=i, sc={t: s for t, s in zip(new, sc)})) + '\n'); f.flush()
            print(i, len(new), flush=True)
