"""Is the search too narrow? (a) Beam 60 instead of 20 on every wrongly read clip and 60 random right ones, otherwise the app's
search. (b) --patch: put the truth into the first guess place by place (all combinations) and score them: a mixture of guess
and truth that scores higher is a search error too, even where the whole truth scores lower. Resumes.

    /home/user/data/locks/lane.sh long  python eval/r6_diagnose_wide.py
    /home/user/data/locks/lane.sh short python eval/r6_diagnose_wide.py --patch
"""
import sys, os, json, time, argparse, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_diagnose_lib import *
from eval.mbr_lib import load_decoders, hyps_of, score_all
from eval.hush_tf import HushTF
ap = argparse.ArgumentParser(); ap.add_argument('--beam', type=int, default=60); ap.add_argument('--patch', action='store_true'); a = ap.parse_args()
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
T = rows(f'{D}/truth.jsonl'); wrong = [i for i in T if T[i]['hyp'] != T[i]['ref']]; right = [i for i in T if T[i]['hyp'] == T[i]['ref']]
todo = wrong + ([] if a.patch else np.random.default_rng(0).permutation(right)[:60].tolist())
out = f'{D}/patch.jsonl' if a.patch else f'{D}/beam{a.beam}.jsonl'; done = rows(out); todo = [i for i in todo if i not in done]
if not todo: sys.exit('done')
rec, _ = load_decoders(20 if a.patch else a.beam); tf = HushTF(rec); encs = {}
for s in 'ABC': encs.update(encodings(s))
with open(out, 'a') as f, torch.no_grad():
    for i in todo:
        e1, e2 = (x.clone() for x in encs[i]); t = time.time()
        if a.patch:
            ref, hyp = T[i]['ref'].split(), T[i]['hyp'].split(); rs = regions(ref, hyp)[:7]
            texts = []
            for m in itertools.product((0, 1), repeat=len(rs)):
                w, p = [], 0
                for use, (x, y, _, q) in zip(m, rs): w += hyp[p:q] + (x if use else y); p = q + len(y)
                texts.append(' '.join(w + hyp[p:]))
            pt = [s for k in range(0, len(texts), 32) for s in score_all(rec, [tf.ids(x) for x in texts[k:k + 32]], e1, e2)]; sc = [fused(s) for s in pt]
            f.write(json.dumps(dict(i=i, texts=texts, sc=[round(x, 3) for x in sc], parts=[{k: round(v, 3) for k, v in s.items()} for s in pt])) + '\n')
        else:
            rec._set_second(e2); h = hyps_of(rec, rec.beam_search(e1))
            f.write(json.dumps(dict(i=i, hyps=[(x['text'], round(x['score'], 3)) for x in h[:40]], sec=round(time.time() - t, 2))) + '\n')
        f.flush()
print('finished', len(todo))
