"""`--context` on top: re-rank the 10-best lists of eval/plm_run.py runs with the app's NBestRescorer (Qwen2.5-0.5B,
app weights) given the last 100 words of the talk, exactly as hush/app.py does. Writes run_<split>_<name>+ctx.jsonl.
Run under the heavy lock:  flock ... python eval/plm_context.py B base rest_c1"""
import sys, os, json, time
os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.plm_lib import P
from eval.context_lib import clean_ctx
from hush.llm import NBestRescorer
torch.set_num_threads(2)
split, names = sys.argv[1], sys.argv[2:]
meta = {m['i']: m for m in json.load(open('/home/user/data/ctx/meta.json'))}
rs = NBestRescorer('Qwen/Qwen2.5-0.5B', verbose=False)
for name in names:
    out = f'{P}/run_{split}_{name}+ctx.jsonl'
    done = {json.loads(l)['i'] for l in open(out)} if os.path.exists(out) else set()
    with open(out, 'a') as f:
        for l in open(f'{P}/run_{split}_{name}.jsonl'):
            x = json.loads(l)
            if x['i'] in done: continue
            c = clean_ctx(meta[x['i']]['ted']['w100']) if meta[x['i']]['ted'] else ''
            t0 = time.perf_counter(); nb = rs.rerank(x['nbest'], c)
            f.write(json.dumps(dict(i=x['i'], ref=x['ref'], nbest=nb, sec=round(x['sec'] + time.perf_counter() - t0, 3))) + '\n'); f.flush()
    print('done', name, flush=True)
