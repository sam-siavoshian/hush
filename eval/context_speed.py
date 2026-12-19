"""How long does context re-ranking take per sentence on CPU? Times the two steps separately: reading the context
(can run while the person is still mouthing) and scoring the 10 guesses (after decoding).  --dtype float32|bfloat16"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np
from eval.context_lib import D, load_nbest, contexts, surface
ap = argparse.ArgumentParser(); ap.add_argument('--lm', default='Qwen/Qwen2.5-0.5B'); ap.add_argument('--setup', default='single'); ap.add_argument('--kind', default='w100')
ap.add_argument('--threads', type=int, default=4); ap.add_argument('--n', type=int, default=20); ap.add_argument('--dtype', default='float32'); ap.add_argument('--topk', type=int, default=10)
a = ap.parse_args(); torch.set_num_threads(a.threads)
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.lm); lm = AutoModelForCausalLM.from_pretrained(a.lm, dtype=getattr(torch, a.dtype), low_cpu_mem_usage=True).eval()
meta = json.load(open(f'{D}/meta.json')); nb = load_nbest(a.setup, a.topk); ctx = contexts(meta, nb, [a.kind]); bos = tok.bos_token or tok.eos_token
tc, th, nc, ns = [], [], [], []
with torch.no_grad():
    for i in [i for i in sorted(nb) if ctx[(i, a.kind)] and len(nb[i]['nbest']) >= 2][:a.n + 1]:
        c_ids = tok(bos + ctx[(i, a.kind)], add_special_tokens=False)['input_ids']
        s_ids = [tok(' ' + surface(h['text']), add_special_tokens=False)['input_ids'] for h in nb[i]['nbest']]
        t0 = time.time(); o = lm(input_ids=torch.tensor([c_ids]), use_cache=True); t1 = time.time()
        L = max(map(len, s_ids)); B = len(s_ids); x = torch.tensor([s + [0] * (L - len(s)) for s in s_ids])
        am = torch.cat([torch.ones(B, len(c_ids), dtype=torch.long), torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in s_ids])], 1)
        p = o.past_key_values; p.batch_repeat_interleave(B); lm(input_ids=x, attention_mask=am, past_key_values=p).logits; t2 = time.time()
        tc.append(t1 - t0); th.append(t2 - t1); nc.append(len(c_ids)); ns.append(L)
r = dict(tag='context_speed', lm=a.lm, dtype=a.dtype, threads=a.threads, kind=a.kind, n=len(tc) - 1, ctx_tokens=round(float(np.mean(nc))), hyp_tokens=round(float(np.mean(ns))),
         read_context_s=round(float(np.median(tc[1:])), 3), score_hyps_s=round(float(np.median(th[1:])), 3), load=os.getloadavg()[0])
print(json.dumps(r))
