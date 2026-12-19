"""Score n-best hypotheses with a small causal LM, with and without discourse context; cache log-probs.
Cache: /home/user/data/ctx/llm_<model>_<setup>.json  {"<i>|<kind>|<text>": [logprob, n_tokens]}"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.context_lib import D, load_nbest, contexts, surface
ap = argparse.ArgumentParser(); ap.add_argument('--lm', default='Qwen/Qwen2.5-0.5B'); ap.add_argument('--setup', default='single')
ap.add_argument('--kinds', default='none,s1,s2,s3,w100,snipT,snipS,s2n25'); ap.add_argument('--threads', type=int, default=1)
ap.add_argument('--extra', default='', help='jsonl of extra hypotheses per clip: {"i":..,"texts":[..]} (homophene expansion)')
ap.add_argument('--topk', type=int, default=10); ap.add_argument('--part', default='0/1', help='k/n: this process does clips with i % n == k (own cache file)'); ap.add_argument('--dtype', default='bfloat16', help='bfloat16: 1 GB for the 0.5B model and fast on CPUs with AMX; float32 otherwise')
a = ap.parse_args(); torch.set_num_threads(a.threads)
meta = json.load(open(f'{D}/meta.json')); nb = load_nbest(a.setup, a.topk); kinds = a.kinds.split(',')
ctx = contexts(meta, nb, kinds)
extra = {}
if a.extra:
    for l in open(a.extra): x = json.loads(l); extra[x['i']] = x['texts']
pk, pn = map(int, a.part.split('/'))
cache_path = f'{D}/llm_{a.lm.split("/")[-1]}_{a.setup}.json' + (f'.part{pk}of{pn}' if pn > 1 else '')
cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.lm); lm = AutoModelForCausalLM.from_pretrained(a.lm, dtype=getattr(torch, a.dtype), low_cpu_mem_usage=True).eval()
bos = tok.bos_token or tok.eos_token

@torch.no_grad()
def score(context, sents):
    """log P(sentence tokens | bos + context) for each sentence; the context is run once and its state reused."""
    c_ids = tok(bos + context, add_special_tokens=False)['input_ids']
    s_ids = [tok((' ' if context else '') + s, add_special_tokens=False)['input_ids'] for s in sents]
    o = lm(input_ids=torch.tensor([c_ids]), use_cache=True)
    first = torch.log_softmax(o.logits[0, -1].float(), -1)               # distribution of the first sentence token
    L = max(map(len, s_ids)); pad = tok.pad_token_id or 0; B = len(s_ids)
    x = torch.tensor([s + [pad] * (L - len(s)) for s in s_ids]); m = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in s_ids])
    past = o.past_key_values; past.batch_repeat_interleave(B)
    am = torch.cat([torch.ones(B, len(c_ids), dtype=torch.long), m], 1)
    lg = lm(input_ids=x, attention_mask=am, past_key_values=past).logits
    lp = torch.log_softmax(lg[:, :-1].float(), -1).gather(2, x[:, 1:, None])[..., 0] * m[:, 1:]
    return [(float(first[s[0]] + lp[b].sum()), len(s)) for b, s in enumerate(s_ids)]

t0 = time.time(); n = 0
for m in meta:
    i = m['i']
    if i % pn != pk or i not in nb or not nb[i]['nbest']: continue
    texts = list(dict.fromkeys([h['text'] for h in nb[i]['nbest']] + extra.get(i, [])))
    mid = bool(m['ted'] and m['ted']['mid'])
    for k in kinds:
        c = ctx[(i, k)]
        if k != 'none' and not c: continue                                 # no context of this kind: falls back to 'none'
        todo = [t for t in texts if f'{i}|{k}|{t}' not in cache]
        if not todo: continue
        for j in range(0, len(todo), 40):
            part = todo[j:j + 40]
            for t, v in zip(part, score(c, [surface(t, mid and k[:1] in 'sw' and not k.startswith('snip')) for t in part])): cache[f'{i}|{k}|{t}'] = v
        n += 1
    if n and i % 5 == 0:
        print(i, 'scored', n, 'lists in', round(time.time() - t0), 's', flush=True); json.dump(cache, open(cache_path + '.tmp', 'w')); os.replace(cache_path + '.tmp', cache_path)
json.dump(cache, open(cache_path + '.tmp', 'w')); os.replace(cache_path + '.tmp', cache_path)
print('done', len(cache), 'scores,', round(time.time() - t0), 's')
