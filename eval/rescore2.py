"""N-best re-ranking for hard sentences, done carefully: two independent LRS3 splits (A = clips 0-199, B = 300-499),
weights tuned on one split and scored on the other (2-fold), for LLMs of two sizes. LLM scores are cached."""
import sys, os, json, itertools, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jiwer, torch
from hush.llm import to_sentence_case

ap = argparse.ArgumentParser(); ap.add_argument('--lms', default='Qwen/Qwen2.5-1.5B,Qwen/Qwen2.5-3B'); ap.add_argument('--topk', type=int, default=10)
a = ap.parse_args(); torch.set_num_threads(4)
A = [json.loads(l) for l in open('eval/nbest_lrs3.jsonl')]; A = sorted(A, key=lambda x: x['i'])
B = [json.loads(l) for l in open('/home/user/data/nbest2/base_300_200.jsonl')]
for x in A + B: x['ref'] = x['ref'].strip(); x['nbest'] = x['nbest'][:a.topk]
W = lambda S, hy: jiwer.wer([x['ref'] for x in S], [h or '<e>' for h in hy])

@torch.no_grad()
def score_all(name):
    cache = f'/home/user/data/llm_{name.split("/")[-1]}.json'
    if os.path.exists(cache):
        c = json.load(open(cache))
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name); lm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
        bos = tok.bos_token or tok.eos_token; c = {}; t0 = time.time()
        sents = sorted({h['text'] for x in A + B for h in x['nbest']})
        for i in range(0, len(sents), 16):
            batch = sents[i:i + 16]
            ids = [tok(bos + to_sentence_case(s) + '.', add_special_tokens=False)['input_ids'] for s in batch]
            L = max(map(len, ids)); pad = tok.pad_token_id or 0
            x = torch.tensor([s + [pad] * (L - len(s)) for s in ids]); m = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in ids])
            lp = torch.log_softmax(lm(input_ids=x, attention_mask=m).logits[:, :-1].float(), -1).gather(2, x[:, 1:, None])[..., 0] * m[:, 1:]
            for s, v in zip(batch, lp.sum(1).tolist()): c[s] = v
        print(name, 'scored', len(sents), 'sentences in', round(time.time() - t0), 's', flush=True)
        json.dump(c, open(cache, 'w'))
    return c

def pick(S, llm, al, be, wc, wl):
    out = []
    for x in S:
        nb = x['nbest']
        if not nb: out.append(''); continue
        f = lambda h: 0.9 * h['scores']['decoder'] + wc * h['scores']['ctc'] + wl * h['scores']['lm'] + al * (llm[h['text']] if llm else 0) + be * len(h['text'].split())
        out.append(max(nb, key=f)['text'])
    return out

top1 = lambda S: [x['nbest'][0]['text'] if x['nbest'] else '' for x in S]
res = dict(base_A=W(A, top1(A)), base_B=W(B, top1(B)))
def twofold(llm, grid):
    r = {}
    for tr, te, k in ((A, B, 'B'), (B, A, 'A')):
        g = min(grid, key=lambda g: W(tr, pick(tr, llm, *g)))
        r[f'test_{k}'] = W(te, pick(te, llm, *g)); r[f'params_tuned_off_{k}'] = g
    r['mean'] = (r['test_A'] + r['test_B']) / 2
    return r
# no LLM: only re-weight the model's own scores (ctc, rnn-lm, length)
res['reweight_only'] = twofold(None, list(itertools.product([0], [-0.5, 0, 0.5, 1.0], [0.1, 0.3, 0.5], [0.2, 0.3, 0.4, 0.6])))
grid = list(itertools.product([0.1, 0.2, 0.3, 0.5, 0.8], [0, 0.5, 1.0, 2.0], [0.1, 0.3], [0, 0.15, 0.3]))
for name in a.lms.split(','):
    res[name] = twofold(score_all(name), grid); print(json.dumps(res), flush=True)
res['base_mean'] = (res['base_A'] + res['base_B']) / 2
print(json.dumps(res, indent=1))
with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(dict(tag='rescore2', **{k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()}) for k, v in res.items()})) + '\n')
