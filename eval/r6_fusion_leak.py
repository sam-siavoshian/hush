"""Has the LLM read the TED talks of the test? For each LRS3 clip with a transcript: 400 words of the talk up to and including the
clip are read once; how often is the LLM's first choice for the next token right, and what is the log-probability per word, on the last 100
words? Memorised text shows as first choices that are nearly always right. The same on NASA podcasts of 2018-2020 and of 2026
(eval/r6_fusion_leak_fetch.py), the second written two years after the LLM was released. -> leak/scores.json, and a table."""
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.context_lib import clean_ctx
os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
R = '/home/user/data/r6/fusion/leak'; out = f'{R}/scores.json'; S = json.load(open(out)) if os.path.exists(out) else {}
ctx = json.load(open('/home/user/data/plm/ctx.json')); nasa = json.load(open(f'{R}/nasa.json')); items = {}
for i, c in ctx.items():
    w = (clean_ctx(c['before']) + ' ' + clean_ctx(c['target'])).split(); items[f'ted|{i}'] = (' '.join(w[-400:]), len(clean_ctx(c['target']).split()))
for k, eps in nasa.items():
    for e, ep in enumerate(eps):
        w = ' '.join(ep['says']).split(); rng = random.Random(e)
        for j in range(min(12, len(w) // 500)):
            a = rng.randrange(0, len(w) - 400); items[f'{k}|{e}|{j}'] = (' '.join(w[a:a + 400]), 10)
tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B'); lm = None
for n, (k, (t, last)) in enumerate(items.items()):
    if k in S: continue
    if lm is None: lm = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B', dtype=torch.bfloat16).eval()
    enc = tok('<|endoftext|>' + t, add_special_tokens=False, return_offsets_mapping=True); ids = torch.tensor(enc['input_ids'])
    with torch.no_grad(): h = lm.model(input_ids=ids[None]).last_hidden_state[0]; lg = lm.lm_head(h[:-1]).float()
    lp = lg.log_softmax(-1).gather(1, ids[1:, None])[:, 0].numpy(); hit = (lg.argmax(-1) == ids[1:]).numpy()
    # the last 100 words, and the clip itself (its last `last` words)
    nw = np.array([len(tok.decode(ids[j:]).split()) for j in range(1, len(ids))])
    m, c = nw <= 100, nw <= last
    S[k] = dict(lp=float(lp[m].sum() / 100), hit=float(hit[m].mean()), clip_lp=float(lp[c].sum() / max(last, 1)), clip_hit=float(hit[c].mean()), n=int(last))
    if n % 50 == 0: json.dump(S, open(out, 'w')); print(n, k, S[k], flush=True)
json.dump(S, open(out, 'w'))
for g in ('ted', 'nasa-old', 'nasa-new'):
    v = [S[k] for k in S if k.split('|')[0] == g]; h = np.array([x['hit'] for x in v]); l = np.array([x['lp'] for x in v])
    print(f'{g:9s} n={len(v):4d}  log P per word {l.mean():.2f}  first choice right {100 * h.mean():.1f}%  percentiles 5/50/95/99/max of that: {(100 * np.percentile(h, [5, 50, 95, 99, 100])).round(1)}  passages over 70%: {int((h > .7).sum())}   clip itself: {np.mean([x["clip_lp"] for x in v]):.2f} per word, {100 * np.mean([x["clip_hit"] for x in v]):.1f}%')
