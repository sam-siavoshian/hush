"""Score the top 10 of every clip with the app's re-ranker (hush.llm.NBestRescorer, Qwen2.5-0.5B) under each context of
eval/cursorctx_build.py. Caches log-probabilities (never the contexts) in /home/user/data/cursorctx/llm.json:
  {"plain|<clip>": [logP(guess)], "<clip>|<sha1 of the 100 context words>": [logP(guess | context)]}
Run under the heavy lock:  flock /home/user/data/locks/heavy.lock .venv/bin/python eval/cursorctx_score.py [--pass2]"""
import sys, os, json, time, hashlib, argparse
os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.cursorctx_lib import OUT, load, SPLIT_OF
from hush.llm import NBestRescorer
ap = argparse.ArgumentParser(); ap.add_argument('--pass2', action='store_true'); ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--splits', default='BCA'); a = ap.parse_args(); torch.set_num_threads(a.threads)
ctxs = json.load(open(f'{OUT}/contexts{"_pass2" if a.pass2 else ""}.json'))
path = f'{OUT}/llm.json'; cache = json.load(open(path)) if os.path.exists(path) else {}
key = lambda i, c: f'{i}|' + hashlib.sha1(NBestRescorer.last_words(c).encode()).hexdigest()[:16]
def save():
    json.dump(cache, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path)
rs = NBestRescorer('Qwen/Qwen2.5-0.5B', verbose=True)
t0 = time.time(); n = 0
for s in a.splits:
    for c in load(s):
        texts = [' '.join(t) for t in c.texts[:rs.TOP]]
        if len(texts) < 2: continue
        if f'plain|{c.i}' not in cache: cache[f'plain|{c.i}'] = [float(v) for v in rs.logprobs(texts)]
        for arm, ctx in ctxs[str(c.i)].items():
            if s != 'B' and arm in ('c1', 'c2', 'd1', 'd2'): continue      # three draws on the report split only
            k = key(c.i, ctx)
            if not ctx or k in cache: continue
            cache[k] = [float(v) for v in rs.logprobs(texts, ctx)]; n += 1
        if c.i % 10 == 0:
            save(); print(s, c.i, n, 'contexts in', round(time.time() - t0), 's', flush=True)
save(); print('done', n, round(time.time() - t0), 's')
