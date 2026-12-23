"""Step 1: the search without the LLM (eval/r6_fusion_lib.py) on a split, checked against the app's own lists; fills the prefix cache.
Writes /home/user/data/r6/fusion/base_<split>.jsonl. Run: lane.sh long .venv/bin/python eval/r6_fusion_base.py A"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_fusion_lib import *
split = sys.argv[1]; limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10**6
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
out = f'{R}/base_{split}.jsonl'; os.makedirs(f'{R}/ac', exist_ok=True)
done = {json.loads(l)['i'] for l in open(out)} if os.path.exists(out) else set()
meta = json.load(open('/home/user/data/ctx/meta.json')); enc = encodings(split); tokens = token_list(); rec = None
def get():
    global rec
    rec = rec or load_recognizer(); return rec
app = {}
for l in open({'A': '/home/user/data/mbr/nbest_0_200.jsonl', 'B': '/home/user/data/mbr/nbest_300_200.jsonl', 'C': '/home/user/data/mbr/nbest_C.jsonl'}[split]):
    x = json.loads(l); hs = [h for h in x['hyps'] if h['rank'].get('fused') == 0]; app[x['i']] = (hs[0]['text'], hs[0]['beam']['fused']) if hs else ('', 0)
same = n = 0
with open(out, 'a') as f:
    for i in SPLIT_IDS[split][:limit]:
        if i in done: continue
        t = time.time(); e = tuple(x.clone() for x in enc[i]); ac = Acoustics(get, e, f'{R}/ac/{i}.npz')
        h = search(ac, tokens, len(e[0])); ac.save()
        rows = [dict(text=text_of(x['p'], tokens), am=round(x['am'], 4), v=[round(float(y), 3) for y in x['v']], n=len(x['p']) - 1) for x in h]
        f.write(json.dumps(dict(i=i, ref=meta[i]['ref'].strip().upper(), nbest=rows)) + '\n'); f.flush()
        n += 1; same += rows[0]['text'] == app[i][0]
        print(i, round(time.time() - t, 2), len(ac.mem), 'prefixes', len(rows), 'ended', round(rows[0]['am'] - app[i][1], 3), rows[0]['text'] == app[i][0], f'{same}/{n}', flush=True)
