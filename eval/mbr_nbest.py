"""Decode LRS3 test splits A (0-199) and B (300-499) three ways from cached encoder outputs, the way the app
decodes (beam 20, 8-bit, hush/fast.py): both models voting (production), model 1 alone, model 2 alone. Keeps
every ended hypothesis of each search, then scores the union of the three lists under every scorer
(teacher-forced; top 30 of each list), so any list can be re-ranked with the fused score. Also records seconds per search.

    OMP_WAIT_POLICY=PASSIVE python eval/mbr_nbest.py --split A --threads 1
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.mbr_lib import DATA, SPLITS, load_decoders, hyps_of, score_all

ap = argparse.ArgumentParser(); ap.add_argument('--split', default='A'); ap.add_argument('--threads', type=int, default=1)
ap.add_argument('--beam', type=int, default=20); ap.add_argument('--top', type=int, default=30); ap.add_argument('--limit', type=int, default=200); ap.add_argument('--out', default=None)
a = ap.parse_args(); torch.set_num_threads(a.threads)
off = SPLITS[a.split]
out = a.out or f'{DATA}/nbest_{off}_200.jsonl'
refs = [json.loads(l)['ref'].strip() for l in open(f'/home/user/data/usr/nbest_prod_{off}_200.jsonl')]
encs = torch.load(f'/home/user/data/enc2_cache_{off}_200.pt', mmap=True)
rec, (bs1, bs2) = load_decoders(a.beam)
done = {json.loads(l)['i'] for l in open(out)} if os.path.exists(out) else set()
with open(out, 'a') as f, torch.no_grad():
    for k in range(min(a.limit, len(refs))):
        i = off + k
        if i in done: continue
        e1, e2 = encs['e1'][k].clone(), encs['e2'][k].clone()
        sec = {}
        t = time.time(); rec._set_second(e2); lists = {'fused': hyps_of(rec, rec.beam_search(e1))}; sec['fused'] = time.time() - t
        t = time.time(); lists['m1'] = hyps_of(rec, bs1(e1)); sec['m1'] = time.time() - t
        t = time.time(); lists['m2'] = hyps_of(rec, bs2(e2)); sec['m2'] = time.time() - t
        union = {}
        for name, hs in lists.items():
            for r, h in enumerate(hs):
                u = union.setdefault(h['text'], dict(text=h['text'], toks=h['toks'], beam={}, rank={}))
                u['beam'][name] = h['score']; u['rank'][name] = r
                if name == 'fused': u['beam_parts'] = h['scores']
        union = list(union.values())
        todo = [u for u in union if min(u['rank'].values()) < a.top]   # the top of each list; the rest keep beam scores only
        t = time.time(); sc = score_all(rec, [u['toks'] for u in todo], e1, e2); sec['rescore_union'] = time.time() - t
        for u, s in zip(todo, sc): u['sc'] = s
        sec['n_rescored'] = len(todo)
        f.write(json.dumps(dict(i=i, ref=refs[k], frames=int(e1.shape[0]), hyps=union,
                                sec={x: round(y, 3) for x, y in sec.items()})) + '\n'); f.flush()
        top = lists['fused'][0]['text'] if lists['fused'] else ''
        print(i, {x: round(y, 2) for x, y in sec.items()}, len(lists['fused']), len(lists['m1']), len(lists['m2']), len(union), '|', refs[k], '|', top, flush=True)
