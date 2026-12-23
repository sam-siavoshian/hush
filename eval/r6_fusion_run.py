"""Step 3: the search with the LLM inside (hush/beam.py + hush/fusion.py, the app's own code). Every setting runs on every clip; LLM words are
shared between them, so only the first setting's time means anything.
  lane.sh short .venv/bin/python eval/r6_fusion_run.py A settings.json      settings: {"name": {"ctx": "b", "w_ctx": 0.7, ...}, ...}
Keys: ctx (arm of eval/r6_fusion_score.py; "" = no LLM, only another weight of the built-in model), plain ("n" or "e"), lm (weight of the
built-in model), beam, and those of hush.fusion.Fusion. Writes /home/user/data/r6/fusion/run_<split>_<name>.jsonl: finished sentences with every part
of their score, so that re-ranking after fusion needs no model. Clips without the context asked for get a row with "g": null: the plain search."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_fusion_lib import *
from eval.r6_fusion_score import load_tree
from hush.beam import FastBeamSearch
from hush.fusion import Fusion
from hush.llm import NBestRescorer
split, cfgs = sys.argv[1], json.load(open(sys.argv[2])); torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
tokens = token_list(); enc = encodings(split); ctxs = json.load(open(CTX)); meta = json.load(open('/home/user/data/ctx/meta.json'))
path = lambda n: f'{R}/run_{split}_{n}.jsonl'
done = {n: ({json.loads(l)['i'] for l in open(path(n))} if os.path.exists(path(n)) else set()) for n in cfgs}
rec = load_recognizer(); fast = FastBeamSearch(rec.beam_search, tokens); weights = dict(rec.beam_search.weights)
tree = load_tree(tokens); fixed = {'e': tree.root(''), 'n': tree.root(NEUTRAL)}; m0 = tree.mark()
ids = SPLIT_IDS[split]; ids = shard(ids[:int(sys.argv[3])] if len(sys.argv) > 3 else ids)
for i in ids:
    todo = [n for n in cfgs if i not in done[n]]
    if not todo: continue
    t0 = time.time(); e1, e2 = (x.clone() for x in enc[i]); rec._set_second(e2); tree.rewind(m0); roots = {'n': fixed['n']}; ref = meta[i]['ref'].strip().upper()
    for n in todo:      # contexts first: they stay while the settings are tried
        a = cfgs[n]['ctx']; c = ctxs[str(i)].get(a)
        if c and a not in roots: roots[a] = tree.root(NBestRescorer.last_words(c))
    for n in todo:
        c = dict(cfgs[n]); arm = c.pop('ctx'); plain = fixed[c.pop('plain', 'n')]; lm = c.pop('lm', 0.3); beam = c.pop('beam', 20); f0, n0, t = tree.n_forward, tree.n_tokens, time.time()
        if arm and arm not in roots: append(path(n), dict(i=i, ref=ref, nbest=[], g=None, fw=0, tk=0, sec=0)); continue
        fu = Fusion(tree, tokens, roots[arm], plain, weights={'lm': lm}, **c) if arm else None
        if fu is None: rec.beam_search.weights['lm'] = lm
        bs = rec.beam_search; old = bs.beam_size, bs.pre_beam_size; bs.beam_size, bs.pre_beam_size = beam, old[1] * beam // old[0]
        h = fast(e1, None, prune=False, fusion=fu); bs.beam_size, bs.pre_beam_size = old; rec.beam_search.weights.update(weights); sec = time.time() - t; rows = []; seen = set()
        for x in h:
            text = text_of(x.yseq.tolist()[1:], tokens)
            if text in seen or len(rows) == 50: continue
            seen.add(text); s = x.scores; r = dict(text=text, am=round(x.score - s.get('context', 0), 4), f=round(s.get('context', 0), 4), v=[round(s.get(k, 0), 3) for k in KEYS], n=len(x.yseq) - 2)
            if fu: st = x.context; r.update(a=round(st[2], 3), b=round(st[3], 3), ea=round(tree.ends[st[0]], 3), eb=round(tree.ends[st[1]], 3))
            rows.append(r)
        append(path(n), dict(i=i, ref=ref, nbest=rows, g=1, fw=tree.n_forward - f0, tk=tree.n_tokens - n0, sec=round(sec, 3)))
    print(i, round(time.time() - t0, 1), 's; LLM positions', tree.n, ref, '|', rows[0]['text'] if arm in roots and rows else '', flush=True)
