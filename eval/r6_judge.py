"""Does FLARE-LLM as a judge help the vote? Plan: docs/research/r6_judge.md. Everything it writes holds what people say: OUT stays outside git.

  python eval/r6_judge.py lists OUT [--jobs 4]                  # the vote's lists and FLARE's features for the open benchmark's dev clips (eval/openbench.py fetch first)
  python eval/r6_judge.py judge OUT WEIGHTS TOKENIZER           # the judge's score of every sentence; resumable
  python eval/r6_judge.py table OUT                             # the plan's eight variants, chosen fairly"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

W = (0.3, 0.6, 0.9, 1.2)
def lines(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def lists(out, jobs=4):
    import torch
    from eval.openbench import DATA, meta
    from eval.r6_wildvsr import make, read_one
    os.makedirs(out + '/f', exist_ok=True); done = {x['id'] for x in lines(out + '/lists.jsonl')}; todo = [c['id'] for c in meta('dev') if c['id'] not in done]
    torch.set_num_threads(1); both, one = make(False, os.environ['FLARE']); hear, keep = both.flare.listen, {}; pids = []
    both.flare.listen = lambda x: keep.setdefault('h', hear(x))                      # keep FLARE's features for the judge
    for j in range(jobs):
        pid = os.fork()
        if pid: pids.append(pid); continue
        code = 1
        try:
            with open(out + '/lists.jsonl', 'a') as f, torch.no_grad():
                for i in todo[j::jobs]:
                    keep.clear(); r = read_one(np.load(f'{DATA}/clips/{i}.npy'), both, one); np.save(f'{out}/f/{i}.npy', keep['h'][0][0].numpy().astype(np.float16)); f.write(json.dumps(dict(id=i, **r)) + '\n'); f.flush()
            code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    print('done' if not [p for p in pids if os.waitpid(p, 0)[1]] else 'a process failed')


def judge(out, weights, tokenizer):
    import torch
    from eval.r6_flare_llm import Judge
    torch.set_num_threads(4); done = {x['id'] for x in lines(out + '/judge.jsonl')}; todo = [x for x in lines(out + '/lists.jsonl') if x['id'] not in done]; j = Judge(weights, tokenizer); t0 = time.time()
    with open(out + '/judge.jsonl', 'a') as f:
        for n, x in enumerate(todo, 1):
            s = [h[0] for h in x['lists']['vote']]; f.write(json.dumps(dict(id=x['id'], s=s, llm=j(torch.from_numpy(np.load(f'{out}/f/{x["id"]}.npy')), s) if s else [])) + '\n'); f.flush()
            if n % 10 == 0: print(f'{n} of {len(todo)}, {(time.time() - t0) / n:.1f} s each', flush=True)


def table(out):
    from eval.openbench import boot, edits, meta, normalize
    from eval.r6_wildvsr import spelled
    L, J = ({x['id']: x for x in lines(f'{out}/{n}.jsonl')} for n in ('lists', 'judge')); C = [c for c in meta('dev') if c['id'] in J]; n = lambda t: normalize(spelled(t)); D = []
    for c in C:
        v = L[c['id']]['lists']['vote']; assert [h[0] for h in v] == J[c['id']]['s']; r = n(c['text']); q = [r]
        D.append(dict(spk=c['speaker'], w=len(r.split()), e=np.array([edits(r, n(h[0])) for h in v]), vote=np.array([h[1] for h in v]), fl=np.array([h[2]['flare'] for h in v]), llm=np.array(J[c['id']]['llm']), flare=edits(r, n(L[c['id']]['flare']))))
    pick = lambda d, s: int(d['e'][int(np.argmax(s))]) if len(d['e']) else d['w']; words = sum(d['w'] for d in D); pc = lambda e: 100 * sum(e) / words
    base = [pick(d, d['vote']) for d in D]; V = {f'vote + {w} judge': [pick(d, d['vote'] + w * d['llm']) for d in D] for w in W}; V |= {f'Hush + {w} judge': [pick(d, d['vote'] - 0.9 * d['fl'] + w * d['llm']) for d in D] for w in W}
    print(f'{len(D)} clips, {len({d["spk"] for d in D})} speakers, {words} words'); print(f'FLARE alone {pc([d["flare"] for d in D]):.1f}%   judge alone, from the list {pc([pick(d, d["llm"]) for d in D]):.1f}%   the vote {pc(base):.1f}%   best in the list {pc([min(d["e"], default=d["w"]) for d in D]):.1f}%')
    for k, e in V.items(): print(f'  {k:18s}{pc(e):.1f}%')
    spk = sorted({d['spk'] for d in D}); np.random.default_rng(0).shuffle(spk); fold = {s: i % 10 for i, s in enumerate(spk)}; fair, chosen = [0] * len(D), []
    for f in range(10):
        best = min(V, key=lambda k: sum(e for e, d in zip(V[k], D) if fold[d['spk']] != f)); chosen.append(best)
        for i, d in enumerate(D):
            if fold[d['spk']] == f: fair[i] = V[best][i]
    R = [dict(speaker=d['spk'], w=d['w'], a=a, b=b) for d, a, b in zip(D, base, fair)]; g = lambda q: 100 * sum(x['b'] - x['a'] for x in q) / sum(x['w'] for x in q); lo, hi = boot(R, g)
    print(f'chosen fairly: {pc(fair):.1f}%, change {g(R):+.1f} ({lo:+.1f} to {hi:+.1f}); chosen in the folds: { {k: chosen.count(k) for k in set(chosen)} }')


if __name__ == '__main__':
    a = sys.argv[1:]; n = int(a.pop(a.index('--jobs') + 1)) if '--jobs' in a else 4; a = [x for x in a if x != '--jobs']
    if a[0] == 'lists': lists(a[1], n)
    else: dict(judge=judge, table=table)[a[0]](*a[1:])
