"""BRAVEn and ViSpeR as proposers beside Hush + FLARE. Plan: docs/research/r6_five.md. OUT holds what people say: it stays outside git.

  python eval/r6_five.py own OUT braven|visper [--jobs 4]     # each new model's ten sentences per clip (OUT/lists.jsonl: eval/r6_judge.py lists)
  python eval/r6_five.py score OUT hush|braven|visper         # every model scores every sentence
  python eval/r6_five.py table OUT [COUNTS.json]              # COUNTS: wrong words per clip, no text"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

def lines(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def crops(i):
    from eval.openbench import DATA
    return np.load(f'{DATA}/clips/{i}.npy')
def forms(t): return sorted({t, t.replace('TO MORROW', 'TOMORROW')})


def shared(out, name, make, one, jobs):
    """one(state, clip id) -> dict, for every clip of the lists that OUT/name.jsonl lacks; the models are loaded once and shared between the processes."""
    import torch
    done = {x['id'] for x in lines(f'{out}/{name}.jsonl')}; todo = [x['id'] for x in lines(out + '/lists.jsonl') if x['id'] not in done]; torch.set_num_threads(1); state, pids = make(), []
    for j in range(jobs):
        pid = os.fork()
        if pid: pids.append(pid); continue
        code = 1
        try:
            with open(f'{out}/{name}.jsonl', 'a') as f, torch.no_grad():
                for i in todo[j::jobs]: f.write(json.dumps(dict(id=i, **one(state, i))) + '\n'); f.flush()
            code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    print(name, 'done' if not [p for p in pids if os.waitpid(p, 0)[1]] else 'a process failed', flush=True)


def own(out, name, jobs):
    from hush.flare_vote import as_hush_writes
    from eval import third_lib
    def one(m, i): return dict(own=list(dict.fromkeys(t for t in map(as_hush_writes, m.nbest(m.encode(crops(i)), beam=10, n=10)) if t)))
    shared(out, name, lambda: third_lib.load(name), one, jobs)


def union(out):
    """clip id -> the vote's sentences, then the new ones of both models."""
    new = [{x['id']: x['own'] for x in lines(f'{out}/{n}.jsonl')} for n in ('braven', 'visper')]
    return {x['id']: ([h[0] for h in x['lists']['vote']], [h[1] for h in x['lists']['vote']], list(dict.fromkeys(t for n in new for t in n[x['id']] if t not in {h[0] for h in x['lists']['vote']}))) for x in lines(out + '/lists.jsonl')}


def score(out, name, jobs):
    U = union(out)
    if name == 'hush':              # the vote's score for the sentences it did not have
        from eval.r6_wildvsr import make
        from hush.flare_vote import WEIGHT, HushScores
        def one(both, i):
            old, had, new = U[i]; x = crops(i); f = both.flare.model.encode(both.flare.model.normalize(x), None); new = [t for t in new if 0 < len(both.j.tok(t)) <= f.shape[1]]; ask = new + old[:2]
            if not ask: return dict(s={}, check=0)
            fl = lambda t: max(both.flare.model.score(f, forms(t))[0]); s = {t: h['score'] + WEIGHT * float(fl(t)) for t, h in zip(ask, both.j(both.encode(x), ask))}
            return dict(s={t: s[t] for t in new}, check=max((abs(s[t] - v) for t, v in zip(old[:2], had)), default=0))      # known sentences must get the score they had
        def load():
            both, _ = make(False, os.environ['FLARE']); both.j = HushScores(both); return both
        return shared(out, 's_hush', load, one, jobs)
    from eval import third_lib
    def one(m, i):
        q = [(t, v) for t in U[i][0] + U[i][2] for v in forms(t)]; s = {}
        if q:
            a, c, _ = m.score(m.encode(crops(i)), [v for _, v in q])
            for (t, _), x, y in zip(q, a, c): s[t] = max(s.get(t, -1e9), .45 * float(x) + .05 * float(y))
        return dict(s=s)
    shared(out, 's_' + name, lambda: third_lib.load(name), one, jobs)


def table(out, counts=None):
    from eval.openbench import boot, edits, meta, normalize
    from eval.r6_wildvsr import spelled
    U = union(out); O, H, B, V = ({x['id']: x for x in lines(f'{out}/{n}.jsonl')} for n in ('braven', 's_hush', 's_braven', 's_visper')); W = {x['id']: x for x in lines(out + '/visper.jsonl')}; n = lambda t: normalize(spelled(t)); D = []
    print('largest difference on sentences scored twice:', round(max(x['check'] for x in H.values()), 3))
    for c in meta('dev'):
        i = c['id']; old, had, new = U[i]; r = n(c['text']); new = [t for t in new if t in H[i]['s']]; T = old + new; w = len(r.split()); first = lambda l: edits(r, n(l[0])) if l else w
        s = np.array(had + [H[i]['s'][t] for t in new]); b, v = (np.array([X[i]['s'][t] for t in T]) for X in (B, V)); e = [edits(r, n(t)) for t in T]; inb, inv = ([t in old or t in o[i]['own'] for t in T] for o in (O, W))
        def pick(x, allowed=None): return e[int(np.argmax(np.where(allowed, x, -np.inf) if allowed is not None else x))] if T else w
        R = {'the vote': pick(s, [t in old for t in T]), 'BRAVEn alone': first(O[i]['own']), 'ViSpeR alone': first(W[i]['own']), 'longer lists, the vote\'s scores': pick(s), 'best in the vote\'s lists': min(e[:len(old)], default=w), 'best in the longer lists': min(e, default=w)}
        for k in (1, .5, 2): R |= {f'both, w = {k}': pick(s + k * (b + v)), f'+ BRAVEn, w = {k}': pick(s + k * b, inb), f'+ ViSpeR, w = {k}': pick(s + k * v, inv)}
        D.append(dict(id=i, speaker=c['speaker'], w=w, kind=c['kind'], **R))
    W_ = sum(d['w'] for d in D); print(f'{len(D)} clips, {len({d["speaker"] for d in D})} speakers, {W_} words')
    for k in list(D[0])[4:]:
        g = lambda q: 100 * sum(x[k] - x['the vote'] for x in q) / sum(x['w'] for x in q); lo, hi = boot(D, g)
        print(f'  {k:36s}{100 * sum(d[k] for d in D) / W_:5.1f}%   {g(D):+.1f} ({lo:+.1f} to {hi:+.1f})   better on {sum(d[k] < d["the vote"] for d in D)}, worse on {sum(d[k] > d["the vote"] for d in D)}' + (' <- the one that counts' if k == 'both, w = 1' else ''))
    if counts: open(counts, 'w').write('{' + ',\n'.join(f'"{d["id"]}": ' + json.dumps({k: v for k, v in d.items() if k not in ('id', 'speaker')}, separators=(',', ':')) for d in D) + '}\n')


if __name__ == '__main__':
    a = sys.argv[1:]; n = int(a.pop(a.index('--jobs') + 1)) if '--jobs' in a else 4; a = [x for x in a if x != '--jobs']
    table(*a[1:]) if a[0] == 'table' else dict(own=own, score=score)[a[0]](a[1], a[2], n)
