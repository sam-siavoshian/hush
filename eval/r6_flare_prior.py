"""Prior subtraction for the PRIMARY vote: does it help to take away what the models say about a sentence WITHOUT this video?
Prior of a sentence = its average video score (main model's decoder and CTC, FLARE's decoder) on 6 clips of other people of
the most similar length. Score = vote - w x prior. One variant; w is chosen on the first 92 dev clips, checked on the later ones.
  python eval/r6_flare_prior.py STORE RUNDIR"""
import copy, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import get_context
import numpy as np
from eval.r6_flare_lib import DATA, boot, errors, norm
OTHERS = 6


def start(run):
    global REC, VOTE, RUN
    import torch
    from eval.mbr_lib import load_decoders
    from hush.flare_vote import FlareVoter
    torch.set_num_threads(1); RUN = run; both, singles = load_decoders(20)
    REC = copy.copy(both); REC.model2, REC.voting, REC.beam_search, REC._fast = None, False, singles[0], None
    VOTE = FlareVoter(f'{DATA}/large/flare.pt', quantize=True)


def enc(k):
    import torch
    return torch.from_numpy(np.load(f'{RUN}/enc/hush/{k}.npz')['arr_0']).float(), torch.from_numpy(np.load(f'{RUN}/enc/large:lip/{k}.npz')['arr_0']).float()[None]


def one(a):
    import torch
    key, others = a; e, f = enc(key)
    with torch.no_grad():
        out = VOTE(REC, e, REC.decode(e, 10), VOTE.hear(f), 40); texts = [h['text'] for h in out]; prior = np.zeros(len(out)); w = REC.beam_search.weights
        for o in others:
            eo, fo = enc(o); s = VOTE.judge(eo, texts); g = VOTE.model.score(fo, [t.lower().replace('to morrow', 'tomorrow') for t in texts])[0]
            prior += [(w['decoder'] * x['scores']['decoder'] + w['ctc'] * max(x['scores']['ctc'], -200) + VOTE.weight * y) / len(others) for x, y in zip(s, g)]
    return key, [dict(text=h['text'], score=h['score'], prior=float(p)) for h, p in zip(out, prior)]


if __name__ == '__main__':
    store, run = sys.argv[1:3]; refs = json.load(open(store + '/refs.json')); cache = run + '/prior.json'; r = json.load(open(cache)) if os.path.exists(cache) else {}; ks = sorted(refs)
    T = {k: len(np.load(f'{store}/{k}.npz')['lip']) for k in ks}
    near = lambda k: sorted((o for o in ks if refs[o]['spk'] != refs[k]['spk']), key=lambda o: (abs(T[o] - T[k]), o))[:OTHERS]
    todo = [(k, near(k)) for k in ks if k not in r]
    if todo:
        with get_context('spawn').Pool(int(os.environ.get('WORKERS', 4)), start, (run,)) as p:
            for k, v in p.imap_unordered(one, todo): r[k] = v; json.dump(r, open(cache + '.tmp', 'w')); os.replace(cache + '.tmp', cache)
    W = (0, .05, .1, .2, .3, .5, .7, 1)
    hyp = lambda w: {k: max(r[k] or [dict(text='', score=0, prior=0)], key=lambda h: h['score'] - w * h['prior'])['text'] for k in ks}
    E = {w: {k: errors(refs[k]['ref'], norm(t)) for k, t in hyp(w).items()} for w in W}; n = {k: len(refs[k]['ref'].split()) for k in ks}
    old, new = [k for k in ks if not refs[k]['new']], [k for k in ks if refs[k]['new']]; best = min(W, key=lambda w: (sum(E[w][k] for k in old), w))
    print('w:', *W, '| words wrong on the first 92:', *(f'{100 * sum(E[w][k] for k in old) / sum(n[k] for k in old):.1f}' for w in W), '| chosen', best)
    for name, part in (('first 92 (w chosen here)', old), ('38 later clips (the check)', new)):
        c = boot([E[0][k] for k in part], [E[best][k] for k in part], [n[k] for k in part], [refs[k]['spk'] for k in part]); t = sum(n[k] for k in part)
        print(f'{name}: PRIMARY {100 * sum(E[0][k] for k in part) / t:.1f}, with prior subtraction {100 * sum(E[best][k] for k in part) / t:.1f}, change {c[0]:+.1f} ({c[1]:+.1f} to {c[2]:+.1f} over speakers)')
    print('all weights on the 38, for the record:', *(f'{100 * sum(E[w][k] for k in new) / sum(n[k] for k in new):.1f}' for w in W))
