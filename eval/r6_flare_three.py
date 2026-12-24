"""After personal training: do all three trained models (both of Hush's and FLARE) read better than the main one and FLARE? The rule was written first:
docs/research/r6_flare.md, "All three trained".
  FLOAT=1 LM=0.15 python eval/r6_flare_three.py votes PEOPLE.json OUT VOTES.json [COUNTS.json]   # from the stored encoder outputs of
                                                                        # r6_flare_personal.py; resumable; COUNTS: wrong words per clip, no text
  python eval/r6_flare_three.py cost PEOPLE.json STORE today|option|three       # peak memory, seconds per clip, 8-bit; one process per version"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

SEEDS = (('hush', 'large-enc-lip-lip'), ('hush@1', 'large-enc-lip-lip-1e-4-0-1'))
TODAY, OPTION, THREE = 'both Hush models, trained', 'main model + FLARE, trained', 'all three, trained'


def votes(people, out, cache, counts=None):
    import torch
    from multiprocessing import get_context
    from eval.r6_flare_lib import boot, errors, norm
    from eval.r6_flare_personal import _vote
    P = json.load(open(people)); rows = [(w, k) for w, p in P.items() for k, _ in p['test']]; ref = {(w, k): norm(x) for w, p in P.items() for k, x in p['test']}
    V = json.load(open(cache)) if os.path.exists(cache) else {}
    todo = [a for a in ((out, t, h, f, w, k) for h, f in SEEDS for t in ('PRIMARY', 'SECONDARY') for w, k in rows) if '|'.join(a[1:]) not in V]
    with get_context('spawn').Pool(int(os.environ.get('WORKERS', 3))) as pool:
        for key, text in pool.imap_unordered(_vote, todo, chunksize=4):
            V[key] = text
            if len(V) % 40 == 0: json.dump(V, open(cache, 'w'))
    json.dump(V, open(cache, 'w')); E = {}; n = [len(ref[r].split()) for r in rows]; who = [w for w, _ in rows]
    for i, (h, f) in enumerate(SEEDS):
        L = {w: torch.load(f'{out}/{h}/{w}.pt', weights_only=True) for w in P}
        E[f'{TODAY}, seed {i}'] = [errors(ref[w, k], norm(L[w][k]['out'][0]['text']) if L[w][k]['out'] else '') for w, k in rows]
        for name, t in ((OPTION, 'PRIMARY'), (THREE, 'SECONDARY')): E[f'{name}, seed {i}'] = [errors(ref[w, k], V[f'{t}|{h}|{f}|{w}|{k}']) for w, k in rows]
    for a in (TODAY, OPTION, THREE): E[a] = [(x + y) / 2 for x, y in zip(E[a + ', seed 0'], E[a + ', seed 1'])]
    if counts: json.dump(dict(clips=rows, words=n, errors=E), open(counts, 'w'))
    rate = lambda e, p=None: 100 * sum(x for x, w in zip(e, who) if p in (None, w)) / sum(x for x, w in zip(n, who) if p in (None, w))
    print(f'{len(P)} people, {len(rows)} clips, {sum(n)} words; {"32" if os.environ.get("FLOAT") else "8"}-bit')
    for a, e in E.items(): print(f'{a:42s}{rate(e):5.1f}%   ' + '  '.join(f'{p} {rate(e, p):.1f}' for p in P))
    for end in ('', ', seed 0', ', seed 1'):
        for b in (OPTION, TODAY):
            x, y = E[b + end], E[THREE + end]; c, d = boot(x, y, n), boot(x, y, n, who)
            print(f'three against {b}{end}: {c[0]:+.2f} (over clips {c[1]:+.2f} to {c[2]:+.2f}; over people {d[1]:+.2f} to {d[2]:+.2f})   ' + '  '.join(f'{p} {rate(y, p) - rate(x, p):+.2f}' for p in P))


def cost(people, store, which):
    import torch
    from eval.r6_flare_lib import DATA
    from hush.adapt import trainable_names
    from hush.ensemble import SECOND_MODEL
    from hush.flare_train import KEEP
    from hush.flare_vote import FlareVoter
    from hush.recognizer import Recognizer
    torch.set_num_threads(4); P = json.load(open(people)); voter = None if which == 'today' else FlareVoter(f'{DATA}/large/flare16.pt', quantize=True)
    r = Recognizer(beam=20, second_model=None if which == 'option' else SECOND_MODEL, quantize=True, flare=voter); r.depth, r.small_conformers = 8.0, True
    # A personal model of the real shape that changes nothing: memory and time do not depend on its numbers.
    part = lambda m: {k: v.clone() for k, v in m.state_dict().items() if k in set(trainable_names(m, 'frontend+norms'))}; sd = dict(main=part(r.model))
    if which != 'option': sd['second'] = part(r.model2)
    if voter is not None:
        sd['flare'] = {}
        for k, v in voter.model.state_dict().items():
            if k.startswith('decoder.') or not v.is_floating_point(): continue
            if v.dim() == 2 and min(v.shape) > 2 * KEEP: sd['flare'][k + '.a'], sd['flare'][k + '.b'] = torch.zeros(KEEP, v.shape[1]).half(), torch.zeros(v.shape[0], KEEP).half()
            else: sd['flare'][k] = v.clone().half()
    f = f'{store}/personal_{which}.pt'; torch.save(sd, f); size = os.path.getsize(f) / 1e6; del sd; assert r.load_adapter(f); os.remove(f)
    assert r.voting == (which != 'option') and (voter is None) == (r.flare is None) and (voter is None or r.flare.active)
    clips = [np.load(f'{store}/{k}.npz')['lip'] for p in P.values() for k, _ in p['test'][:6]]; r(clips[0]); t = []
    for x in clips: a = time.perf_counter(); assert r(x, nbest=10); t.append(time.perf_counter() - a)
    assert voter is None or r.flare is not None and r.flare.active, 'FLARE stopped voting'
    peak = next(int(l.split()[1]) for l in open('/proc/self/status') if l.startswith('VmHWM')); now = next(int(l.split()[1]) for l in open('/proc/self/status') if l.startswith('VmRSS'))
    print(f'{which:7s} {len(clips)} clips, {sum(len(x) for x in clips) / 25 / len(clips):.1f} s of video on average: {np.mean(t):.2f} s per clip (median {np.median(t):.2f}, longest {max(t):.2f}); memory {now / 1e6:.1f} GB, peak {peak / 1e6:.1f} GB; personal file {size:.0f} MB')


if __name__ == '__main__': dict(votes=votes, cost=cost)[sys.argv[1]](*sys.argv[2:])
