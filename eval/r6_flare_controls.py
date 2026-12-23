"""Controls from saved encoder outputs: Hush with twice the beam, Hush with the repetition guard, the integrated voter.
  python eval/r6_flare_controls.py STORE RUNDIR     # RUNDIR as left by r6_flare_decode.py --enc; writes ctl_*.jsonl there"""
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import get_context
import numpy as np
from eval.r6_flare_lib import DATA, boot, errors, norm


def start(run):
    global REC, VOTE, RUN
    import torch
    from eval.mbr_lib import load_decoders
    from hush.flare_vote import FlareVoter
    torch.set_num_threads(1); RUN = run; REC, _ = load_decoders(20); VOTE = FlareVoter(f'{DATA}/large/flare.pt'); VOTE.model.frontend = VOTE.model.layers = None


def one(key):
    import torch
    from hush.beam import FastBeamSearch
    z = np.load(f'{RUN}/enc/hush/{key}.npz'); e1, e2 = (torch.from_numpy(z[f]).float() for f in z.files); f = torch.from_numpy(np.load(f'{RUN}/enc/large:lip/{key}.npz')['arr_0']).float()[None]
    out = {}
    with torch.no_grad():
        for name, beam, guard in (('hush', 20, False), ('hush, repetition guard', 20, True), ('hush, beam 40', 40, False)):
            bs = REC.beam_search; bs.beam_size = beam; bs.pre_beam_size = int(1.5 * beam); REC.no_loops, REC._fast = guard, None
            out[name] = [h['text'] for h in REC.decode((e1, e2), 20)]
            if name == 'hush, repetition guard': guarded = REC.decode((e1, e2), 10)
            if name == 'hush': plain = REC.decode((e1, e2), 10)
        heard = VOTE.hear(f)
        out['vote (integrated, top 10 each)'] = [h['text'] for h in VOTE(REC, (e1, e2), plain, heard)]
        out['vote, both with the guard'] = [h['text'] for h in VOTE(REC, (e1, e2), guarded, heard)]
    return key, out


if __name__ == '__main__':
    store, run = sys.argv[1:3]; refs = json.load(open(store + '/refs.json')); ks = sorted(refs)
    with get_context('spawn').Pool(3, start, (run,)) as p: r = dict(p.map(one, ks, chunksize=1))
    json.dump(r, open(run + '/controls.json', 'w')); n = [len(refs[k]['ref'].split()) for k in ks]; spk = [refs[k].get('spk', k) for k in ks]
    e = {s: [errors(refs[k]['ref'], norm((r[k][s] or [''])[0])) for k in ks] for s in r[ks[0]]}
    for s in e:
        c = boot(e['hush'], e[s], n, spk); print(f'{s:32s} {100 * sum(e[s]) / sum(n):5.1f}  change {c[0]:+.1f} ({c[1]:+.1f} to {c[2]:+.1f} over speakers), {sum(a != b for a, b in zip(e[s], e["hush"]))} sentences scored differently')
    for k in ks:
        a, b = r[k]['hush'][0], r[k]['hush, repetition guard'][0]
        if a != b: print('  guard changed:', k, errors(refs[k]['ref'], norm(a)), '->', errors(refs[k]['ref'], norm(b)), 'errors')
