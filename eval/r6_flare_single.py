"""The method fixed on 2026-12-23 before the report part was opened, and what it was chosen from:
PRIMARY = Hush's main model + FLARE Large lips only, 10 sentences from each side, equal weight, decoders 8-bit, no second model.
SECONDARY = the same with both Hush models.   --fixed shows only today's Hush and these two, on the report part only.

Can the voter live without Hush's second model? Lists and scores from one Hush model and FLARE only, against both.
  python eval/r6_flare_single.py STORE RUNDIR [--fixed]   # from the encoder outputs in RUNDIR/enc (r6_flare_decode.py --enc)"""
import concurrent.futures as cf, copy, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import get_context
import numpy as np
from eval.r6_flare_lib import DATA, boot, errors, norm

LM = os.environ.get('LM')         # another weight for Hush's language model, e.g. LM=0.15 (0.3 in the fixed method)
FIXED = '--fixed' in sys.argv or bool(os.environ.get('FIXED'))
Q8 = not os.environ.get('FLOAT')    # FLOAT=1: every decoder in 32 bits, as on a Mac whose speed check prefers that


def start(run):
    global R, VOTE, RUN
    import torch
    from eval.mbr_lib import load_decoders
    from hush.flare_vote import FlareVoter
    torch.set_num_threads(int(os.environ.get('THREADS', 1))); RUN = run; both, singles = load_decoders(20, quantize=Q8)
    for bs in (both.beam_search, *singles) if LM else (): bs.weights['lm'] = float(LM)
    R = {'main + second': both}
    for i, name in enumerate(('main', 'second')):
        r = copy.copy(both); r.model, r.model2, r.voting, r.beam_search, r._fast = both.models()[i], None, False, singles[i], None; R[name] = r
    VOTE = FlareVoter(f'{DATA}/large/flare.pt', quantize=Q8)


def one(key):
    import torch
    z = np.load(f'{RUN}/enc/hush/{key}.npz'); e = tuple(torch.from_numpy(z[f]).float() for f in z.files); f = torch.from_numpy(np.load(f'{RUN}/enc/large:lip/{key}.npz')['arr_0']).float()[None]
    out = {}; heard = VOTE.hear(f)
    text = lambda l: l[0]['text'] if l else ''
    with torch.no_grad():
        for name, r in R.items():
            if FIXED and name == 'second': continue
            x = e if name == 'main + second' else e[0] if name == 'main' else e[1]; h = r.decode(x, 10)
            out[name] = text(h); out[name + ' + FLARE'] = text(VOTE(r, x, h, heard))
        if not FIXED: out['FLARE'] = heard[1][0][0]
    return key, out


def show(name, ks, refs, r):
    n = [len(refs[k]['ref'].split()) for k in ks]; spk = [refs[k].get('spk') for k in ks]; people = len(set(spk)) if spk[0] else 0; spk = spk if people > 2 else None
    print(f'{name}: {len(ks)} clips, {people or "unknown"} speakers, {sum(n)} words; 95% intervals over ' + ('speakers' if spk else 'sentences'))
    arms = [('main + second', 'Hush today'), ('main + FLARE', 'PRIMARY: main model + FLARE'), ('main + second + FLARE', 'SECONDARY: both models + FLARE')]
    if not FIXED: arms += [(s, s) for s in ('main', 'second', 'second + FLARE', 'FLARE')]
    e = {s: [errors(refs[k]['ref'], norm(r[k][s])) for k in ks] for s, _ in arms}
    for s, label in arms:
        a, b = boot(e['main + second'], e[s], n, spk), boot(e['main + second'], e[s], n)
        print(f'  {label:32s} {100 * sum(e[s]) / sum(n):5.1f}' + ('' if s == 'main + second' else f'  change {a[0]:+.1f} ({a[1]:+.1f} to {a[2]:+.1f}' + (f'; over sentences {b[1]:+.1f} to {b[2]:+.1f})' if spk else ')')))


if __name__ == '__main__':
    store, run = [a for a in sys.argv[1:] if a != '--fixed']; refs = json.load(open(store + '/refs.json')); cache = run + '/single' + ('' if Q8 else '_float') + (f'_lm{LM}' if LM else '') + '.json'; r = json.load(open(cache)) if os.path.exists(cache) else {}
    if FIXED: os.environ['FIXED'] = '1'                 # for the worker processes
    have = {json.loads(l)['key'] for l in open(run + '/large:lip.jsonl')} & {json.loads(l)['key'] for l in open(run + '/hush.jsonl')}   # completely decoded
    need = {'main + second', 'main + FLARE', 'main + second + FLARE'} | (set() if FIXED else {'main', 'second', 'second + FLARE', 'FLARE'})
    todo = [k for k in sorted(refs) if k in have and not need <= set(r.get(k, {})) and (not FIXED or refs[k]['part'] == 'report')]
    if todo:
        with cf.ProcessPoolExecutor(int(os.environ.get('WORKERS', 4)), get_context('spawn'), start, (run,)) as p:
            for x in cf.as_completed([p.submit(one, k) for k in todo]): k, v = x.result(); r[k] = v; json.dump(r, open(cache + '.tmp', 'w')); os.replace(cache + '.tmp', cache)
    parts = {p: [k for k in sorted(r) if k in refs and refs[k]['part'] == p] for p in (['report'] if FIXED else ['tune', 'report'])}
    if any('part130' in v for v in refs.values()):
        q = lambda *w: [k for k in sorted(r) if k in refs and refs[k]['part130'] in w]
        parts = {'NEW speakers (untouched when the method was fixed)': q('new'), 'first 130 (the method was chosen here)': q('first'), 'all of dev': q('first', 'new', 'later')}
        kind = lambda ks, w: [k for k in ks if refs[k]['kind'] == w]
        for w in ('webcam', 'studio or field'): parts[f'new speakers, {w}'] = kind(q('new'), w)
        for w in ('webcam', 'studio or field'): parts[f'all of dev, {w}'] = kind(q('first', 'new', 'later'), w)
    for name, ks in parts.items():
        if ks: show(name, ks, refs, r)
