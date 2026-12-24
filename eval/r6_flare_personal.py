"""Personal training: Hush's recipe on Hush, its counterpart on FLARE, and the vote of the two, on unseen sentences.
  python eval/r6_flare_personal.py run PEOPLE.json STORE OUT ARM [ARM ...] [--part 0/2 --threads 2]   # resumable, one file per person and arm
  python eval/r6_flare_personal.py report PEOPLE.json OUT [group]
PEOPLE: {person: {group, train: [[key, text]...], test: [[key, text]...]}}; STORE/<key>.npz holds lip (and face).
ARM: 'hush0' (as shipped), 'hush' (trained by hush/adapt.py; hush@1: with seed 1), or FLARE: size:mode:train streams:test streams[:lr[:drop[:seed]]],
mode '0' = as shipped. Example: large:front:lip:lip, large:front:lip:lip+face, large:lora:lip+face:lip+face:3e-4."""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_flare_lib import DATA, boot, errors, norm

LM = float(os.environ.get('LM', 0.3))      # the language model's weight: 0.3 for the runs on S02-S06, LM=0.15 as in the app since; keep the results of each in a folder of their own


def path(out, arm, who): return f'{out}/{arm.replace("+", "_").replace(":", "-").replace("/", "r")}/{who}'


def run_hush(P, clip, trained, seed=0):
    from hush.adapt import adapt_models
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    rec = Recognizer(beam=20, lm_weight=LM, second_model=SECOND_MODEL, quantize=False); t = time.time()   # training needs the 32-bit decoders
    if trained: adapt_models(rec, [(clip(k)['lip'], x) for k, x in P['train']], seed=seed)
    t = time.time() - t; res = []
    for k, x in P['test']:
        e = rec.encode(clip(k)['lip']); res.append((k, e, [dict(text=h['text'], score=h['score'], scores=h['scores'], ntok=h['ntok']) for h in rec.decode(e, 20)]))
    return t, res


def run_flare(P, clip, arm):
    from hush.flare_train import train
    from hush.flare import Flare
    size, mode, tr, te, *x = arm.split(':'); lr = float(x[0]) if x else 1e-4; drop = float(x[1]) if len(x) > 1 else 0.; seed = int(x[2]) if len(x) > 2 else 0
    m = Flare.load(f'{DATA}/{size}/flare.pt'); t = time.time(); rank = int(mode.split('/')[1]) if '/' in mode else 0; mode = mode.split('/')[0]
    if mode != '0':     # mode/32: keep only the 32 strongest directions of what training changed in each matrix
        c = [clip(k) for k, _ in P['train']]; learned = train(m, [(z['lip'], z['face'] if 'face' in tr else None, x) for z, (_, x) in zip(c, P['train'])], mode, 5, lr, drop, seed, log=lambda s: None)
        if rank:
            from hush.flare_train import apply, compress
            m = Flare.load(f'{DATA}/{size}/flare.pt'); own = m.state_dict(); small = compress(learned, lambda k: own[k], rank); del learned; apply(m, small)
            print(f'  personal part {sum(v.numel() for v in small.values()) * 2 / 1e6:.0f} MB in 16 bits', flush=True)
    t = time.time() - t; res = []
    with torch.inference_mode():
        for k, x in P['test']:
            z = clip(k); e = m.encode(*(m.normalize(z[s]) if s in te.split('+') else None for s in ('lip', 'face'))); lp, n = m.score(e, [x])
            res.append((k, (e[0],), dict(true=lp[0] / n[0], list=[dict(text=m.text(i), logp=l) for _, i, l in m.beam(e, 20, 20)])))
    return t, res


def _vote(a):
    global REC, VOTE, FILES
    out, kind, h, f, w, k = a
    if 'REC' not in globals():
        import copy
        from eval.mbr_lib import load_decoders
        from hush.flare_vote import FlareVoter
        torch.set_num_threads(1); Q = not os.environ.get('FLOAT'); both, singles = load_decoders(20, Q); [bs.weights.update(lm=LM) for bs in (both.beam_search, *singles)]; one = copy.copy(both); one.model2, one.voting, one.beam_search, one._fast = None, False, singles[0], None; REC = dict(PRIMARY=one, SECONDARY=both)
        VOTE = FlareVoter(f'{DATA}/large/flare.pt', quantize=Q); FILES = {}
    for x in (h, f):
        if (x, w) not in FILES: FILES[x, w] = torch.load(f'{out}/{x}/{w}.pt', weights_only=True)
    e, enc = tuple(x.float() for x in FILES[h, w][k]['enc']), FILES[f, w][k]['enc'][0].float()[None]; e = e[0] if kind == 'PRIMARY' else e; r = REC[kind]   # neither training touches a decoder
    with torch.no_grad(): return f'{kind}|{h}|{f}|{w}|{k}', norm(VOTE(r, e, r.decode(e, 10), VOTE.hear(enc))[0]['text'])


def report(people, out, group):
    P = {w: p for w, p in people.items() if group in (None, p.get('group'))}
    arms = sorted({os.path.dirname(os.path.relpath(f, out)) for f in glob.glob(out + '/*/*.pt')}); L = {(a, w): torch.load(f'{out}/{a}/{w}.pt', weights_only=True) for a in arms for w in P if os.path.exists(f'{out}/{a}/{w}.pt')}
    arms = [a for a in arms if all((a, w) in L for w in P)]; print(f'{len(P)} people with every arm: {", ".join(P)}'); ref = {w: {k: norm(x) for k, x in p['test']} for w, p in P.items()}
    rows = [(w, k) for w in P for k in ref[w]]; n = [len(ref[w][k].split()) for w, k in rows]; spk = [w for w, _ in rows]; E = {}
    top = lambda l: norm(l[0]['text']) if l else ''
    for a in arms:
        hyp = {(w, k): top(L[a, w][k]['out'] if isinstance(L[a, w][k]['out'], list) else L[a, w][k]['out']['list']) for w, k in rows}; E[a] = [errors(ref[w][k], hyp[w, k]) for w, k in rows]
    cache = out + '/votes.json'; V = json.load(open(cache)) if os.path.exists(cache) else {}
    # the PRIMARY vote (main Hush model + FLARE Large): both as shipped, both trained, or only Hush's side trained
    H = [a for a in arms if a.startswith('hush')]; same = lambda h, f: h == 'hush0' or f.endswith('-0-1') == ('@' in h)   # first seeds together, second seeds together
    pairs = [(h, f) for h in H for f in arms if f.startswith('large-') and f.endswith(('-lip', '-lip_face', '-lip-3e-4', '-lip-1e-4-0-1', '-lip-3e-4-0-1')) and (h != 'hush0' or f.startswith('large-0-')) and (f.startswith('large-0-') or same(h, f))]
    pairs = [('PRIMARY', *p) for p in pairs] + [('SECONDARY', h, f) for h, f in pairs if (h == 'hush0' or 'lora' in f) and not f.endswith('face')]
    V = {('PRIMARY|' + k if k.count('|') == 3 else k): v for k, v in V.items()}
    todo = [(out, t, h, f, w, k) for t, h, f in pairs for w, k in rows if f'{t}|{h}|{f}|{w}|{k}' not in V]
    if todo:
        from multiprocessing import get_context
        with get_context('spawn').Pool(int(os.environ.get('WORKERS', 4))) as p:
            for key, t in p.imap_unordered(_vote, todo, chunksize=4):
                V[key] = t
                if len(V) % 40 == 0: json.dump(V, open(cache, 'w'))
        json.dump(V, open(cache, 'w'))
    for t, h, f in pairs: E[f'{t}: {h} + {f}'] = [errors(ref[w][k], V[f'{t}|{h}|{f}|{w}|{k}']) for w, k in rows]
    mean = lambda *names: [sum(x) / len(names) for x in zip(*(E[n] for n in names))]          # two seeds: the average of their errors
    if 'hush@1' in E:
        E['MEAN of 2 seeds: Hush trained'] = mean('hush', 'hush@1')
        for x in ('enc-lip-lip', 'lora-lip-lip-3e-4'):
            a, b = f'large-{x}', f'large-{x}-0-1' if 'lora' in x else f'large-{x}-1e-4-0-1'
            if a in E and b in E:
                E[f'MEAN of 2 seeds: FLARE {x[:4]} trained'] = mean(a, b)
                for t in ('PRIMARY', 'SECONDARY'):
                    if f'{t}: hush@1 + {b}' in E: E[f'MEAN of 2 seeds: {t}, both trained ({x[:4]})'] = mean(f'{t}: hush + {a}', f'{t}: hush@1 + {b}')
        E['MEAN of 2 seeds: PRIMARY, only Hush trained'] = mean('PRIMARY: hush + large-0-lip-lip', 'PRIMARY: hush@1 + large-0-lip-lip')
    if os.environ.get('COUNTS'):          # wrong words per clip, no text: to put the people of two machines together (r6_flare_counts.py)
        json.dump(dict(clips=[[w, k] for w, k in rows], words=n, errors=E), open(os.environ['COUNTS'], 'w'))
    base = 'MEAN of 2 seeds: Hush trained' if 'hush@1' in E else 'hush' if 'hush' in E else 'hush0'
    for a, e in E.items():
        c = boot(E[base], e, n, spk); s = [a2 for a2 in [a] if a2 in arms]; t = np.mean([L[a, w]['minutes'] for w in P]) if s else float('nan')
        lp = np.mean([L[a, w][k]['out']['true'] for w, k in rows]) if s and a[0] != 'h' else float('nan')
        print(f'{a:62s} {100 * sum(e) / sum(n):5.1f}  against {base} {c[0]:+5.1f} ({c[1]:+.1f} to {c[2]:+.1f} over people)  ' + ' '.join(f'{100 * sum(x for x, q in zip(e, spk) if q == w) / sum(x for x, q in zip(n, spk) if q == w):.0f}' for w in P)
              + (f'  {t:.1f} min training' if t == t else '') + (f', true text {lp:.3f}' if lp == lp else ''))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step'); ap.add_argument('people'); ap.add_argument('rest', nargs='+'); ap.add_argument('--part', default='0/1'); ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(); people = json.load(open(a.people))
    if a.step == 'report': report(people, a.rest[0], a.rest[1] if len(a.rest) > 1 else None); sys.exit()
    torch.set_num_threads(a.threads); store, out, *arms = a.rest; i, n = map(int, a.part.split('/')); jobs = [(w, arm) for arm in arms for w in people]
    for w, arm in jobs[i::n]:
        f = path(out, arm, w) + '.pt'
        if os.path.exists(f): continue
        clip = lambda k: np.load(f'{store}/{k}.npz'); t, res = run_hush(people[w], clip, arm != 'hush0', int(arm[5:] or 0)) if arm.startswith('hush') else run_flare(people[w], clip, arm)
        os.makedirs(os.path.dirname(f), exist_ok=True); torch.save(dict({k: dict(enc=[x.half().clone() for x in e], out=o) for k, e, o in res}, minutes=t / 60), f + '.tmp'); os.replace(f + '.tmp', f); print(w, arm, f'{t / 60:.1f} min', flush=True)
