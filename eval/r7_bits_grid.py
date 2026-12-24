"""Bits read from the lips on Lombard Grid, whose sentences are random (docs/research/r7_bits.md, part B).

  python eval/r7_bits_grid.py crops [--jobs 4]                       # 24 plain sentences per person, made by the app's own pipeline
  FLARE=flare.pt python eval/r7_bits_grid.py read main|second|flare OUT.jsonl [--jobs 4]
  python eval/r7_bits_grid.py report MAIN.jsonl SECOND.jsonl FLARE.jsonl
Data: lombardgrid_front.zip and lombardgrid_json.zip (Zenodo 3736465, CC BY 4.0) in $LOMBARD, default /home/user/data/lombard."""
import argparse, collections, itertools, json, math, os, re, sys, tempfile, time, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
SRC = os.environ.get('LOMBARD', '/home/user/data/lombard'); EACH, K = 24, 16
SLOTS = [dict(b='BIN', l='LAY', p='PLACE', s='SET'), dict(b='BLUE', g='GREEN', r='RED', w='WHITE'), dict(a='AT', b='BY', i='IN', w='WITH'), {c: c.upper() for c in 'abcdefghijklmnopqrstuvxyz'},
         dict(zip('z123456789', 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split())), dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON')]
NAMES = ['command', 'colour', 'preposition', 'letter', 'digit', 'adverb']
RIGHT = re.compile('[blps][bgrw][abiw][a-vx-z][z1-9][anps]')


def sentences():
    """{person: {sentence code: [clip names]}}, correct ones only."""
    z = zipfile.ZipFile(f'{SRC}/lombardgrid_json.zip'); out = collections.defaultdict(lambda: collections.defaultdict(list))
    for n in sorted(z.namelist()):
        if n.endswith('.json'):
            for m in json.loads(z.read(n)):
                if m['STATUS'] == 'CORRECT' and RIGHT.fullmatch(m['UTTERANCE']): out[m['SPKR']][m['UTTERANCE']].append((m['COND'], f"{m['SPKR']}_{m['COND']}_{m['UTTERANCE']}"))
    return out


def chosen():
    """[(person, code, clip name)]: EACH plain sentences per person, drawn with a fixed seed."""
    S, rng, out = sentences(), np.random.default_rng(0), []
    for p in sorted(S):
        L = sorted((u, n) for u, v in S[p].items() for c, n in v if c == 'p'); out += [(p, *L[i]) for i in sorted(rng.permutation(len(L))[:EACH])]
    return out


def _crop(job):
    (p, u, n), path = job; f = f'{SRC}/crops/{n}.npy'
    if os.path.exists(f): return n, 'have'
    from eval.e2e_cremad import HushPipeline, read_video
    with tempfile.NamedTemporaryFile(suffix='.mov') as t:
        t.write(zipfile.ZipFile(f'{SRC}/lombardgrid_front.zip').read(path)); t.flush(); x = HushPipeline().crops(*read_video(t.name))
    if x is None: return n, 'no face'
    np.save(f[:-4] + '.part.npy', x); os.replace(f[:-4] + '.part.npy', f); return n, 'ok'


def crops(jobs):
    from multiprocessing import get_context
    os.makedirs(f'{SRC}/crops', exist_ok=True); names = {os.path.basename(n)[:-4]: n for n in zipfile.ZipFile(f'{SRC}/lombardgrid_front.zip').namelist() if n.endswith('.mov')}
    J = [(c, names[c[2]]) for c in chosen() if c[2] in names]; print(len(chosen()), 'chosen,', len(J), 'have a video', flush=True); st = collections.Counter()
    with get_context('spawn').Pool(jobs, maxtasksperchild=60) as pool:
        for n, s in pool.imap_unordered(_crop, J): st[s] += 1
    print('GRIDCROPS', dict(st), flush=True)


def one(rd, x, code, mems, own, flare):
    """Per slot: log p of each of its words after the true words before it, with the video and by the mixture without it. {way: [[...]] }"""
    add = lambda v: np.logaddexp.reduce(v, 0)
    forms = [[(k, w) for k, v in s.items() for w in ([v, k if k != 'z' else '0'] if flare and i == 4 else [v])] for i, s in enumerate(SLOTS)]      # FLARE writes digits: both spellings
    lists = [[rd.pieces(w) for _, w in f] for f in forms]; true = [[j for j, (k, _) in enumerate(f) if k == c] for f, c in zip(forms, code)]
    def go(last): W = [lists[i][t[last if len(t) > 1 else 0]] for i, t in enumerate(true)]; return W, table_rows(rd, own, W, lists)
    W, P = go(0)
    if flare and P[4][true[4][1]] > P[4][true[4][0]]: W, P = go(1)      # go on in the spelling the model prefers
    used = [lists[i].index(W[i]) for i in range(6)]; M = [table_rows(rd, m, W, lists) for m in mems]; logw = np.zeros(len(mems)); out = dict(video=[], mixture=[])
    for i, s in enumerate(SLOTS):
        m = np.stack([q[i] for q in M]); mix = add(m + (logw - add(logw))[:, None])
        for n, v in (('video', P[i]), ('mixture', mix)): out[n].append([float(add(v[[j for j, (a, _) in enumerate(forms[i]) if a == k]])) for k in s])
        logw = logw + m[:, used[i]]
    return out


def table_rows(rd, mem, W, lists):
    from eval.r7_bits_lib import words_table
    return words_table(rd, mem, W, lists)


def read(name, out, jobs):
    import torch
    from eval.r7_bits_lib import reader
    torch.set_num_threads(1); C = [c for c in chosen() if os.path.exists(f'{SRC}/crops/{c[2]}.npy')]; X = [np.load(f'{SRC}/crops/{c[2]}.npy') for c in C]; rd = reader(name)
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set(); order = [int(i) for i in np.random.default_rng(1).permutation(len(C)) if C[i][2] not in done]; print(len(order), 'to go', flush=True)
    foreign = {i: sorted((j for j in range(len(C)) if C[j][0] != C[i][0]), key=lambda j: (abs(len(X[j]) - len(X[i])), j))[:K] for i in order}; pids = []
    for j in range(jobs):
        pid = os.fork()
        if pid: pids.append(pid); continue
        code = 1
        try:
            memo = {}; t0 = time.time()
            def enc(i):
                if i not in memo: memo[i] = rd.encode(X[i]).half()
                return memo[i].float()
            with open(out, 'a') as f, torch.no_grad():
                for k, i in enumerate(order[j::jobs], 1):
                    r = one(rd, X[i], C[i][1], [enc(m) for m in foreign[i]], rd.encode(X[i]), name == 'flare')
                    f.write(json.dumps(dict(id=C[i][2], speaker=C[i][0], code=C[i][1], frames=len(X[i]), **r)) + '\n'); f.flush()
                    if j == 0 and k % 10 == 0: print(f'{k} of {len(order[j::jobs])}, {(time.time() - t0) / k:.1f} s each', flush=True)
            code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    bad = sum(bool(os.waitpid(p, 0)[1]) for p in pids); print('GRIDFAILED' if bad else 'GRIDREAD', name, flush=True); return not bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['crops', 'read', 'report']); ap.add_argument('files', nargs='*'); ap.add_argument('--jobs', type=int, default=4); a = ap.parse_args()
    if a.what == 'crops': crops(a.jobs)
    elif a.what == 'read': sys.exit(0 if read(*a.files, a.jobs) else 1)
    else:
        from eval.r7_bits_report import grid
        grid(a.files)
