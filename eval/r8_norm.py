"""Round 8: does a person's own mean and spread help Hush's main model when it was TRAINED to expect them? Plan and rules: docs/research/r8_norm.md.

    python eval/r8_norm.py people                  # who is in which clip (faces, recording by recording); which clips are scored. Counts only
    python eval/r8_norm.py stats [--jobs 4]        # mean and spread of the picture front end's 512 numbers for every clip; resumable
    python eval/r8_norm.py read RUN[:own5,plain] ... [--jobs 4]  # RUN: trained by r6_opentrain_train.py, or 'base'. Every way of HOW unless named; resumable
    python eval/r8_norm.py gate PLAIN OWN | spread PLAIN,PLAIN,.. | report PLAIN,PLAIN,.. OWN,OWN,.. [SELF,..]

Where: between the picture front end (never trained here) and the encoder's input projection. z = (f - m) / s * S + M: m, s from K other clips of the
person; M, S from the training people. So 'plain', no clip of the person, is the same sum with the training people's numbers: it changes nothing."""
import glob, hashlib, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
OT = os.environ.get('OT', '/home/user/data/ot'); LEAST = 2; K = 5                      # other clips a person must have; clips that give the numbers
HOW = dict(plain=('plain', 'own5'), own5=('own5', 'plain', 'other5', 'far5', 'own1', 'own20'), self=('self',))   # ways of reading each arm
DECIDE = dict(plain=('plain',), own5=('own5', 'other5'), self=('self',))                                          # these for every seed; the others for seed 0 alone, and never on clear video
SCORED = dict(dev=(6, 8), clear=(6, 6))   # people with at least .. clips, at most .. of them scored
h = lambda *a: int(hashlib.md5('|'.join(map(str, a)).encode()).hexdigest(), 16)


def together(n, s, q):
    """Mean and spread of all frames of several clips. n: (k,), s and q: (k, d), sums of the numbers and of their squares."""
    N = n.sum(); m = s.sum(0) / N; return m, np.sqrt(np.maximum(q.sum(0) / N - m * m, 1e-12))


def turn(m, s, M, S):
    """(scale, shift) of z = (f - m) / s * S + M. A number that hardly moves in the few clips is not blown up more than tenfold."""
    a = S / np.maximum(s, .1 * S); return a.astype(np.float32), (M - a * m).astype(np.float32)


def itself(f, seen=None):
    """(scale-free) mean and spread of each clip's own frames. f: (B, T, d); seen: (B, T), False where the picture was blanked in training."""
    w = f.new_ones(f.shape[:2] + (1,)) if seen is None else seen[..., None].to(f.dtype); n = w.sum(1, keepdim=True).clamp(min=1); m = (f * w).sum(1, keepdim=True) / n
    return m, (((f - m) ** 2 * w).sum(1, keepdim=True) / n).clamp(min=1e-12).sqrt()


def seen(x):
    """(B, 1, T, H, W) -> (B, T): frames whose features come from real pictures: not blanked, nor within 2 frames of a blank one (the front end looks 5 frames wide)."""
    import torch
    blank = (x == 0).flatten(3).all(-1)[:, 0].float(); return torch.nn.functional.max_pool1d(blank[:, None], 5, 1, 2)[:, 0] == 0


def picked(ids, clip, k, *key):
    """k of the person's clips by hash, never `clip` itself."""
    return sorted((i for i in ids if i != clip), key=lambda i: h('own', clip, i, *key))[:k]


class Own:
    """Who said what, and everybody's numbers."""
    def __init__(self, who=None, stats=None):
        self.who = who or json.load(open(f'{OT}/idx/r8_people.json')); self.time = {}
        z = stats or np.load(f'{OT}/r8_stats.npz'); self.at = {str(i): k for k, i in enumerate(z['ids'])}; self.n, self.s, self.q = z['n'], z['s'], z['q']; self.of = {}
        for i, p in self.who.items(): self.of.setdefault(p['person'], []).append(i)
        self.people = {}
        for p in self.of: self.people.setdefault(self.who[self.of[p][0]]['part'], []).append(p)
        T = [together(self.n[k], self.s[k, 0], self.q[k, 0]) for p in sorted(self.people['train']) for k in [[self.at[i] for i in self.of[p]]]]
        self.M, self.S = np.mean([m for m, _ in T], 0), np.sqrt(np.mean([s * s for _, s in T], 0))         # every training person counts once

    def by(self, ids, mirrored=0): k = [self.at[i] for i in ids]; return turn(*together(self.n[k], self.s[k, mirrored], self.q[k, mirrored]), self.M, self.S)

    def stranger(self, clip, *key):
        w = self.who[clip]; P = [p for p in self.people[w['part']] if p != w['person'] and len(self.of[p]) >= K]; return P[h('other', clip, *key) % len(P)]

    def clips(self, clip, how, *key):
        """The clips that give the numbers for this clip; none for 'plain'."""
        if how == 'plain': return []
        if how == 'far5':                                            # the five farthest away in the recording
            t = lambda i: self.time[i]; return sorted((i for i in self.of[self.who[clip]['person']] if i != clip), key=lambda i: (-abs(t(i) - t(clip)), i))[:K]
        k = int(how.lstrip('ownther')); return picked(self.of[self.who[clip]['person'] if how.startswith('own') else self.stranger(clip, *key)], clip, k, *key)

    def turn(self, clip, how, *key, mirrored=0):
        ids = self.clips(clip, how, *key); return self.by(ids, mirrored) if ids else (np.ones_like(self.M, np.float32), np.zeros_like(self.M, np.float32))


def people():
    import r6_opentrain_data as D, r6_opentrain_faces as F
    V = dict(np.load(f'{OT}/faces.npz')); others = D.study(); L = {f"{t['id']}#{s['k']}" for t in map(json.loads, open(f'{ROOT}/eval/r6_opentrain_final.jsonl')) for s in t['segments'] if s['split'] == 'train'}
    C = [c for c in D.clips() if c['split'] in ('clear', 'clear-dev') or (c['split'] == 'train' and c['id'] in L) or (c['split'] == 'dev' and c['talk'] not in others)]; g, who = {}, {}
    for c in C:
        if c['id'] in V and V[c['id']].any(): g.setdefault((c['split'], c['talk']), []).append(c['id'])
    for (part, talk), ids in sorted(g.items()):
        for n, p in enumerate(F.people(sorted(ids), V)):
            if len(p) > LEAST: who.update({i: dict(person=f'{talk}/{n}', part=part) for i in p})
    of, score = {}, {}
    for i, w in who.items(): of.setdefault((w['part'], w['person']), []).append(i)
    for part, (least, most) in SCORED.items():
        for (q, p), ids in of.items():
            if q == {'dev': 'dev', 'clear': 'clear-dev'}[part] and len(ids) >= least: score.setdefault(part, []).extend(sorted(ids, key=lambda i: h('scored', i))[:most])
    json.dump(who, open(f'{OT}/idx/r8_people.json', 'w')); json.dump(score, open(f'{OT}/idx/r8_scored.json', 'w')); words = {c['id']: len(c['text'].split()) for c in C}
    for part in ('train', 'clear', 'dev', 'clear-dev'):
        n = [len(v) for (q, _), v in of.items() if q == part]; print(part, sum(c['split'] == part for c in C), 'clips; used', sum(n), 'of', len(n), 'people; people with at least 6 / 21 clips', sum(x >= 6 for x in n), sum(x >= 21 for x in n))
    for part, ids in score.items(): print('scored', part, len(ids), 'clips,', len({who[i]['person'] for i in ids}), 'people,', sum(words[i] for i in ids), 'words; clips list', hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()[:12])


def spawn(jobs, work):
    pids = []
    for w in range(jobs):
        pid = os.fork()
        if pid: pids.append(pid); continue
        code = 1
        try: work(w); code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    if any(os.waitpid(p, 0)[1] for p in pids): raise SystemExit('a process failed: run again, finished clips are kept')


def stats(jobs, only=0):
    import torch; torch.set_num_threads(1)
    import r6_opentrain_data as D
    from r6_opentrain_train import base_model
    from hush.adapt import to_input
    who = json.load(open(f'{OT}/idx/r8_people.json')); C = [c for c in D.clips() if c['id'] in who]; net = base_model('main')[0].eval().encoder.frontend; os.makedirs(f'{OT}/r8_stats', exist_ok=True)
    talks = sorted({c['talk'] for c in C}); talks = talks[:only] if only else talks
    def work(w):
        for t in talks[w::jobs]:
            f = f'{OT}/r8_stats/{t}.npz'
            if os.path.exists(f): continue
            ids, n, s, q = [], [], [], []
            for c in (c for c in C if c['talk'] == t):
                x = D.crops(c); y = torch.stack([to_input(x), to_input(x[:, :, ::-1])])                    # mirrored too: training mirrors half of the clips
                with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16): z = torch.cat([net(k[None]) for k in y]).double()
                ids.append(c['id']); n.append(z.shape[1]); s.append(z.sum(1).numpy()); q.append((z * z).sum(1).numpy())
            np.savez(f + '.tmp.npz', ids=ids, n=n, s=np.stack(s), q=np.stack(q)); os.replace(f + '.tmp.npz', f)
    spawn(jobs, work)
    if only: return
    Z = [np.load(f'{OT}/r8_stats/{t}.npz') for t in talks]; np.savez(f'{OT}/r8_stats.npz', **{k: np.concatenate([z[k] for z in Z]) for k in ('ids', 'n', 's', 'q')}); print(sum(len(z['ids']) for z in Z), 'clips')


def clip_loss(m, enc, y, ctc_weight=.1):
    """The training loss of one clip per word piece (hush.adapt.loss_fn), in 32 bits."""
    import torch
    from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
    from espnet.nets.pytorch_backend.transformer.mask import target_mask
    y = torch.tensor(y); a, b = add_sos_eos(y[None], m.sos, m.eos, m.ignore_id); ctc = torch.nn.functional.ctc_loss(m.ctc.ctc_lo(enc).log_softmax(-1).transpose(0, 1), y[None], torch.tensor([enc.shape[1]]), torch.tensor([len(y)]), blank=0, zero_infinity=True)
    return float(ctc_weight * ctc + (1 - ctc_weight) * m.criterion(m.decoder(a, target_mask(a, m.ignore_id), enc, None)[0], b)) / len(y)


def arm(run): return next((a for a in ('own5', 'self') if a in run), 'plain')


def read(runs, jobs, hows=None, share=.75):
    """Main model alone, as the app reads (8-bit decoder, beam 20), language model 0.15; 75% of the way from the published weights, as c25."""
    import torch; torch.set_num_threads(1)
    import r6_opentrain_data as D
    from hush.adapt import Tokenizer, normalize_text
    from hush.recognizer import Recognizer
    from hush.stream import encoder_tail
    from hush.trainer import word_errors
    own = Own(); score = json.load(open(f'{OT}/idx/r8_scored.json')); part = {i: p for p, ids in score.items() for i in ids}; A = D.clips(); C = [c for c in A if c['id'] in part]; own.time = {c['id']: c['t0'] for c in A}
    rec = Recognizer(device='cpu', beam=20, quantize=True, lm_weight=.15); m = rec.model; tok = Tokenizer(rec.token_list); P = dict(m.named_parameters()); os.makedirs(f'{OT}/r8', exist_ok=True)
    def work(w):
        out = open(f'{OT}/r8/{w}.jsonl', 'a'); done = {(r['run'], r['how'], r['clip']) for f in glob.glob(f'{OT}/r8/*.jsonl') for r in map(json.loads, open(f))}; F = {}
        with torch.no_grad():
            for run in runs:
                sd = {} if run == 'base' else torch.load(max(glob.glob(f'{OT}/runs/{run}/ema_*.pt'), key=lambda f: int(f.split('_')[-1][:-3])), map_location='cpu'); keep = {k: P[k].clone() for k in sd}
                for k, v in sd.items(): P[k].lerp_(v.float(), share)
                rec._weights_changed()
                for c in C[w::jobs]:
                    for how in hows or HOW[arm(run)]:
                        if not hows and how not in DECIDE[arm(run)] and (part[c['id']] == 'clear' or not run.endswith('_s0')): continue
                        if (run, how, c['id']) in done: continue
                        if c['id'] not in F: F[c['id']] = m.encoder.frontend(rec.normalize(D.crops(c)).unsqueeze(0))
                        if how == 'self': (mm, ss), f = itself(F[c['id']]), F[c['id']]; f = (f - mm) / torch.maximum(ss, .1 * torch.tensor(own.S)).float() * torch.tensor(own.S).float() + torch.tensor(own.M).float()
                        else: a, b = own.turn(c['id'], how); f = F[c['id']] * torch.from_numpy(a) + torch.from_numpy(b)
                        enc = encoder_tail(rec._conformer(m), f); y = tok(c['text']); hs = rec._search(enc[0], 1); t = normalize_text(rec.tokens_to_text(hs[0].yseq.tolist()) if hs else '')
                        ref = normalize_text(c['text']); out.write(json.dumps(dict(run=run, how=how, clip=c['id'], part=part[c['id']], person=own.who[c['id']]['person'], err=word_errors(ref, t), n=len(ref.split()), loss=round(clip_loss(m, enc, y), 5))) + '\n'); out.flush()
                for k, v in keep.items(): P[k].copy_(v)
    spawn(jobs, work)


# ------------------------------------------------------------------ counting; no text and no names are kept in the files read here
def rows():
    R = {}
    for f in glob.glob(f'{OT}/r8/*.jsonl'):
        for r in map(json.loads, open(f)): R[r['run'], r['how'], r['clip']] = r
    return R


def compare(R, new, old, part='dev', what='err', draws=10000):
    """new, old: [(run, how), ...], seeds of one arm, averaged clip by clip. Difference of the people's own rates (each person counts once), 95% over people."""
    if not new: return None
    ids = sorted(set.intersection(*({k[2] for k, r in R.items() if k[:2] == a and r['part'] == part} for a in new + old))); who = {i: R[(*new[0], i)]['person'] for i in ids}; P = sorted(set(who.values())); d = []
    if not ids: return None
    for p in P:
        q = [i for i in ids if who[i] == p]; w = np.array([R[(*new[0], i)]['n'] if what == 'err' else 1 for i in q], float); v = lambda A: np.mean([[R[(*a, i)][what] for i in q] for a in A], 0).sum() / w.sum() * (100 if what == 'err' else 1); d.append((v(new), v(old)))
    d = np.array(d); x = d[:, 0] - d[:, 1]; g = np.random.default_rng(0); lo, hi = np.percentile(x[g.integers(0, len(x), (draws, len(x)))].mean(1), [2.5, 97.5]); flips = np.abs((g.choice([-1, 1], (draws, len(x))) * x).mean(1)) >= abs(x.mean()) - 1e-12
    return dict(new=d[:, 0].mean(), old=d[:, 1].mean(), d=x.mean(), lo=lo, hi=hi, p=flips.mean(), better=int((x < 0).sum()), worse=int((x > 0).sum()), people=len(P), clips=len(ids), words=int(sum(R[(*new[0], i)]['n'] for i in ids)), wrong=tuple(round(float(np.mean([sum(R[(*a, i)][what] for i in ids) for a in A])), 1) for A in (old, new)))


def line(name, c, digits=2):
    if c is None: print(f'  {name:58s} none'); return
    print(f"  {name:58s} {c['old']:.{digits}f} -> {c['new']:.{digits}f}  {c['d']:+.{digits}f} [{c['lo']:+.{digits}f}, {c['hi']:+.{digits}f}] p {c['p']:.3f}  people better/worse {c['better']}/{c['worse']} of {c['people']}; {c['clips']} clips, {c['words']} words, summed {c['wrong'][0]} -> {c['wrong'][1]}")


def gate(plain, own):
    R = rows(); w, l = compare(R, [(own, 'own5')], [(plain, 'plain')]), compare(R, [(own, 'own5')], [(plain, 'plain')], what='loss')
    if w is None or w['clips'] < 423: raise SystemExit('not all clips are read yet')
    line('words wrong, %: trained and read with own - without', w); line('loss per word piece', l, 4)
    print('GATE:', 'closed: something is broken, stop' if w['d'] > 3 and w['lo'] > 0 else 'open'); return R


def verdict(main, clear, other=None, self_plain=None, own_self=None):
    """The rule of docs/research/r8_norm.md. main: own five - without; other: own five - a stranger's, same weights; the last two need the third arm."""
    if main['hi'] >= 0: return 'no' if main['lo'] > -1 else 'not shown'
    if clear['d'] > 2: return 'better on webcams, worse on clear video'
    if own_self is None: return 'training this way helps; source open: train the self arm'
    if own_self['hi'] < 0 and other['hi'] < 0: return 'training this way helps, and it is the five clips'
    if self_plain['hi'] < 0 and own_self['lo'] > -1: return 'normalising helps, no clips needed'
    return 'training this way helps, source not shown'


def spread(plain):
    """How far trainings of ONE arm differ per person: known before the other arm is read, so that the number of seeds is not chosen by the result."""
    R = rows(); d = []
    for i, a in enumerate(plain):
        for b in plain[:i]:
            by = {}
            for (run, how, c), r in R.items():
                if how == 'plain' and run in (a, b) and r['part'] == 'dev': by.setdefault(r['person'], {}).setdefault(run, []).append(r)
            x = [100 * (sum(r['err'] for r in v[a]) - sum(r['err'] for r in v[b])) / sum(r['n'] for r in v[a]) for v in by.values()]; d.append(np.std(x, ddof=1)); print(f'  {a} - {b}: spread over {len(x)} people {d[-1]:.1f} points')
    s = np.sqrt(np.mean(np.square(d)) / len(plain)); print(f'SPREAD two single trainings {np.sqrt(np.mean(np.square(d))):.1f}; two arms of {len(plain)} seeds, from seeds alone, {s:.1f} (limit 6):', 'add seeds 3 and 4' if s > 6 else 'enough seeds')


def report(plain, own, itself_=()):
    R = rows(); have = {k[:2] for k in R}; a = lambda runs, how: [(r, how) for r in runs]; two = lambda x, p, y, q: ([(r, p) for r, t in zip(x, y) if {(r, p), (t, q)} <= have], [(t, q) for r, t in zip(x, y) if {(r, p), (t, q)} <= have]); put = lambda n, *x, **k: (line(n, c := compare(R, *x, **k), 4 if k.get('what') == 'loss' else 2), c)[1]; three = {}
    print('webcam, people outside training'); main = put('MAIN trained and read with own 5 - without', a(own, 'own5'), a(plain, 'plain')); other = put('own 5 - a stranger\'s 5, same weights', a(own, 'own5'), a(own, 'other5'))
    if itself_: three = dict(self_plain=put('trained and read with the clip\'s own numbers - without', a(itself_, 'self'), a(plain, 'plain')), own_self=put('own 5 - the clip\'s own numbers, each trained so', a(own, 'own5'), a(itself_, 'self')))
    put('described: own 5 - no clip of the person, same weights, seed 0', *two(own, 'own5', own, 'plain')); put('trained so, no clip of the person - without, seed 0', *two(own, 'plain', plain, 'plain'))
    put('only at reading time: own 5 - without, seed 0', *two(plain, 'own5', plain, 'plain'))
    for how in ('own1', 'own20', 'far5'): put(f'{how} - own5, same weights, seed 0', *two(own, how, own, 'own5'))
    for p, o in zip(plain, own): put(f'one seed: {o} - {p}', [(o, 'own5')], [(p, 'plain')])
    put('MAIN, loss per word piece', a(own, 'own5'), a(plain, 'plain'), what='loss')
    print('clear video, people outside training'); clear = put('trained and read with own 5 - without', a(own, 'own5'), a(plain, 'plain'), part='clear')
    if itself_: put('trained and read with the clip\'s own numbers - without', a(itself_, 'self'), a(plain, 'plain'), part='clear')
    print('VERDICT:', verdict(main, clear, other, **three))


if __name__ == '__main__':
    a = sys.argv[1:]; jobs = int(a[a.index('--jobs') + 1]) if '--jobs' in a else 4; a = [x for i, x in enumerate(a) if x != '--jobs' and (i == 0 or a[i - 1] != '--jobs')]
    if a[0] == 'people': people()
    elif a[0] == 'stats': stats(jobs)
    elif a[0] == 'read':
        for x in a[1:]: run, _, w = x.partition(':'); read([run], jobs, w.split(',') if w else None)
    elif a[0] == 'gate': gate(*a[1:])
    elif a[0] == 'spread': spread(a[1].split(','))
    elif a[0] == 'report': report(*(x.split(',') for x in a[1:]))
