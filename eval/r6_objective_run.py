"""Train and score variants of personal training; one JSON per job, finished jobs are skipped (safe to stop and resume).
  python eval/r6_objective_run.py --corpus lombard --spk s2,s5 --variants base,mwer --seeds 0,1 --n 20 [--threads 2] [--part 0/2]
  python eval/r6_objective_run.py --parity          # fit() == hush.adapt.adapt on random clips
Jobs of all speakers x variants x seeds are shared out by --part i/k over k processes."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import r6_objective_lib as L

SUSPECT = ('R010', 'R013', 'S03_R017_0018450', 'S03_R017_0050693', 'S03_R017_0054577')
VARIANTS = {
    'none': None,
    's_none': None, 's_base': {},                                # the same two from other starting weights (R6_START)
    'base': {},                                                  # today's recipe
    'long': dict(epochs=12),                                     # today's recipe for as long as 'contrast' takes
    'frontend': dict(mode='frontend'), 'norms': dict(mode='norms'), 'conv3d': dict(mode='conv3d'), 'trunk': dict(mode='trunk'),
    'low': dict(mode='frontend+low'),
    'ctc0': dict(ctc_weight=0.0), 'ctc3': dict(ctc_weight=0.3), 'ctc1': dict(ctc_weight=1.0),
    'mwer': dict(mwer=1.0, list_from=0, refresh=0),              # lists from the original models, never refreshed
    'mwer_r1': dict(mwer=1.0, list_from=0, refresh=1),           # new lists before every pass
    'mwer_r2': dict(mwer=1.0, list_from=0, refresh=2),
    'mwer3': dict(mwer=3.0, list_from=0, refresh=0),
    'mwer_solo': dict(mwer=1.0, list_from=0, vote=False),
    'contrast': dict(contrast=1.0, list_from=0, refresh=0),
    'contrast_r2': dict(contrast=1.0, list_from=0, refresh=2),
    'team1': dict(team=1.0), 'team5': dict(team=0.5),
    'ema': dict(ema=0.98),
    'blend25': dict(blend=0.25), 'blend50': dict(blend=0.5), 'blend75': dict(blend=0.75),   # no training: part of the way from the original to 'base'
    # 'base' without training clips that may teach the wrong thing: recordings whose sound and picture may be apart (R010, R013) and
    # clips whose crop leaves the mouth (eval/r6_objective_crops.py). S02: 17 clips, S03: 15; the others lose none.
    'clean': dict(skip=SUSPECT),
    'fewer': dict(skip=SUSPECT, swap=True),                     # control: keeps those, drops as many other clips (drawn by seed)
    **{f'sel_{m}': dict(select=m) for m in ('rand', 'words', 'vis', 'hard', 'easy', 'lossy')},  # which 20 clips (eval/r6_objective_select.py)
}


def path(corpus, spk, var, n, seed, ext='json'):
    d = f'{L.OUT}/{corpus}'; os.makedirs(d, exist_ok=True)
    return f'{d}/{spk}_{var}_n{n}_s{seed}.{ext}'


def save_states(states, p):
    torch.save([None if s is None else {k: v.half() for k, v in s.items()} for s in states], p + '.tmp'); os.replace(p + '.tmp', p)


def load_states(p):
    return [None if s is None else {k: v.float() for k, v in s.items()} for s in torch.load(p, weights_only=True)]


def score(rec, test):
    tok = L.A.Tokenizer(rec.token_list); t = time.time()
    rows = L.decode_test(rec, test)
    return dict(rows=rows, wer=round(100 * sum(r[0] for r in rows) / sum(r[1] for r in rows), 2), decode_s=round(time.time() - t, 1),
                held=[L.held_loss(m, test, tok) for m in rec.models()])


def job(corpus, spk, var, n, seed, save=True):
    out = path(corpus, spk, var, n, seed)
    if os.path.exists(out): return
    if var.startswith('s_') != bool(L.START): raise SystemExit(f'{var}: R6_START must be set for s_ variants and only for them')
    rec = L.recognizer(); rec.unload_adapter()
    orig = [L.state(m, L.pick_names(m, 'frontend+low')) for m in rec.models()]
    test = L.clips(corpus, spk, 'test')
    cfg = VARIANTS[var]; r = dict(corpus=corpus, spk=spk, var=var, n=n, seed=seed, start=L.start_hash())
    try:
        if cfg and 'blend' in cfg:   # needs the finished 'base' run of the same seed
            for m, o, s in zip(rec.models(), orig, load_states(path(corpus, spk, 'base', n, seed, 'pt'))):
                L.put(m, {k: o[k] + cfg['blend'] * (v - o[k]) for k, v in s.items()})
        elif cfg is not None:
            cfg = dict(cfg); how = cfg.pop('select', None); skip = cfg.pop('skip', ()); swap = cfg.pop('swap', False)
            train = L.clips(corpus, spk, 'pool', None if how else n)
            out_ = {c[0] for c in train if any(x in c[0] for x in skip)}
            if swap: out_ = set(np.random.default_rng(500 + seed).choice([c[0] for c in train if c[0] not in out_], len(out_), replace=False))
            train = [c for c in train if c[0] not in out_]; r['trained_on'] = [c[0] for c in train]
            if how:
                from r6_objective_select import choose
                tok = L.A.Tokenizer(rec.token_list)
                lo = [sum(L.held_loss(m, [c], tok)[0][0] for m in rec.models()) for c in train] if how == 'lossy' else None
                train = [train[i] for i in choose(how, [x for _, _, x in train], n, seed, rec, lo)]
                r.update(chosen=[k for k, _, _ in train], seconds=sum(len(c) for _, c, _ in train) / 25)
            t = time.time()
            f = L.fit(rec, [(c, x) for _, c, x in train], seed=seed, **cfg)
            r.update(minutes=round((time.time() - t) / 60, 2), list_s=round(f['decode_s'], 1), loss=f['loss'])
            if save: save_states(f['states'], path(corpus, spk, var, n, seed, 'pt'))
            if f['ema'][0]:
                for m, s in zip(rec.models(), f['ema']): L.put(m, s)
        r.update(score(rec, test), gb=round(L.peak_gb(), 1))
    finally:
        for m, s in zip(rec.models(), orig): L.put(m, s)
    json.dump(r, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
    print(spk, var, n, seed, r['wer'], r.get('minutes'), r['decode_s'], r['gb'], flush=True)


def parity():
    import copy
    rng = np.random.default_rng(0); rec = L.recognizer()
    data = [(rng.integers(0, 255, (30, 96, 96), dtype=np.uint8), t) for t in ('HELLO THERE', 'HOW ARE YOU TODAY')]
    names = L.pick_names(rec.model, 'frontend+norms'); o = L.state(rec.model, names)
    a = L.A.adapt(rec, data, epochs=2, seed=3, log=lambda *_: None); L.put(rec.model, o)
    b = L.fit(rec, data, which=(0,), epochs=2, seed=3)['states'][0]
    print('largest difference between hush.adapt and fit():', max(float((a[k] - b[k]).abs().max()) for k in a),
          ' (largest change by training:', max(float((a[k] - o[k]).abs().max()) for k in a), ')')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default='cohort'); ap.add_argument('--spk', default=''); ap.add_argument('--variants', default='none,base')
    ap.add_argument('--seeds', default='0'); ap.add_argument('--n', type=int, default=20); ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--part', default='0/1'); ap.add_argument('--parity', action='store_true')
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    if a.parity: parity(); sys.exit()
    i, k = map(int, a.part.split('/'))
    jobs = [(a.corpus, s, v, a.n, int(sd)) for v in a.variants.split(',') for sd in (a.seeds.split(',') if not v.endswith('none') else ['0']) for s in a.spk.split(',')]
    for j in jobs[i::k]: job(*j)
