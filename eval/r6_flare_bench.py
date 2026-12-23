"""FLARE against Hush on data that must stay on the coordinator's machine. One command per data set, resumable:

  python eval/r6_flare_bench.py mead [--minutes 45] [--sizes base,large]     # full face: lips+face, lips only, face only
  python eval/r6_flare_bench.py lrs3 [--minutes 45]                          # mouth crops only: lips only
  ... --fixed      # only today's Hush and the fixed methods (r6_flare_single.py) on the report rows; uses what is decoded already

Prints numbers only and appends them to eval/r6_flare_bench_<data>.log. Run the same line again until it says "complete".
Disk: weights 0.33 GB (base) and 0.78 GB (large), fetched once from the authors' page (briefly 1.6 GB more while large is
converted; --sizes base leaves large out), work files about 1 GB in /home/user/data/flare. Memory: at most two processes,
about 5 GB in all. LRS3: rows 0-199 tune, 300-499 report, nothing else is read. MEAD: 50 sentences per speaker, each once;
M007, W040, M005 tune, M009, W036, W038 report.
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import get_context
from eval.r6_flare_lib import *
HERE = os.path.dirname(os.path.abspath(__file__))
MEAD = dict(tune=['M007', 'W040', 'M005'], report=['M009', 'W036', 'W038'])
rank = lambda s: hashlib.sha256(('flare:' + s).encode()).hexdigest()


def lrs3_store(store, n):
    import pyarrow.parquet as pq
    t = pq.read_table('/home/user/data/lrs3test/p0.parquet', columns=['video', 'label']); refs = {}
    for part, a in (('tune', 0), ('report', 300)):
        for i in range(a, a + min(200, n)):
            k = f'{i:04d}'; r = t.slice(i, 1).to_pylist()[0]; refs[k] = dict(ref=norm(r['label']), part=part)
            if not os.path.exists(f'{store}/{k}.npz'): save(f'{store}/{k}.npz', lip=np.array(r['video'], np.uint8))
    return refs


def save(path, **k):
    np.savez(path + '.tmp', **k); os.replace(path + '.tmp.npz', path)


def _mead_one(a):
    f, out = a
    from hush.flare import face_crops
    cv2.setNumThreads(1); g, l = track(f, 720)
    if sum(x is not None for x in l) < 0.5 * len(l) or len(l) < 10: return open(out[:-4] + '.none', 'w').close()
    save(out, lip=mouth_crops(g, l), face=face_crops(g, l))


def mead_store(store, per, until):
    T = json.load(open('/home/user/data/voice/truth.json')); refs, todo = {}, []
    for part, who in MEAD.items():
        for a in who:
            by = {}
            for f in sorted(glob.glob(f'/home/user/data/mead/{a}/*.mp4'), key=lambda f: rank(os.path.basename(f))):
                k = os.path.basename(f)[:-4]
                if k in T: by.setdefault(norm(T[k]), (k, f))       # one clip per sentence, in hash order
            for t, (k, f) in sorted(by.items(), key=lambda x: rank(a + x[0]))[:per]:
                refs[k] = dict(ref=t, spk=a, part=part); out = f'{store}/{k}.npz'
                if not os.path.exists(out) and not os.path.exists(out[:-4] + '.none'): todo.append((f, out))
    with get_context('spawn').Pool(2) as p:
        for _ in p.imap_unordered(_mead_one, todo):
            if time.time() > until: p.terminate(); return None
    return {k: v for k, v in refs.items() if os.path.exists(f'{store}/{k}.npz')}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('data', choices=['lrs3', 'mead']); ap.add_argument('--minutes', type=float, default=45)
    ap.add_argument('--sizes', default='base,large'); ap.add_argument('--fixed', action='store_true'); ap.add_argument('--per', type=int, default=0, help='fewer clips, for a trial'); a = ap.parse_args()
    from hush.flare_get import get
    sizes = ['large'] if a.fixed else a.sizes.split(','); until = time.time() + 60 * a.minutes
    root = f'{DATA}/bench_{a.data}{a.per or ""}'; store, run = root + '/store', root + '/run'; os.makedirs(store, exist_ok=True); os.makedirs(run, exist_ok=True)
    for s in sizes: get(s, DATA)
    if not os.path.exists(root + '/refs.json'):
        refs = lrs3_store(store, a.per or 200) if a.data == 'lrs3' else mead_store(store, a.per or 50, until)
        if refs is None: sys.exit('time is up while cutting faces out: run the same line again')
        json.dump(refs, open(root + '/refs.json', 'w'))
    streams = ['lip'] if a.data == 'lrs3' or a.fixed else ['lip+face', 'lip', 'face']
    systems = ['hush'] + [f'{s}:{m}' for m in streams for s in sizes]; vote = [s for s in systems if not s.endswith(':face')]

    def step(script, *args):
        if time.time() > until - 60: sys.exit('time is up: run the same line again')
        c = subprocess.run([sys.executable, f'{HERE}/{script}', *args], stderr=subprocess.PIPE, text=True, env=dict(os.environ, OMP_WAIT_POLICY='PASSIVE'))
        if c.returncode == 3: sys.exit('time is up: run the same line again')
        if c.returncode: sys.exit('\n'.join(c.stderr.splitlines()[-15:]))
    for s in systems:                      # Hush: one process with 4 threads (its two models are large); FLARE: two with 2
        w = ['--workers', '1', '--threads', '4'] if s == 'hush' else ['--workers', '2', '--threads', '2']
        step('r6_flare_decode.py', store, s, f'{run}/{s}.jsonl', '--enc', f'{run}/enc/{s}', '--until', str(until), *w)
    log = f'{HERE}/r6_flare_bench_{a.data}{"_trial" if a.per else ""}.log'

    def tell(c):
        out = f'\n## {a.data}, {time.strftime("%Y-%m-%d %H:%M", time.gmtime())} UTC\n' + '\n'.join(l for l in c.stdout.splitlines() if 'Warning' not in l) + ('\n' + c.stderr[-2000:] if c.returncode else '')
        print(out); open(log, 'a').write(out + '\n')
        if c.returncode: sys.exit('failed')

    def fixed():                           # one process with 4 threads: both Hush models, their language model and FLARE
        tell(subprocess.run([sys.executable, f'{HERE}/r6_flare_single.py', root, run, '--fixed'], capture_output=True, text=True, env=dict(os.environ, WORKERS='1', THREADS='4', OMP_WAIT_POLICY='PASSIVE')))
    if a.fixed:
        fixed(); print('complete'); sys.exit()
    for s in vote:
        step('r6_flare_vote.py', 'score', run, s, f'{run}/sc_{s}.jsonl', *[f'{run}/{v}.jsonl' for v in vote], '--workers', '2', '--threads', '2')
    c = subprocess.run([sys.executable, f'{HERE}/r6_flare_compare.py', root + '/refs.json', run], capture_output=True, text=True)
    tell(c)
    if 'large' in sizes: fixed()
    print('complete')
