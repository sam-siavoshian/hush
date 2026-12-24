"""Read the open benchmark's dev part with the systems of eval/r6_wildvsr.py (settings fixed there, nothing chosen), for eval/r7_signal_worth.py. Needs main's code.
  FLARE=flare.pt python eval/r7_signal_devread.py OUT.jsonl [--jobs 3]      # OUT holds texts: it stays outside git; resumable
  python eval/r7_signal_devread.py OUT.jsonl --files DIR                    # one {id: {ref, hyp}} file per system"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--jobs', type=int, default=3); ap.add_argument('--files'); a = ap.parse_args()
from eval import openbench as O
from eval.r6_wildvsr import make, read_one, spelled
M = {c['id']: c for c in O.meta('dev')}; R = {r['id']: r for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else {}
if a.files:
    os.makedirs(a.files, exist_ok=True)
    for k in ('vote', 'hush', 'flare'): json.dump({i: dict(ref=spelled(M[i]['text']), hyp=spelled(r[k])) for i, r in R.items()}, open(f'{a.files}/{k}.json', 'w'))
    print(len(R), 'clips'); sys.exit()
import torch
todo = [i for i in sorted(M) if i not in R and os.path.exists(f'{O.DATA}/clips/{i}.npy')]; print(len(todo), 'to read', flush=True); torch.set_num_threads(1); both = make(False, os.environ['FLARE']); pids = []
for j in range(a.jobs):
    p = os.fork()
    if p: pids.append(p); continue
    code = 1
    try:
        t0 = time.time()
        with open(a.out, 'a') as f, torch.no_grad():
            for n, i in enumerate(todo[j::a.jobs], 1):
                r = read_one(np.load(f'{O.DATA}/clips/{i}.npy'), *both); f.write(json.dumps(dict(id=i, vote=r['vote'], hush=r['hush'], flare=r['flare'])) + '\n'); f.flush()
                if n % 10 == 0 and j == 0: print(n, 'of', len(todo[j::a.jobs]), f'{(time.time() - t0) / n:.1f} s each', flush=True)
        code = 0
    except BaseException:
        import traceback; traceback.print_exc()
    finally: os._exit(code)
sys.exit(any(os.waitpid(p, 0)[1] for p in pids))
