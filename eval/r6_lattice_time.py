"""From the key press that fixes a word to the new guesses for the rest: the app's own code (Hush.word_fix, the worker, hush/refix.py,
the call that types), with the models' decoders, on split A. The fix is the first one of the simulated user.

    lane.sh short .venv/bin/python eval/r6_lattice_time.py --n 25 --threads 1
"""
import sys, os, time, argparse, threading, queue
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from hush.app import Hush
from eval.r6_lattice_lib import Data
from eval.r6_lattice_fix import plan, slots_of
from eval.mbr_lib import load_decoders


def app(rec, typed):
    h = Hush.__new__(Hush); h.forms = {}; h.lock = threading.Lock(); h.jobs = queue.Queue(); h.recording = False; h.typing = None; h.pending = None
    h.a = argparse.Namespace(learn=False, reread=True, no_learn=True); h.say = lambda *a: None; h._fix_history = lambda t: None; h.status = 'ready'; h.rec = rec
    h.typist = argparse.Namespace(replace_tail=lambda old, new: typed.append((time.perf_counter(), new)))
    return h


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=25); ap.add_argument('--threads', type=int, default=1); a = ap.parse_args()
    torch.set_num_threads(a.threads); D = Data('A'); rec, _ = load_decoders(20); jobs = []
    for c in D.clips:
        ref = c['ref'].split(); T = [h['text'].split() for h in c['hyps']]; sl = slots_of(T, [h['score'] for h in c['hyps']])
        if T[0] == ref: continue
        left, acts = plan(sl, ref)
        if acts and acts[0][3] < len(ref): jobs.append((c, acts[0]))
    jobs = jobs[::max(1, len(jobs) // a.n)][:a.n]; print(f'{len(jobs)} fixes of {len(jobs)} clips, {a.threads} thread(s), load on the machine {os.getloadavg()[0]:.1f}', flush=True)
    for fast in (True, False):
        rec.fast_search = fast; retyped = []; read = []; cpu = []
        for c, (si, _, w, _) in jobs:
            typed = []; h = app(rec, typed); r = dict(cands=[(h._words(x['text']), x['score']) for x in c['hyps']], text=h.format(c['hyps'][0]['text']), alts=[], enc=D.enc(c['i']))
            r['words'] = h._word_edit(r, r['text'])
            if r['words'] is None or si >= len(r['words'].slots): continue
            h.last = r; t = time.perf_counter(); p = time.process_time()
            if not h.word_fix(r, si, w[1] if isinstance(w, tuple) else w): continue
            retyped.append(typed[-1][0] - t)
            if h._read_rest(h.jobs.get_nowait().target): read.append(time.perf_counter() - t); cpu.append(time.process_time() - p)
        q = lambda v: f'median {np.median(v):.2f} s, mean {np.mean(v):.2f}, 90th percentile {np.percentile(v, 90):.2f}, worst {max(v):.2f}, under 1 s {100 * np.mean(np.array(v) < 1):.0f}%' if v else '-'
        print(f'{"hush/beam.py" if fast else "espnet search"}: key press to new guesses, {len(read)} fixes: {q(read)}; the fixed word itself is typed after {1000 * np.median(retyped):.1f} ms\n   processor time (= seconds on a machine that is not shared, 1 thread): {q(cpu)}', flush=True)
    print(f'load on the machine at the end {os.getloadavg()[0]:.1f}')
