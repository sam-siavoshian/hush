"""Steady crops (hush.roi.steady_offset) on the finished LRS3 crops, one setting for every clip.

  plain    the crops as they are, through the same code and today's search
  steady   every clip moved back against its own fast motion (sigma 10, 20 crops each side, at most 30 px)
  steady6  the same looking only 6 crops ahead and back; stopped after 8 clips (memory), so it says nothing
  wrong    the shakiest fifth, moved by exactly the same amounts in a wrong direction (turned by 60-300 degrees, one angle a clip)

The app would cut again from the camera frame; here only the 96x96 crop exists, so the picture is moved inside it and its
border repeated. Rows 0-199 choose (reach, gate); rows 300-499 and the 261 others report. Resumable.

    /home/user/data/locks/lane.sh short python eval/r6_diagnose_steady.py --arm steady --split A
    python eval/r6_diagnose_steady.py --report
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from eval.r6_diagnose_lib import *
from eval.r6_diagnose_crops import shake
from hush import roi

ap = argparse.ArgumentParser(); ap.add_argument('--arm', default='steady'); ap.add_argument('--split', default='A'); ap.add_argument('--jobs', default='', help='several in one turn, e.g. plain:BC,wrong:ABC'); ap.add_argument('--report', action='store_true'); ap.add_argument('--budget', type=float, default=660); a = ap.parse_args()
OUT = f'{D}/steady.jsonl'; J = shake(); T = {i: r['ref'].strip() for i, r in nbest().items()}; key = lambda r: (r['arm'], r['i'])
have = {key(r): r for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else {}
wild = set(sorted(J, key=lambda i: J[i])[4 * len(J) // 5:])


def moved(v, arm, i):
    if arm == 'plain': return v, 0.0
    st = roi.steady_steps(v); off = np.array([roi.steady_offset(st, k, 6 if arm == 'steady6' else None) for k in range(len(v))])
    if arm == 'wrong': t = np.radians(np.random.default_rng(i).uniform(60, 300)); off = off @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    w = np.stack([cv2.warpAffine(f, np.float32([[1, 0, -x], [0, 1, -y]]), (96, 96), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for f, (x, y) in zip(v, off)])
    return w, float(np.abs(off).mean())


if not a.report:
    import ctypes, torch
    libc = ctypes.CDLL('libc.so.6'); libc.mallopt(-3, 1 << 20)   # give large blocks back to the system at once: the short lane allows 3 GB
    rss = lambda: int(open('/proc/self/statm').read().split()[1]) * 4096 / 1e9
    from eval.mbr_lib import load_decoders
    from hush.recognizer import B
    from hush.ensemble import SECOND_MODEL, map_keys
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E

    def app_reader():
        """The app's recogniser with every full-precision weight mapped from its file: under 2 GB instead of 3.3 GB."""
        rec, _ = load_decoders(20)
        for m, path, second in ((rec.model, f'{B}/models/LRS3_V_WER19.1/model.pth', False), (rec.model2, SECOND_MODEL, True)):
            e = E2E(len(rec.token_list), rec.train_args).encoder
            sd = torch.load(path, map_location='cpu', mmap=True, weights_only=True); sd = map_keys(sd) if second else sd
            e.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith('encoder.')}, assign=True); m.encoder = e.eval()
        return rec
    jobs = [j.split(':') for j in a.jobs.split(',')] if a.jobs else [(a.arm, a.split)]
    todo = [(arm, i) for arm, ss in jobs for s in ss for i in SPLITS[s] if (arm, i) not in have and (arm != 'wrong' or i in wild)]; t0 = time.time()
    if todo:
        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1))); rec = app_reader()
        with open(OUT, 'a') as f:
            for arm, i in todo:
                libc.malloc_trim(0)
                if time.time() - t0 > a.budget or rss() > 2.8: break
                w, m = moved(np.load(f'/home/user/data/roi/lrs3/{i}.npy'), arm, i); r = dict(arm=arm, i=i, hyp=rec(w, nbest=1)[0]['text'], off=round(m, 3), shake=round(float(np.abs(roi.steady_steps(w)[1:]).mean()), 3)); f.write(json.dumps(r) + '\n'); f.flush(); have[key(r)] = r
        print(a.jobs or f'{a.arm} {a.split}', 'left', sum(k not in have for k in todo), f'peak {__import__("resource").getrusage(0).ru_maxrss / 1e6:.1f} GB, now {rss():.1f} GB {time.time() - t0:.0f} s', flush=True)
E_ = {k: edits(r['hyp'].split(), T[k[1]].split()) for k, r in have.items()}; N = {i: len(T[i].split()) for i in T}; talk = {i: meta()[i]['talk'] for i in T}
cached = {i: r['hyp'] for i, r in rows(f'{D}/truth.jsonl').items()}; EC = {i: edits(h.split(), T[i].split()) for i, h in cached.items()}


def line(name, ids, arm, base='plain', gate=None):
    ids = [i for i in ids if (arm, i) in E_ and (base == 'cached' or (base, i) in E_)]
    if not ids: return
    b = np.array([EC[i] if base == 'cached' else E_[base, i] for i in ids]); e = np.array([E_[arm, i] if gate is None or J[i] > gate else x for i, x in zip(ids, b)]); n = np.array([N[i] for i in ids]); lo, hi = boot(e - b, n, [talk[i] for i in ids])
    print(f"  {name:48s} {len(ids):4d} clips  {100 * b.sum() / n.sum():5.2f}% -> {100 * e.sum() / n.sum():5.2f}%  {100 * (e - b).sum() / n.sum():+5.2f} ({lo:+.2f} to {hi:+.2f})  better {(e < b).sum()}, worse {(e > b).sum()}")


print('CONTROL: today\'s code without movement against the cached first guesses'); line('plain against cached', T, 'plain', 'cached'); q = [i for i in T if ('plain', i) in have]
if q: print(f"  same text in {sum(have['plain', i]['hyp'] == cached[i] for i in q)} of {len(q)}")
base = 'plain' if all(('plain', i) in have for i in T) else 'cached'; print(f'BASE: {base}')
A, BC = SPLITS['A'], SPLITS['B'] + SPLITS['C']
print('ROWS 0-199 (choice)')
for arm in ('steady', 'steady6'): line(arm, A, arm, base)
gate = None
if all(('steady', i) in have for i in A):
    b = {i: EC[i] if base == 'cached' else E_['plain', i] for i in A}; gs = [0] + sorted(J[i] for i in A); c = [sum(E_['steady', i] if J[i] > g else b[i] for i in A) for g in gs]; gate = gs[int(np.argmin(c))]; line(f'steady, only if shake > {gate:.2f} (best on these rows)', A, 'steady', base, gate)
print('REPORT: rows 300-499 and the 261 others')
for nm, ids in (('rows 300-499', SPLITS['B']), ('the 261 others', SPLITS['C']), ('both', BC)):
    line(f'steady, every clip: {nm}', ids, 'steady', base)
    if gate: line(f'steady, gate {gate:.2f}: {nm}', ids, 'steady', base, gate)
print('BY SHAKE (all rows)'); o = sorted(T, key=lambda i: J[i])
for k in range(5): line(f'steady, fifth {k + 1} by shake', o[k * len(o) // 5:(k + 1) * len(o) // 5], 'steady', base)
line('WRONG direction, shakiest fifth', wild, 'wrong', base); line('right direction, the same clips', [i for i in wild if ('wrong', i) in have], 'steady', base)
print('LOOKED AT AFTERWARDS (the shakiest fifth was picked on all rows, not on 0-199)')
line('steady, shakiest fifth, reporting rows only', [i for i in BC if i in wild], 'steady', base); line('steady, the other clips, reporting rows only', [i for i in BC if i not in wild], 'steady', base)
line('steady, the other four fifths, all rows', [i for i in T if i not in wild], 'steady', base); line('steady, every clip, all rows', list(T), 'steady', base)
q = [i for i in wild if ('wrong', i) in have]
if q: print('  median shake of these clips, px a frame: ' + ', '.join(f"{arm} {np.median([have[arm, i]['shake'] for i in q if (arm, i) in have]):.2f}" for arm in ('plain', 'steady', 'wrong')))
