"""What happens to each stage when other programs hold the cores? Threads x busy programs x how waiting threads wait.

    python eval/r6_speed_load.py [--load 0 2 4] [--stages front tail train]
    OMP_WAIT_POLICY=PASSIVE python eval/r6_speed_load.py      # Linux; KMP_BLOCKTIME=0 is the Mac's counterpart

The busy programs are this script's own children and end with it. tail: both conformers side by side, 3 s of video. front: one
front-end call on 12 frames, as hush/stream.py makes. train: one step of hush/adapt.py on a 2.8 s clip. Median and worst.
"""
import argparse, multiprocessing as mp, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def busy():
    while True: sum(range(10000))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--load', type=int, nargs='*', default=[0, 2, 4])
    ap.add_argument('--stages', nargs='*', default=['front', 'tail']); ap.add_argument('--threads', type=int, nargs='*', default=[1, 2, 3, 4])
    ap.add_argument('--reps', type=int, default=6); a = ap.parse_args()
    import numpy as np, torch
    from hush.beam import Threads
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    from hush.stream import encoder_tail
    from hush import adapt as A
    rec = Recognizer(beam=2, second_model=SECOND_MODEL); enc = [m.encoder for m in rec.models()]
    f, x = torch.randn(1, 75, 512), torch.randn(1, 1, 12, 88, 88)
    names = set(A.trainable_names(rec.model, 'frontend+norms')); clip = torch.randn(1, 71, 88, 88)
    pools = {}

    def stage(name, n):
        if name == 'front':
            with torch.no_grad(): enc[0].frontend(x)
        elif name == 'tail':      # n threads for each of the two encoders
            p = pools.setdefault(n, Threads(1, n))
            with torch.no_grad(): p.run([lambda e=e: encoder_tail(e, f) for e in enc])
        else:
            for k, p in rec.model.named_parameters(): p.requires_grad = k in names
            rec.model.train(); A._freeze_bn(rec.model)
            A.loss_fn(rec.model, clip, [5, 9, 12, 7, 30, 44, 8]).backward(); rec.model.zero_grad(); rec.model.eval()
    print('wait policy:', os.environ.get('OMP_WAIT_POLICY', 'default'))
    for load in a.load:
        P = [mp.get_context('spawn').Process(target=busy, daemon=True) for _ in range(load)]; [p.start() for p in P]; time.sleep(1.5 if load else 0)
        try:
            for s in a.stages:
                line = []
                for n in a.threads:
                    if s == 'tail' and n > 2: continue
                    torch.set_num_threads(n); stage(s, n); t = []; end = time.time() + 12
                    while len(t) < a.reps and time.time() < end: q = time.perf_counter(); stage(s, n); t.append(time.perf_counter() - q)
                    line.append(f'{n}: {np.median(t):.3f} (worst {max(t):.3f})')
                print(f'{load} busy programs, {s:5s} by threads  ' + '   '.join(line), flush=True)
        finally:
            [p.terminate() for p in P]; [p.join() for p in P]
