"""Time and check the personal-training step of hush/adapt.py.

    python eval/r6_speed_train.py --save base            # 8 clips x 2 passes, first model: seconds, loss per step, weights
    python eval/r6_speed_train.py --save new --against base
    python eval/r6_speed_train.py --profile              # torch profiler, by operation
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_speed_data import OUT, load
from hush import adapt as A
from hush.recognizer import Recognizer

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--clips', type=int, default=8); ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--save'); ap.add_argument('--against'); ap.add_argument('--profile', action='store_true'); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    pairs = [(c, r) for n, k, c, r in load('crema')[:a.clips * 3:3]]
    rec = Recognizer(beam=5)
    before = {n: p.detach().clone() for n, p in rec.model.named_parameters()}
    losses = []; plain = A.loss_fn

    def loss_fn(*x, **k):
        l = plain(*x, **k); losses.append(float(l.detach())); return l
    A.loss_fn = loss_fn
    if a.profile:
        from torch.profiler import profile
        with profile() as p: A.adapt(rec, pairs, epochs=a.epochs)
        print(p.key_averages().table(sort_by='self_cpu_time_total', row_limit=32, max_name_column_width=60)); sys.exit()
    t = time.time(); c = time.process_time()
    sd = A.adapt(rec, pairs, epochs=a.epochs, seed=a.seed); t = time.time() - t
    frames = sum(len(c) for c, _ in pairs) * a.epochs
    print(f'{t:.1f} s for {len(pairs)} clips x {a.epochs} passes = {t / len(pairs) / a.epochs:.2f} s a clip, {t / frames * 1000:.1f} ms a frame, '
          f'{(time.process_time() - c) / t:.1f} cores busy')
    if a.save: torch.save((sd, losses), f'{OUT}/train_{a.save}.pt')
    if a.against:
        sd0, l0 = torch.load(f'{OUT}/train_{a.against}.pt'); n = min(len(l0), len(losses))
        print('loss per step, before:', np.round(l0[:n], 4)); print('loss per step, now:   ', np.round(losses[:n], 4))
        move = torch.cat([(sd0[k] - before[k]).flatten() for k in sd0]); diff = torch.cat([(sd0[k] - sd[k]).flatten() for k in sd0])
        print(f'weights: moved {move.norm():.4f} by training, the two runs differ by {diff.norm():.4f} ({diff.norm() / move.norm():.2%} of the move)')
