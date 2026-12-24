"""Learn the starting point itself (Reptile): from the current start, train briefly on a few clips of one person, move the
start part of the way there, next person. Four people at a time; resumable after every round.

  python eval/r6_subspace_reptile.py --set lombard --rounds 54 --clips 10 --epochs 2 --out reptile_lombard
"""
from r6_subspace_lib import *
import torch.multiprocessing as mp
_P = None


def _init():
    global _P
    torch.set_num_threads(1); _P = Personal()


def _inner(job):
    dset, spk, seed, path, n, epochs, lr = job
    clips = load(dset, spk)[0]; random.Random(seed).shuffle(clips)
    _P.set(torch.load(path)['m']); return _P.fit(clips[:n], seed=seed, epochs=epochs, lr=lr).numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', default='lombard'); ap.add_argument('--rounds', type=int, default=54)
    ap.add_argument('--clips', type=int, default=10); ap.add_argument('--epochs', type=int, default=2); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--step', type=float, default=0.5); ap.add_argument('--batch', type=int, default=4); ap.add_argument('--out', default='reptile_lombard')
    a = ap.parse_args(); p = f'{S}/{a.out}.pt'; ck = f'{S}/{a.out}.ckpt'; P = Personal(); spk = speakers(a.set)
    st = torch.load(ck) if os.path.exists(ck) else dict(m=torch.zeros(sum(P.sizes)), round=0); del P
    if not os.path.exists(ck): save(ck, st)
    order = [s for e in range(1 + a.rounds * a.batch // len(spk)) for s in random.Random(e).sample(spk, len(spk))]   # everyone once, then again
    with mp.get_context('spawn').Pool(a.batch, _init) as pool:
        for r in range(st['round'], a.rounds):
            who = order[r * a.batch:(r + 1) * a.batch]; t = time.time()
            ds = pool.map(_inner, [(a.set, s, r * a.batch + i, ck, a.clips, a.epochs, a.lr) for i, s in enumerate(who)], chunksize=1)
            step = a.step * (1 - r / a.rounds) + 0.05
            move = torch.tensor(np.mean(ds, 0)) - st['m']; st = dict(m=st['m'] + step * move, round=r + 1); save(ck, st)
            print(f'round {r + 1}/{a.rounds} {" ".join(who)} length of the start {float(st["m"].norm()):.3f}, inner move {float(move.norm()):.3f} ({time.time() - t:.0f}s)', flush=True)
    save(p, st)


if __name__ == '__main__':
    main()
