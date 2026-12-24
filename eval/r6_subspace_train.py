"""One personal adapter per person and half of their clips (today's recipe, main model). Resumable; start several workers.

  for i in 1 2 3 4; do OMP_NUM_THREADS=1 python eval/r6_subspace_train.py --set lombard --n 30 & done

Two runs per person on different clips (h0, h1) separate "this person" from "this run". --mixed K adds K pairs of runs
whose clips come from random people: what the same recipe gives when there is no person to learn.
Output: $HUSH_DATA/subspace/runs/<set>_n<N>/<person>_h<0|1>.pt, float16 difference from the original weights.
"""
from r6_subspace_lib import *


def halves(clips, n):
    """Every clip of a sentence goes to one half, so the halves share no text."""
    sent = sorted({t for _, t in clips}); random.Random(0).shuffle(sent)
    side = {t: i % 2 for i, t in enumerate(sent)}
    out = [[c for c in clips if side[c[1]] == h] for h in (0, 1)]
    for h in out:
        random.Random(1).shuffle(h)
    return [h[:n] for h in out]


def session(clips):
    """The same made-up camera and light for every clip: how much of "the person" is really the recording?"""
    import cv2
    M = cv2.getRotationMatrix2D((48, 48), 4, 1.07); M[:, 2] += (2, -2)
    f = lambda x: cv2.warpAffine((255 * np.clip(0.8 * x.astype(np.float32) / 255 - 0.04, 0, 1) ** 1.25).astype(np.uint8), M, (96, 96), borderMode=cv2.BORDER_REPLICATE)
    return [(np.stack([f(x) for x in c]), t) for c, t in clips]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', default='lombard'); ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--mixed', type=int, default=0); ap.add_argument('--threads', type=int, default=1); ap.add_argument('--which', default='m1')
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--session', action='store_true'); ap.add_argument('--people', default=''); a = ap.parse_args(); torch.set_num_threads(a.threads)
    P = Personal(a.which); spk = a.people.split(',') if a.people else speakers(a.set); done = 0
    out = f'{S}/runs/{a.set}_n{a.n}' + ('' if a.which == 'm1' else '_m2') + ('_session' if a.session else '')
    jobs = [(s, h) for h in (0, 1) for s in spk] + [(f'mix{k}', h) for k in range(a.mixed) for h in (0, 1)]
    for s, h in jobs:
        p = f'{out}/{s}_h{h}.pt'
        with claim(p) as mine:
            if not mine:
                continue
            if s.startswith('mix'):
                r = random.Random(int(s[3:]) * 2 + h); clips = []
                for q in r.sample(spk, min(a.n, len(spk))):   # one clip each of n random people
                    clips.append(r.choice(halves(load(a.set, q)[0], a.n)[h]))
            else:
                clips = halves(load(a.set, s)[0], a.n)[h]
            if a.session: clips = session(clips)
            t = time.time(); P.set(None); d = P.fit(clips, seed=h)
            save(p, d.half())
            print(json.dumps(dict(run=f'{s}_h{h}', clips=len(clips), frames=sum(len(c) for c, _ in clips), norm=round(float(d.norm()), 3),
                                  seconds=round(time.time() - t))), flush=True)
        done += 1
        if a.max and done >= a.max:
            break


if __name__ == '__main__':
    main()
