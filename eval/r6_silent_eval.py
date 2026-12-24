"""Hush on real silent speech (SSR7000), the 128 sentences whose text is known (clip number = TIMIT sentence number, see
r6_silent_order.py). dev = sx numbers up to 147 (25 clips, for choices), report = the other 103.
  python eval/r6_silent_eval.py --part report [--beam 20] [--mouth 0.31] [--speed 2.0] [--single] [--procs 2]"""
import sys, os, json, argparse, time; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, multiprocessing as mp
import r6_silent_ssr as S
from r6_silent_order import prompts
OUT = '/home/user/data/ssr7000/out'


def items(part):
    P = [(n, t) for t, k, n in prompts() if k != 'sa']
    return [x for x in P if (x[0] <= 147) == (part == 'dev')] if part != 'all' else P


def clip(n, mouth=0.31, speed=2.0): return S.crops(f'{S.ROOT}/timit/timit-{n}.mp4', mouth, speed)


def init(a, nt):
    global rec
    torch.set_num_threads(nt)
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    rec = Recognizer(device='cpu', beam=a.beam, second_model=None if a.single else SECOND_MODEL, quantize=True)


def job(x):
    from hush.prompts import key
    from hush.trainer import word_errors
    from hush.quality import confidence
    (n, t), a = x; c = clip(n, a.mouth, a.speed); t0 = time.time(); h = rec(c, nbest=10); r = key(t); y = key(h[0]['text']) if h else ''
    return dict(n=n, ref=r, hyp=y, err=word_errors(r, y), words=len(r.split()), oracle=min([word_errors(r, key(q['text'])) for q in h] or [len(r.split())]),
                conf=confidence(h[0]) if h else -9, frames=len(c), sec=round(time.time() - t0, 1))


def wer(R, k='err'):
    e = np.array([r[k] for r in R], float); w = np.array([r['words'] for r in R], float); g = np.random.default_rng(0).integers(0, len(R), (4000, len(R)))
    return 100 * e.sum() / w.sum(), *np.percentile(100 * e[g].sum(1) / w[g].sum(1), [2.5, 97.5])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--part', default='dev'); ap.add_argument('--beam', type=int, default=20); ap.add_argument('--mouth', type=float, default=0.31)
    ap.add_argument('--speed', type=float, default=2.0); ap.add_argument('--single', action='store_true'); ap.add_argument('--procs', type=int, default=2); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    with mp.Pool(a.procs, init, (a, max(1, 4 // a.procs))) as p: R = p.map(job, [(x, a) for x in items(a.part)], chunksize=1)
    tag = f'{a.part}_b{a.beam}_m{a.mouth}_s{a.speed}{"_single" if a.single else ""}'; json.dump(R, open(f'{OUT}/{tag}.json', 'w'))
    print(json.dumps(dict(tag=tag, clips=len(R), words=sum(r['words'] for r in R), wer=[round(x, 1) for x in wer(R)], oracle10=round(wer(R, 'oracle')[0], 1), exact=sum(r['err'] == 0 for r in R),
                          words_per_s=round(sum(r['words'] for r in R) / sum(r['frames'] / 25 for r in R), 2), sec=round(np.mean([r['sec'] for r in R]), 1))), flush=True)
