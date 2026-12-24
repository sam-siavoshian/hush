"""Decode a clip store with one system; resumable, 4 single-thread workers. Appends one JSON line per clip.
  python eval/r6_flare_decode.py STORE SYSTEM OUT.jsonl [--beam 20] [--workers 4] [--n N]
STORE: a folder of <key>.npz with lip, face (T,96,96 uint8). SYSTEM: hush | base:lip+face | large:lip | large:face ...
Hush = the app's defaults (two models, language model, beam 20, 8-bit decoders)."""
import argparse, concurrent.futures as cf, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import get_context
from eval.r6_flare_lib import DATA


def start(system, beam, adapter, enc, threads):
    global RUN, ENC
    import torch
    torch.set_num_threads(threads); ENC = enc; keep = lambda e: [x.half().numpy() for x in e]
    if system == 'hush':
        from hush.recognizer import Recognizer
        from hush.ensemble import SECOND_MODEL
        rec = Recognizer(beam=beam, lm_weight=0.3, second_model=SECOND_MODEL, quantize=True)

        def RUN(z):
            e = rec.encode(z['lip'])
            return [dict(text=h['text'], score=h['score'], scores=h['scores'], n=h['ntok']) for h in rec.decode(e, nbest=20)], keep(e)
    else:
        from hush.flare import Flare
        size, streams = system.split(':')
        m = Flare.load(f'{DATA}/{size}/flare.pt')
        if adapter:
            from hush.flare_train import apply
            apply(m, torch.load(adapter, weights_only=True))

        def RUN(z):
            with torch.inference_mode():
                e = m.encode(*(m.normalize(z[s]) if s in streams.split('+') else None for s in ('lip', 'face')))
                return [dict(text=m.text(i), score=s, logp=lp, n=len(i) + 1) for s, i, lp in m.beam(e, beam, nbest=20)], keep(e)


def one(path):
    import numpy as np
    z = np.load(path); t = time.time()
    r, e = RUN(z); sec = time.time() - t
    if ENC: np.savez(f'{ENC}/{os.path.basename(path)[:-4]}.npz', *e)
    return dict(key=os.path.basename(path)[:-4], frames=len(z['lip']), sec=round(sec, 2), nbest=r)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('store'); ap.add_argument('system'); ap.add_argument('out')
    ap.add_argument('--beam', type=int, default=20); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--n', type=int)
    ap.add_argument('--threads', type=int, default=1); ap.add_argument('--until', type=float, default=1e18, help='stop at this time (epoch seconds); exit code 3 if clips are left')
    ap.add_argument('--adapter'); ap.add_argument('--enc', help='also save the encoder output here'); a = ap.parse_args()
    done = {json.loads(l)['key'] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [f for f in sorted(glob.glob(a.store + '/*.npz'))[:a.n] if os.path.basename(f)[:-4] not in done]
    if a.enc: os.makedirs(a.enc, exist_ok=True)
    n = 0; t = time.time(); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    # (an executor, not a Pool: if a worker is killed for lack of memory it says so instead of waiting for ever)
    p = cf.ProcessPoolExecutor(a.workers, get_context('spawn'), start, (a.system, a.beam, a.adapter, a.enc, a.threads))
    with open(a.out, 'a') as f:
        for r in cf.as_completed([p.submit(one, x) for x in todo]):
            f.write(json.dumps(r.result()) + '\n'); f.flush(); n += 1
            if time.time() > a.until: break
    p.shutdown(cancel_futures=True)
    print(a.system, n, 'clips', round(time.time() - t), 's', flush=True)
    sys.exit(3 if n < len(todo) else 0)
