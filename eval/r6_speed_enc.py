"""Conformer layers of the encoders: 8-bit linear layers, two encoders at once. Time and effect on the text.

    python eval/r6_speed_enc.py --time            # seconds of the conformer part for 75 and 250 frames
    python eval/r6_speed_enc.py --wer [--stride 4] [--shard 0/2] [--weights per_channel]   # against 32-bit encoders
"""
import argparse, copy, glob, json, os, sys, threading, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter('ignore')
import jiwer, numpy as np, torch
from eval.r6_speed_data import encoded, load
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer
from hush.stream import encoder_tail


def q8(encoder, per_channel=False):
    e = copy.copy(encoder); e._modules = dict(encoder._modules)
    from torch.ao.quantization import per_channel_dynamic_qconfig as pc, default_dynamic_qconfig as pt
    e.encoders = torch.ao.quantization.quantize_dynamic(copy.deepcopy(encoder.encoders), {torch.nn.Linear: pc if per_channel else pt})
    return e


def both(encoders, f, threads):
    if not threads: return [encoder_tail(e, f) for e in encoders]
    out = [None, None]

    def go(i):
        torch.set_num_threads(threads)
        with torch.no_grad(): out[i] = encoder_tail(encoders[i], f)
    T = [threading.Thread(target=go, args=(i,)) for i in (0, 1)]
    [t.start() for t in T]; [t.join() for t in T]; return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--time', action='store_true'); ap.add_argument('--wer', action='store_true')
    ap.add_argument('--stride', type=int, default=4); ap.add_argument('--shard', default='0/1'); ap.add_argument('--per-channel', action='store_true')
    ap.add_argument('--threads', type=int, default=4); a = ap.parse_args(); torch.set_num_threads(a.threads)
    rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True); full = [m.encoder for m in rec.models()]
    small = [q8(e, a.per_channel) for e in full]
    with torch.no_grad():
        if a.time:
            for n in (75, 250):
                f = torch.randn(1, n, 512)
                for name, es in (('32-bit', full), ('8-bit', small)):
                    for th in (0, 2):
                        both(es, f, th); t = []
                        for _ in range(5): s = time.perf_counter(); both(es, f, th); t.append(time.perf_counter() - s)
                        print(f'{n} frames, both encoders, {name}, {"side by side, 2 threads each" if th else "one after the other, 4 threads"}: {np.median(t):.3f} s', flush=True)
        if a.wer:
            i, s = map(int, a.shard.split('/')); rows = []
            for n, k, c, r in load()[::a.stride][i::s]:
                x = rec.normalize(c)[None]; ref = encoded(n); e = tuple(encoder_tail(q, q.frontend(x))[0] for q in small)
                A, B = rec.decode(ref)[0], rec.decode(e)[0]
                rows.append((r, A['text'] or '-', B['text'] or '-', max(float((u - v).norm() / u.norm()) for u, v in zip(ref, e))))
            w = lambda j: [jiwer.process_words(q[0], q[j]) for q in rows]
            err = lambda L: sum(o.substitutions + o.insertions + o.deletions for o in L)
            print(json.dumps(dict(n=len(rows), words=sum(len(q[0].split()) for q in rows), err32=err(w(1)), err8=err(w(2)), same=sum(q[1] == q[2] for q in rows), rel=round(float(np.mean([q[3] for q in rows])), 4))))
