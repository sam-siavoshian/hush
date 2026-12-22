"""Reading while mouthing (hush/stream.py) vs reading afterwards, with the app's real models, on LRS3 test clips
(the per-clip crop cache, eval/roi_common.lrs3_clips). Per clip and per model: the largest difference between the
encoder outputs, and whether the best text, the 10-best texts (in order) and their scores are the same.

The stream is emulated the way the app runs it: front-end rows made during the take in chunks of MIN_CHUNK (an
idle worker) or of random sizes from MIN_CHUNK to MAX_CHUNK (a busy one; --stress: from 1, smaller chunks than
the stream ever makes), the last LOOK + K rows (crops not final until the take ends) left for the end. Also checked: a take split into two pieces (piece edges), and the time from the end
of the take to the encoder outputs.

    flock /home/user/data/locks/heavy.lock .venv/bin/python eval/stream_parity.py --n 100
"""
import sys, os, json, time, argparse, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from eval.roi_common import lrs3_clips
from hush import stream
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer


def emulate(rec, crops, rng, busy, a_min=stream.MIN_CHUNK):
    """A TakeStream that has seen these crops arrive one at a time; returns it with the take ended."""
    take = stream.TakeStream(rec, [], threading.Condition())
    take.crops = [np.ascontiguousarray(c) for c in crops]
    T = len(crops)
    n = 0
    while n < T - stream.LOOK:          # the stream never has the last LOOK crops before the take ends
        n = min(T - stream.LOOK, n + (int(rng.integers(1, 9)) if busy else 1))
        take.order = list(range(n))
        if busy:  # a busy worker catches up in bigger chunks
            for e in take.encoders:
                done, ready = take.fe_done[id(e)], len(take.order) - stream.K
                while ready - done >= a_min:  # the stream's own chunks: MIN_CHUNK .. MAX_CHUNK rows
                    b = min(ready, done + int(rng.integers(a_min, stream.MAX_CHUNK + 1)))
                    take._rows(e, take.order, done, b); take.fe_done[id(e)] = done = b
        else:
            while take._unit():
                pass
    take.closed = True
    take.ids = list(range(T))
    return take


def maxdiff(a, b):
    a, b = (a if isinstance(a, tuple) else (a,)), (b if isinstance(b, tuple) else (b,))
    return [float((x - y).abs().max()) for x, y in zip(a, b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100); ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--single', action='store_true')
    ap.add_argument('--stress', action='store_true', help='busy-worker chunks down to one row')
    a = ap.parse_args()
    from hush import tune
    q8 = tune.choose()
    rec = Recognizer(beam=20, second_model=None if a.single else SECOND_MODEL, quantize=q8)
    rng = np.random.default_rng(0)
    rec(np.zeros((40, 96, 96), np.uint8), nbest=1)
    worst = [0.0, 0.0]; same = total = 0; exact = 0; same_texts = same_top = 0; score_diff = 0.0; piece_worst = [0.0, 0.0]; t_off = t_str = 0.0; rows = [0, 0]
    with torch.no_grad():
        for k, (crops, label) in enumerate(lrs3_clips(a.n, a.offset)):
            T = len(crops)
            t = time.perf_counter(); ref_enc = rec.encode(crops); t_off += time.perf_counter() - t
            ref = rec.decode(ref_enc, 10)
            take = emulate(rec, crops, rng, busy=bool(k % 2), a_min=1 if a.stress else stream.MIN_CHUNK)
            t = time.perf_counter(); enc = rec.encode(crops, features=take.features()); t_str += time.perf_counter() - t
            rows[0] += take.stats['rows_streamed']; rows[1] += take.stats['rows']
            out = rec.decode(enc, 10)
            d = maxdiff(enc, ref_enc)
            worst = [max(w, x) for w, x in zip(worst, d)]
            exact += all(x == 0 for x in d)
            same_list = [(h['text'], h['score']) for h in out] == [(h['text'], h['score']) for h in ref]
            same += same_list; total += 1
            same_texts += [h['text'] for h in out] == [h['text'] for h in ref]
            same_top += out[0]['text'] == ref[0]['text']
            score_diff = max([score_diff] + [abs(x['score'] - y['score']) for x, y in zip(out, ref) if x['text'] == y['text']])
            if T >= 40:  # a take split into two pieces: rows at the piece edges are made at the end
                c = T // 2
                for s, e in ((0, c), (c, T)):
                    pd = maxdiff(rec.encode(crops[s:e], features=take.features(s, e)), rec.encode(crops[s:e]))
                    piece_worst = [max(w, x) for w, x in zip(piece_worst, pd)]
            if [h['text'] for h in out] != [h['text'] for h in ref]:
                print('DIFFERENT n-best', k, [h['text'] for h in out], [h['text'] for h in ref], flush=True)
            if k % 10 == 0:
                print(k, T, ['%.2e' % x for x in d], same_list, ref[0]['text'], flush=True)
    res = dict(tag='stream_parity' + ('_stress' if a.stress else ''), n=total, offset=a.offset, models=1 if a.single else 2, threads=torch.get_num_threads(),
               same_top_text=same_top, same_10best_texts=same_texts, same_10best_texts_and_scores=same,
               max_score_diff=float('%.3g' % score_diff), bit_exact_encoder=exact, max_abs_diff=[float('%.3g' % w) for w in worst],
               max_abs_diff_pieces=[float('%.3g' % w) for w in piece_worst],
               encode_s_offline=round(t_off / total, 3), encode_s_after_take=round(t_str / total, 3),
               rows_from_stream=round(rows[0] / max(1, rows[1]), 3))
    print(json.dumps(res), flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results.jsonl'), 'a') as f:
        f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
