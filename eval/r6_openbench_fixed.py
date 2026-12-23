"""Fixed comparisons on the report part, proposed by other branches and run once each. Both sides are decoded here, both models, beam 20,
32-bit weights, everything else as in the app.

  python eval/r6_openbench_fixed.py lm        # language-model weight 0.15 against 0.3 (proposal of r6/speed)
  python eval/r6_openbench_fixed.py lm --show
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.openbench import DATA, load, read_run, wer_table

ARMS = {'lm': (('lm030', 0.3), ('lm015', 0.15))}


def run(arm, lm, split):
    import torch
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    out = f'{DATA}/runs/{split}_{arm}_32bit.jsonl'; done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    torch.set_num_threads(int(os.environ.get('OPENBENCH_THREADS', os.cpu_count())))
    r = Recognizer(beam=20, lm_weight=lm, second_model=SECOND_MODEL, quantize=False); assert r.voting and abs(r.beam_search.weights['lm'] - lm) < 1e-9
    with open(out, 'a') as f:
        for c in load(split):
            if c['id'] not in done: f.write(json.dumps(dict(id=c['id'], nbest=r(c['crops'], nbest=10))) + '\n'); f.flush()
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=list(ARMS)); ap.add_argument('--split', default='report'); ap.add_argument('--show', action='store_true'); a = ap.parse_args()
    P = [f'{DATA}/runs/{a.split}_{n}_32bit.jsonl' if a.show else run(n, w, a.split) for n, w in ARMS[a.what]]
    wer_table(read_run(P[1]), read_run(P[0]))
