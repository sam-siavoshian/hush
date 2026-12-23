"""CTC weight on dev at language-model weight 0.15, both models, beam 20, 32-bit: exactly 0.1 (the app), 0.2, 0.3, 0.5. Values given beforehand by
the coordinator; no others are tried. A value may only go on if studio video does not lose.

  python eval/r6_openbench_ctc.py run 0.1 0.2 0.3 0.5
  python eval/r6_openbench_ctc.py show
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.openbench import DATA, load, read_run, only, boot, wer, groups
VALUES = (0.1, 0.2, 0.3, 0.5)
path = lambda w: f'{DATA}/runs/dev_ctc{w:g}_lm015_32bit.jsonl'


def run(w):
    import torch
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    done = {json.loads(l)['id'] for l in open(path(w))} if os.path.exists(path(w)) else set(); torch.set_num_threads(int(os.environ.get('OPENBENCH_THREADS', os.cpu_count())))
    r = Recognizer(beam=20, ctc_weight=w, lm_weight=0.15, second_model=SECOND_MODEL, quantize=False); print(w, {k: round(float(v), 3) for k, v in r.beam_search.weights.items()}, flush=True)
    with open(path(w), 'a') as f:
        for c in load('dev'):
            if c['id'] not in done: f.write(json.dumps(dict(id=c['id'], nbest=r(c['crops'], nbest=10))) + '\n'); f.flush()


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        for w in map(float, sys.argv[2:]): run(w)
    else:
        R = {w: read_run(path(w)) for w in VALUES if os.path.exists(path(w))}; late = {r['id'] for r in only(R[0.1], 'new')}
        for g, f in (('all', lambda r: True), ('webcam', lambda r: r['kind'] == 'webcam'), ('studio', lambda r: r['kind'] != 'webcam'), ('later speakers', lambda r: r['id'] in late), ('later speakers, webcam', lambda r: r['id'] in late and r['kind'] == 'webcam'), ('later speakers, studio', lambda r: r['id'] in late and r['kind'] != 'webcam'), ('with a rare word', lambda r: r['rare'])):
            b = [r for r in R[0.1] if f(r)]; m = {r['id']: r['err'] for r in b}; o = [f'{g:24s}{len(b):4d} clips  0.1: {wer(b):.1f}']
            for w in VALUES[1:]:
                if w in R: x = [dict(r, base=m[r['id']]) for r in R[w] if r['id'] in m]; q = lambda z: wer(z) - wer(z, 'base'); o.append(f'{w}: {wer(x):.1f} {q(x):+.1f} (%+.1f to %+.1f)' % boot(x, q))
            print('   '.join(o))
