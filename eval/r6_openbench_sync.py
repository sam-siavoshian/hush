"""Are picture and sound of the clips in step? Online talks were mixed live from video calls, where the picture can lag. Each clip is cut
again with 3 s more on both sides; the CTC score of its text is taken at every shift of the picture against the sound, minus the
mean score of 20 other sentences at the same shift. Summed over the clips of one recording and stretch, a peak away from 0 is a lag.

  python eval/r6_openbench_sync.py run [MAX_MEDIAN_MARGIN]    # default: speakers whose median lip margin is under 5 (blind to WER)
  python eval/r6_openbench_sync.py show
"""
import sys, os, json, glob, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, cut, as_camera, locate, code
from eval.r6_openbench_build import B, jload, jdump
P, W, STEP = f'{B}/sync.json', 3.0, 5   # seconds of extra video, frames per shift step
SHIFTS = list(range(-70, 71, STEP))


def clips():
    st = {code(k): v for k, v in jload(f'{B}/lips.json').items()}; C = [json.loads(l) for s in ('dev', 'report', 'sealed') for l in open(f'{B}/draft_{s}.jsonl')]
    by = collections.defaultdict(list)
    for c in C: c['margin'] = st[c.get('was') or code(c['id'])]['margin']; by[c['speaker']].append(c)
    return C, by


def run(limit):
    import torch
    from eval.openbench import recognizer
    from eval.e2e_cremad import HushPipeline
    from hush.adapt import Tokenizer
    C, by = clips(); rec = recognizer('main'); tok = Tokenizer(rec.token_list); st = jload(P, {}); T = [tok(c['text']) for c in C]
    todo = [c for v in by.values() if np.median([c['margin'] for c in v]) < limit for c in v if c['id'] not in st]; print(len(todo), 'clips', flush=True)
    for c in locate(todo):
        a = max(0, c['start'] - W); f, fps = cut(c['media'], a, c['end'] + W); x = HushPipeline().crops(*as_camera(f, fps))
        if x is None: continue
        with torch.no_grad(): lp = rec.model.ctc.log_softmax(rec.encode(x)[None])[0]
        own = tok(c['text']); near = sorted((t for t in T if t != own), key=lambda t: abs(len(t) - len(own)))[:20]; Y = [own] + near; n = torch.tensor([len(t) for t in Y])
        i0, L = round((c['start'] - a) * 25), round((c['end'] - c['start']) * 25); r = {}
        for s in SHIFTS:
            q = lp[max(0, i0 + s):i0 + s + L]
            if i0 + s < 0 or len(q) < L - 2: continue
            v = -torch.nn.functional.ctc_loss(q[:, None].expand(-1, len(Y), -1), torch.tensor(sum(Y, [])), torch.full((len(Y),), len(q)), n, reduction='none').numpy() / n.numpy()
            r[s] = round(float((v[0] - v[1:].mean()) / (v[1:].std() + 1e-6)), 2)
        st[c['id']] = r; jdump(P, st); print(c['id'], c['speaker'], 'margin', c['margin'], 'best shift', max(r, key=r.get) / 25, 's', max(r.values()), 'at 0:', r[0], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(float(sys.argv[2]) if len(sys.argv) > 2 else 5)
    C, by = clips(); st = jload(P, {})
    for k, v in sorted(by.items()):
        R = [st[c['id']] for c in v if c['id'] in st]
        if not R: continue
        m = {s: np.mean([r[str(s)] if str(s) in r else r[s] for r in R if str(s) in r or s in r]) for s in SHIFTS if any(str(s) in r or s in r for r in R)}; b = max(m, key=m.get)
        print(f'{k} {len(R):2d} clips  at 0: {m[0]:5.1f}  best {m[b]:5.1f} at {b / 25:+.1f} s')
