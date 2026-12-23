"""Dev-only sweep of how SSR7000 clips are presented to the model: idle lead-in, playing speed, mouth size, contrast.
Scored by the loss of the true sentence per word piece (smooth, needs no beam search) and by greedy CTC."""
import sys, os, json, itertools; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, multiprocessing as mp
import r6_silent_ssr as S
from r6_silent_eval import items
CONDS = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [dict(speed=s, trim=t) for t in (0, 1) for s in (1.5, 2.0, 2.5, 3.0, 3.5)]


def init():
    global rec, tok
    torch.set_num_threads(1)
    from hush.recognizer import Recognizer
    from hush.adapt import Tokenizer
    rec = Recognizer(device='cpu', beam=1); tok = Tokenizer(rec.token_list)


@torch.no_grad()
def job(x):
    from hush.adapt import loss_fn, to_input
    from hush.trainer import word_errors
    from hush.prompts import key
    n, t = x; ys = tok(t); out = []
    for c in CONDS:
        v = S.crops(f'{S.ROOT}/timit/timit-{n}.mp4', **c); x = to_input(v); m = rec.model
        enc, _ = m.encoder(x.unsqueeze(0), None); p = m.ctc.ctc_lo(enc)[0].argmax(-1).tolist()
        h = key(rec.tokens_to_text([0] + [k for j, k in enumerate(p) if k and (j == 0 or k != p[j - 1])]))
        out.append((float(loss_fn(m, x, ys)) / len(ys), word_errors(key(t), h), len(key(t).split()), len(v)))
    return out


if __name__ == '__main__':
    with mp.Pool(4, init) as p: R = np.array(p.map(job, items('dev'), chunksize=1))
    for c, r in zip(CONDS, R.transpose(1, 0, 2)):
        d = r[:, 0] - R[:, 0, 0]
        print(json.dumps(c), f'loss/piece {r[:, 0].mean():.3f}  vs first {d.mean():+.3f} (se {d.std() / len(d) ** .5:.3f})  CTC WER {100 * r[:, 1].sum() / r[:, 2].sum():.0f}%  words/s {r[:, 2].sum() / r[:, 3].sum() * 25:.2f}')
